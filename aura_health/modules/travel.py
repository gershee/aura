"""Module: multi-source travel cost and rebound curve."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ..findings import Finding, SkippedModule, fmt_ci, fmt_q
from ..normalize import infer_home_tz_offset
from ..stats import Effect, bh_fdr

MIN_TRIP_NIGHTS = 2
MAX_TRIP_NIGHTS = 35
BASE_WINDOW = 21
MIN_BASE_NIGHTS = 7
MAX_RETURN_K = 10
ILLNESS_TAGS = {"illness", "illness_like"}

METRICS: dict[str, tuple[str, str, bool, int, float]] = {
    "hrv": ("overnight HRV", " ms", True, 1, 3.0),
    "rhr": ("resting HR", " bpm", False, 1, 1.0),
    "score": ("sleep score", " pts", True, 1, 4.0),
    "sleep_stress": ("sleep stress", "", False, 1, 2.0),
    "in_bed_h": ("time in bed", " h", True, 2, 0.4),
}
PRIMARY_METRICS = ("hrv", "rhr", "score")


def _parse_tags(val: Any) -> set[str]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return set()
    return {t.strip() for t in str(val).split(";") if t.strip()}


def _clean_float(val: Any, nd: int = 2) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, nd)


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def _classify_kind(sub: pd.DataFrame, tags_union: set[str], home_offset: float | None) -> str:
    if "festival" in tags_union:
        return "festival"
    away_tz = pd.to_numeric(sub.loc[sub["away"] == 1.0, "tz_offset_h"], errors="coerce").dropna() if "tz_offset_h" in sub else pd.Series(dtype=float)
    if len(away_tz) == 0 or home_offset is None:
        return "same timezone"
    med_tz = float(np.median(away_tz))
    delta_h = int(round(med_tz - home_offset))
    if abs(delta_h) <= 1:
        return "same timezone"
    if abs(delta_h) <= 3:
        return f"{abs(delta_h)}h {'west' if delta_h < 0 else 'east'}"
    return "long-haul timezone"


def _trip_bootstrap_stat(values: list[float], stat: str, rng: np.random.Generator, n_boot: int = 400) -> dict[str, Any] | None:
    arr = np.asarray([v for v in values if v is not None and not math.isnan(v)], dtype=float)
    n = len(arr)
    if n < 3:
        return None
    fn = np.mean if stat == "mean" else np.median
    est = float(fn(arr))
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = fn(arr[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = float(min(1.0, max(2.0 * min(float((boots <= 0).mean()), float((boots >= 0).mean())), 1.0 / n_boot)))
    return {"n": n, "est": est, "ci": (float(lo), float(hi)), "p": p, "q": None, "sd": float(arr.std(ddof=1)) if n > 1 else 0.0}


def _travel_confidence(res: dict[str, Any] | None) -> str:
    if res is None:
        return "null"
    lo, hi = res["ci"]
    if not ((lo > 0) or (hi < 0)):
        return "null"
    q = res["q"] if res["q"] is not None else res["p"]
    if q is None or q >= 0.10:
        return "null"
    n = res["n"]
    if n >= 15 and q < 0.05:
        return "high"
    if n >= 10:
        return "medium"
    if n >= 5:
        return "lead"
    return "null"


def _to_effect(res: dict[str, Any] | None) -> Effect | None:
    if res is None:
        return None
    g = (res["est"] / res["sd"]) if res["sd"] > 0 else None
    return Effect(
        n_exp=res["n"],
        n_ctl=res["n"],
        mean_exp=res["est"],
        mean_ctl=0.0,
        diff=res["est"],
        pct=None,
        ci=res["ci"],
        p=res["p"],
        g=g,
        delta=None,
        q=res["q"],
    )


def _detect_trips(df: pd.DataFrame, home_offset: float | None) -> list[dict[str, Any]]:
    n = len(df)
    away = (pd.to_numeric(df["away"], errors="coerce").fillna(0.0) == 1.0).to_numpy(dtype=bool)
    bridged = away.copy()
    for i in range(1, n - 1):
        if not bridged[i] and away[i - 1] and away[i + 1]:
            bridged[i] = True

    tag_sets = [_parse_tags(v) for v in (df["ev_tags"] if "ev_tags" in df else [""] * n)]
    away_runs = _contiguous_runs(bridged)

    min_trip_date = (
        df.loc[df["sleep_present"] == 1, "date"].min()
        if "sleep_present" in df.columns and (df["sleep_present"] == 1).any()
        else df["date"].min()
    )

    in_away = np.zeros(n, dtype=bool)
    candidates: list[tuple[int, int]] = []
    for s, e in away_runs:
        nights = e - s + 1
        if MIN_TRIP_NIGHTS <= nights <= MAX_TRIP_NIGHTS and df.loc[s, "date"] >= min_trip_date:
            candidates.append((s, e))
            in_away[s : e + 1] = True

    tag_mask = np.array([("travel" in ts or "festival" in ts) and not in_away[i] for i, ts in enumerate(tag_sets)], dtype=bool)
    for s, e in _contiguous_runs(tag_mask):
        nights = e - s + 1
        if MIN_TRIP_NIGHTS <= nights <= MAX_TRIP_NIGHTS and df.loc[s, "date"] >= min_trip_date:
            candidates.append((s, e))
    candidates.sort(key=lambda x: x[0])

    any_trip = bridged.copy()
    for s, e in candidates:
        any_trip[s : e + 1] = True

    clean_home = df["clean_home"].fillna(False).astype(bool).to_numpy()
    trips: list[dict[str, Any]] = []

    for s, e in candidates:
        trip_tags = set().union(*(tag_sets[i] for i in range(s, e + 1)))
        if trip_tags & ILLNESS_TAGS:
            continue
        sub = df.iloc[s : e + 1]
        kind = _classify_kind(sub, trip_tags, home_offset)

        b_start = max(0, s - BASE_WINDOW)
        base_idx = [i for i in range(b_start, s) if clean_home[i]]
        if len(base_idx) < MIN_BASE_NIGHTS:
            continue

        baselines: dict[str, tuple[float, float]] = {}
        for col, (_, _, _, _, floor) in METRICS.items():
            if col not in df.columns:
                continue
            vals = pd.to_numeric(df.iloc[base_idx][col], errors="coerce").dropna().to_numpy(dtype=float)
            if len(vals) >= MIN_BASE_NIGHTS:
                med = float(np.median(vals))
                mad = max(float(np.median(np.abs(vals - med)) * 1.4826), floor)
                baselines[col] = (med, mad)
        if not baselines:
            continue

        during_dev = {
            col: (
                float(np.median(pd.to_numeric(sub[col], errors="coerce").dropna().to_numpy(dtype=float) - baselines[col][0]))
                if (col in baselines and pd.to_numeric(sub[col], errors="coerce").notna().any())
                else None
            )
            for col in METRICS
        }

        k_devs: dict[int, dict[str, float | None]] = {}
        k_valid_row: dict[int, int] = {}
        for k in range(MAX_RETURN_K + 2):
            idx = e + 1 + k
            if idx >= n or (k >= 1 and any_trip[idx]):
                break
            if tag_sets[idx] & ILLNESS_TAGS:
                continue
            k_valid_row[k] = idx
            k_devs[k] = {
                col: (
                    float(pd.to_numeric(df.loc[idx, col], errors="coerce") - baselines[col][0])
                    if (col in baselines and pd.notna(df.loc[idx, col]))
                    else None
                )
                for col in METRICS
            }

        k1_3_dev = {
            col: (
                float(np.mean([k_devs[k][col] for k in (1, 2, 3) if k in k_devs and k_devs[k].get(col) is not None]))
                if any(k in k_devs and k_devs[k].get(col) is not None for k in (1, 2, 3))
                else None
            )
            for col in METRICS
        }

        rebound: int | None = None
        if "hrv" in baselines and "rhr" in baselines:
            h_med, h_mad = baselines["hrv"]
            r_med, r_mad = baselines["rhr"]

            def _is_ok(ki: int) -> bool | None:
                if ki not in k_valid_row:
                    return None
                ri = k_valid_row[ki]
                hv, rv = df.loc[ri, "hrv"], df.loc[ri, "rhr"]
                if pd.isna(hv) or pd.isna(rv):
                    return None
                return bool((float(hv) >= h_med - h_mad) and (float(rv) <= r_med + r_mad))

            obs = 0
            found = None
            for k in range(1, MAX_RETURN_K + 1):
                ok0 = _is_ok(k)
                if ok0 is not None:
                    obs += 1
                if ok0 is True and _is_ok(k + 1) is True:
                    found = k
                    break
            if found is not None:
                rebound = found
            elif obs >= 3:
                rebound = MAX_RETURN_K + 1

        trips.append({
            "start": df.loc[s, "date"].strftime("%Y-%m-%d"),
            "end": df.loc[e, "date"].strftime("%Y-%m-%d"),
            "nights": int(e - s + 1),
            "kind": kind,
            "rebound": rebound,
            "during_dev": during_dev,
            "k1_3_dev": k1_3_dev,
            "k_devs": k_devs,
        })
    return trips


def run(df: pd.DataFrame) -> tuple[list[Finding], dict[str, Any]]:
    """Run multi-source travel recovery analysis."""
    if df is None or df.empty or "sleep_present" not in df.columns or (df["sleep_present"] == 1).sum() < 20:
        return [], {
            "skipped": SkippedModule(
                "travel",
                "Travel cost & rebound",
                "Needs sleep and HRV or resting HR data with timezone shifts to measure trip recovery.",
                ["sleep", "hrv or rhr"],
            )
        }

    work = df.sort_values("date").reset_index(drop=True).copy()
    work["date"] = pd.to_datetime(work["date"])
    if "away" not in work.columns or "clean_home" not in work.columns:
        return [], {"trips": [], "curve": []}

    home_off = infer_home_tz_offset(work["tz_offset_h"]) if "tz_offset_h" in work.columns else None
    trips = _detect_trips(work, home_off)
    if not trips:
        return [], {"trips": [], "curve": []}

    rng = np.random.default_rng(20261209)
    all_tests: list[tuple[str, dict[str, Any]]] = []

    def _run_test(key: str, vals: list[float]) -> dict[str, Any] | None:
        res = _trip_bootstrap_stat(vals, "mean", rng)
        if res is not None:
            all_tests.append((key, res))
        return res

    overall_post = {col: _run_test(f"post_{col}", [t["k1_3_dev"][col] for t in trips if t["k1_3_dev"][col] is not None]) for col in METRICS}
    overall_during = {col: _run_test(f"during_{col}", [t["during_dev"][col] for t in trips if t["during_dev"][col] is not None]) for col in METRICS}

    all_reb = [float(t["rebound"]) for t in trips if t["rebound"] is not None]
    overall_rebound = _trip_bootstrap_stat(all_reb, "median", rng) if len(all_reb) >= 3 else None

    qs = bh_fdr([r["p"] for _, r in all_tests])
    for (_, res), q in zip(all_tests, qs):
        res["q"] = q

    findings: list[Finding] = []
    post_valid = [(col, res) for col, res in overall_post.items() if res is not None]
    post_sig = [(col, res) for col, res in post_valid if _travel_confidence(res) != "null"]
    if post_valid:
        if post_sig:
            col, res = max(post_sig, key=lambda kv: (1 if kv[0] in PRIMARY_METRICS else 0, abs(kv[1]["est"] / kv[1]["sd"]) if kv[1]["sd"] > 0 else 0.0))
            conf = _travel_confidence(res)
            label, unit, good_hi, nd, _ = METRICS[col]
            word = "higher" if res["est"] > 0 else "lower"
            reb_bit = ""
            if overall_rebound is not None:
                reb_s = ">10" if overall_rebound["est"] > MAX_RETURN_K else f"{overall_rebound['est']:.0f}"
                reb_bit = f" Full HRV and resting HR rebound takes a median {reb_s} nights."
            txt = (
                f"After a trip, your {label} averages {abs(res['est']):.{nd}f}{unit} {word} than pre-trip baseline "
                f"over the first 3 nights back ({fmt_ci(res['ci'], nd, unit)}, n={res['n']} trips, {fmt_q(res['q'])}).{reb_bit}"
            )
            direction = "good" if ((res["est"] > 0) == good_hi) else "bad"
            title = "Recovery cost after trips"
        else:
            col, res = max(post_valid, key=lambda kv: abs(kv[1]["est"] / kv[1]["sd"]) if kv[1]["sd"] > 0 else 0.0)
            conf = "null"
            label, unit, _, nd, _ = METRICS[col]
            txt = (
                f"Looked, found nothing: across {len(trips)} qualifying trips, no post-trip (k=1..3) metric shift "
                f"survives FDR (largest: {label} {res['est']:+.{nd}f}{unit}, n={res['n']} trips, {fmt_q(res['q'])})."
            )
            direction = "neutral"
            title = "Post-trip recovery cost: none survives FDR"

        findings.append(
            Finding(
                id="travel_post_overall",
                module="travel",
                title=title,
                text=txt,
                confidence=conf,
                effect=_to_effect(res),
                n_text=f"n={res['n']} trips",
                q=res["q"],
                direction=direction,
                actionable=True,
                details=[
                    f"{t['start']}..{t['end']} ({t['nights']}n, {t['kind']}): HRV k1-3 {t['k1_3_dev']['hrv']:+.1f} ms"
                    if t["k1_3_dev"]["hrv"] is not None
                    else f"{t['start']}..{t['end']} ({t['nights']}n, {t['kind']})"
                    for t in trips[-8:]
                ],
            )
        )

    dur_valid = [(col, res) for col, res in overall_during.items() if res is not None]
    dur_sig = [(col, res) for col, res in dur_valid if _travel_confidence(res) != "null"]
    if dur_sig:
        col, res = max(dur_sig, key=lambda kv: abs(kv[1]["est"] / kv[1]["sd"]) if kv[1]["sd"] > 0 else 0.0)
        label, unit, good_hi, nd, _ = METRICS[col]
        word = "higher" if res["est"] > 0 else "lower"
        findings.append(
            Finding(
                id="travel_during",
                module="travel",
                title="Sleep and recovery while away",
                text=(
                    f"While away on trips, your {label} sits {abs(res['est']):.{nd}f}{unit} {word} than your pre-trip baseline "
                    f"({fmt_ci(res['ci'], nd, unit)}, n={res['n']} trips, {fmt_q(res['q'])})."
                ),
                confidence=_travel_confidence(res),
                effect=_to_effect(res),
                n_text=f"n={res['n']} trips",
                q=res["q"],
                direction="good" if ((res["est"] > 0) == good_hi) else "bad",
            )
        )

    if overall_rebound is not None:
        med_r = overall_rebound["est"]
        med_s = ">10" if med_r > MAX_RETURN_K else f"{med_r:.0f}"
        findings.append(
            Finding(
                id="travel_rebound",
                module="travel",
                title="Nights to rebound after travel",
                text=(
                    f"After returning home, HRV and resting HR return within 1 MAD of pre-trip normal in a median "
                    f"{med_s} nights (95% CI {overall_rebound['ci'][0]:.0f} to {overall_rebound['ci'][1]:.0f} nights, n={overall_rebound['n']} trips)."
                ),
                confidence="info",
                n_text=f"n={overall_rebound['n']} trips",
                direction="neutral",
            )
        )

    if not findings and trips:
        t0 = trips[0]
        n_trips = len(trips)
        t0_nights = int(t0["nights"])
        findings.append(
            Finding(
                id="travel_summary",
                module="travel",
                title="Travel detected (descriptive summary)",
                text=(
                    f"Detected {n_trips} qualifying {'trip' if n_trips == 1 else 'trips'} "
                    f"(latest: {t0['start']} to {t0['end']}, {t0_nights} {'night' if t0_nights == 1 else 'nights'}, {t0['kind']}). "
                    "Trip-level confidence intervals require at least 3 trips."
                ),
                confidence="info",
                n_text=f"n={n_trips} {'trip' if n_trips == 1 else 'trips'}",
            )
        )

    trips_ctx = [
        {
            "start": t["start"],
            "end": t["end"],
            "nights": t["nights"],
            "kind": t["kind"],
            "rebound": t["rebound"],
            "hrv_k1_3": _clean_float(t["k1_3_dev"]["hrv"], 2),
            "rhr_k1_3": _clean_float(t["k1_3_dev"]["rhr"], 2),
        }
        for t in trips
    ]
    return findings, {"trips": trips_ctx}

"""Module: travel cost and rebound curve ("What does a trip cost me, and how long to bounce back?").

Identifies trips across the sleep record (contiguous away==1 runs bridging single-night gaps,
2..35 nights, plus non-away travel/festival-tagged windows), classifies by timezone shift/festival,
skips trips overlapping illness tags, compares during-trip and post-trip nights (k=0..10)
against each trip's own pre-trip clean-home baseline (up to 21 nights, min 7), and runs a
trip-level bootstrap with BH FDR across all module tests.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .. import config
from ..findings import Finding, fmt_ci, fmt_q
from ..stats import Effect, bh_fdr

MIN_TRIP_NIGHTS = 2
MAX_TRIP_NIGHTS = 35
BASE_WINDOW = 21
MIN_BASE_NIGHTS = 7
MAX_RETURN_K = 10

ILLNESS_TAGS = {"illness", "illness_like"}

# metric: (label, unit, good_when_higher, decimals, mad_floor)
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


def _classify_kind(sub: pd.DataFrame, tags_union: set[str]) -> str:
    if "festival" in tags_union:
        return "festival"
    away_tz = sub.loc[sub["away"] == 1.0, "tz_offset_h"].dropna()
    tz_vals = away_tz if len(away_tz) else sub["tz_offset_h"].dropna()
    if len(tz_vals) == 0:
        return "same timezone"
    med_tz = float(np.median(tz_vals))
    home_offsets = config.HOME_OFFSET_HOURS or {0.0}
    if any(abs(med_tz - h) < 0.25 for h in home_offsets):
        return "same timezone"
    # Shortest signed shift from home timezone offset set
    nearest_home = min(home_offsets, key=lambda h: abs(med_tz - h))
    delta_h = int(round(med_tz - nearest_home))
    if abs(delta_h) == 0:
        return "same timezone"
    if abs(delta_h) == 1:
        return "1h timezone shift"
    if abs(delta_h) <= 3:
        return f"{abs(delta_h)}h {'west' if delta_h < 0 else 'east'}"
    return "long-haul timezone"


def _trip_bootstrap_stat(
    values: list[float],
    stat: str,
    rng: np.random.Generator,
    n_boot: int | None = None,
) -> dict[str, Any] | None:
    """Trip-level bootstrap for mean or median of trip-level values."""
    if n_boot is None:
        n_boot = config.BOOT_N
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
    return {
        "n": n,
        "est": est,
        "ci": (float(lo), float(hi)),
        "p": p,
        "q": None,
        "sd": float(arr.std(ddof=1)) if n > 1 else 0.0,
    }


def _travel_confidence(res: dict[str, Any] | None) -> str:
    """Spec thresholds: high n>=15 & CI excl 0 & q<0.05; medium >=10 & q<0.10; lead >=5 & q<0.10; else null."""
    if res is None:
        return "null"
    lo, hi = res["ci"]
    excl_zero = (lo > 0) or (hi < 0)
    q = res["q"] if res["q"] is not None else res["p"]
    if not excl_zero or q is None or q >= 0.10:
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
    """Wrap a trip-level bootstrap test result into Effect for Finding.rank compatibility."""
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


def _detect_trips(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Detect trips from away==1 runs (bridging 1-night gaps) plus non-away travel/festival windows."""
    n = len(df)
    away = (df["away"] == 1.0).to_numpy(dtype=bool)
    bridged = away.copy()
    for i in range(1, n - 1):
        if not bridged[i] and away[i - 1] and away[i + 1]:
            bridged[i] = True

    tag_sets = [_parse_tags(v) for v in df["ev_tags"]]
    away_runs = _contiguous_runs(bridged)

    min_trip_date = (
        df.loc[df["sleep_present"] == 1, "date"].min()
        if "sleep_present" in df.columns and (df["sleep_present"] == 1).any()
        else df["date"].min()
    )

    in_away_trip = np.zeros(n, dtype=bool)
    candidates: list[tuple[int, int, str]] = []
    for s, e in away_runs:
        nights = e - s + 1
        if MIN_TRIP_NIGHTS <= nights <= MAX_TRIP_NIGHTS and df.loc[s, "date"] >= min_trip_date:
            candidates.append((s, e, "away"))
            in_away_trip[s : e + 1] = True

    # Non-away travel-tagged and festival-tagged windows
    tag_mask = np.array(
        [("travel" in ts or "festival" in ts) and not in_away_trip[i] for i, ts in enumerate(tag_sets)],
        dtype=bool,
    )
    # Bridge single-night gaps inside tagged windows as well
    tag_bridged = tag_mask.copy()
    for i in range(1, n - 1):
        if not tag_bridged[i] and tag_mask[i - 1] and tag_mask[i + 1] and not in_away_trip[i]:
            tag_bridged[i] = True

    for s, e in _contiguous_runs(tag_bridged):
        nights = e - s + 1
        if MIN_TRIP_NIGHTS <= nights <= MAX_TRIP_NIGHTS and df.loc[s, "date"] >= min_trip_date:
            candidates.append((s, e, "tag"))

    candidates.sort(key=lambda x: x[0])

    # Mark all nights that belong to any trip or away==1 (used to guard return window)
    any_trip_night = bridged.copy()
    for s, e, _ in candidates:
        any_trip_night[s : e + 1] = True

    clean_home = df["clean_home"].astype(bool).to_numpy()
    trips: list[dict[str, Any]] = []

    for s, e, source in candidates:
        trip_tags: set[str] = set()
        for i in range(s, e + 1):
            trip_tags |= tag_sets[i]
        # Skip trips overlapping illness tags
        if trip_tags & ILLNESS_TAGS:
            continue

        sub = df.iloc[s : e + 1]
        kind = _classify_kind(sub, trip_tags)

        # Pre-trip baseline: up to 21 nights before start that are clean_home (need >= 7)
        b_start = max(0, s - BASE_WINDOW)
        base_idx = [i for i in range(b_start, s) if clean_home[i]]
        if len(base_idx) < MIN_BASE_NIGHTS:
            continue

        baselines: dict[str, tuple[float, float]] = {}
        for col, (_, _, _, _, floor) in METRICS.items():
            if col not in df.columns:
                continue
            vals = df.iloc[base_idx][col].dropna().to_numpy(dtype=float)
            if len(vals) >= MIN_BASE_NIGHTS:
                med = float(np.median(vals))
                mad = max(float(np.median(np.abs(vals - med)) * 1.4826), floor)
                baselines[col] = (med, mad)

        if not baselines:
            continue

        # During-trip median deviation
        during_dev: dict[str, float | None] = {}
        for col in METRICS:
            if col in baselines:
                med, _ = baselines[col]
                vals = sub[col].dropna().to_numpy(dtype=float)
                during_dev[col] = float(np.median(vals - med)) if len(vals) else None
            else:
                during_dev[col] = None

        # Post-trip return window k = 0..10 (plus k=11 for consecutive-night rebound check)
        k_devs: dict[int, dict[str, float | None]] = {}
        k_valid_row: dict[int, int] = {}
        for k in range(MAX_RETURN_K + 2):
            idx = e + 1 + k
            if idx >= n:
                break
            # Stop if another trip/away period begins on k >= 1
            if k >= 1 and any_trip_night[idx]:
                break
            # Skip illness-tagged return nights from contaminating recovery stats
            if tag_sets[idx] & ILLNESS_TAGS:
                continue
            k_valid_row[k] = idx
            row_devs: dict[str, float | None] = {}
            for col in METRICS:
                if col in baselines:
                    v = df.loc[idx, col]
                    row_devs[col] = float(v - baselines[col][0]) if pd.notna(v) else None
                else:
                    row_devs[col] = None
            k_devs[k] = row_devs

        # k = 1..3 mean deviation per metric
        k1_3_dev: dict[str, float | None] = {}
        for col in METRICS:
            vals = [k_devs[k][col] for k in (1, 2, 3) if k in k_devs and k_devs[k].get(col) is not None]
            k1_3_dev[col] = float(np.mean(vals)) if vals else None

        # Rebound night: first k >= 1 where hrv >= base_med - 1 MAD AND rhr <= base_med + 1 MAD
        # for that night and the next (k and k+1)
        rebound: int | None = None
        if "hrv" in baselines and "rhr" in baselines:
            hrv_med, hrv_mad = baselines["hrv"]
            rhr_med, rhr_mad = baselines["rhr"]

            def _is_ok(k_i: int) -> bool | None:
                if k_i not in k_valid_row:
                    return None
                r_idx = k_valid_row[k_i]
                hv = df.loc[r_idx, "hrv"]
                rv = df.loc[r_idx, "rhr"]
                if pd.isna(hv) or pd.isna(rv):
                    return None
                return bool((float(hv) >= hrv_med - hrv_mad) and (float(rv) <= rhr_med + rhr_mad))

            observed_return = 0
            found: int | None = None
            for k in range(1, MAX_RETURN_K + 1):
                ok_now = _is_ok(k)
                if ok_now is not None:
                    observed_return += 1
                ok_next = _is_ok(k + 1)
                if ok_now is True and ok_next is True:
                    found = k
                    break
            if found is not None:
                rebound = found
            elif observed_return >= 3:
                rebound = MAX_RETURN_K + 1  # 11 means ">10"

        trips.append(
            {
                "start": df.loc[s, "date"].strftime("%Y-%m-%d"),
                "end": df.loc[e, "date"].strftime("%Y-%m-%d"),
                "nights": int(e - s + 1),
                "kind": kind,
                "source": source,
                "rebound": rebound,
                "during_dev": during_dev,
                "k1_3_dev": k1_3_dev,
                "k_devs": k_devs,
                "n_base": len(base_idx),
            }
        )

    return trips


def _fmt_metric_effect(col: str, res: dict[str, Any], where: str) -> str:
    label, unit, _, nd, _ = METRICS[col]
    where_s = f" {where}" if where else ""
    return (
        f"{label}{where_s} {res['est']:+.{nd}f}{unit} "
        f"({fmt_ci(res['ci'], nd, unit)}, n={res['n']} trips, {fmt_q(res['q'])})"
    )


def run(df: pd.DataFrame) -> tuple[list[Finding], dict[str, Any]]:
    """Run travel cost & rebound analysis."""
    if df is None or df.empty:
        return [], {"error": "empty dataframe"}
    need_cols = {"date", "away", "tz_offset_h", "ev_tags", "clean_home"}
    missing = need_cols - set(df.columns)
    if missing:
        return [], {"error": f"missing columns: {sorted(missing)}"}

    work = df.sort_values("date").reset_index(drop=True).copy()
    work["date"] = pd.to_datetime(work["date"])

    trips = _detect_trips(work)
    if not trips:
        return [], {"error": "no qualifying trips found", "trips": [], "curve": [], "charts": {}}

    rng = np.random.default_rng(20261209)

    # Collect all hypothesis tests for BH FDR across the module
    all_tests: list[tuple[str, dict[str, Any]]] = []

    def _run_test(key: str, vals: list[float]) -> dict[str, Any] | None:
        res = _trip_bootstrap_stat(vals, "mean", rng)
        if res is not None:
            all_tests.append((key, res))
        return res

    # 1. Overall k=1..3 post-trip recovery cost
    overall_post: dict[str, dict[str, Any] | None] = {}
    for col in METRICS:
        overall_post[col] = _run_test(f"post_all_{col}", [t["k1_3_dev"][col] for t in trips if t["k1_3_dev"][col] is not None])

    # 2. Overall during-trip cost
    overall_during: dict[str, dict[str, Any] | None] = {}
    for col in METRICS:
        overall_during[col] = _run_test(f"during_all_{col}", [t["during_dev"][col] for t in trips if t["during_dev"][col] is not None])

    # 3. By kind (kinds with >= 4 trips)
    kind_counts: dict[str, list[dict[str, Any]]] = {}
    for t in trips:
        kind_counts.setdefault(t["kind"], []).append(t)

    by_kind_post: dict[str, dict[str, dict[str, Any] | None]] = {}
    by_kind_rebound: dict[str, dict[str, Any] | None] = {}
    for kind, kt in sorted(kind_counts.items(), key=lambda kv: -len(kv[1])):
        if len(kt) < 4:
            continue
        by_kind_post[kind] = {}
        for col in PRIMARY_METRICS:
            by_kind_post[kind][col] = _run_test(
                f"post_{kind}_{col}",
                [t["k1_3_dev"][col] for t in kt if t["k1_3_dev"][col] is not None],
            )
        reb_vals = [float(t["rebound"]) for t in kt if t["rebound"] is not None]
        by_kind_rebound[kind] = _trip_bootstrap_stat(reb_vals, "median", rng) if len(reb_vals) >= 4 else None

    # Overall rebound bootstrap (descriptive median, not a zero-difference hypothesis test)
    all_reb_vals = [float(t["rebound"]) for t in trips if t["rebound"] is not None]
    overall_rebound = _trip_bootstrap_stat(all_reb_vals, "median", rng) if len(all_reb_vals) >= 3 else None

    # Apply BH FDR across ALL effect tests in the module
    qs = bh_fdr([r["p"] for _, r in all_tests])
    for (_, res), q in zip(all_tests, qs):
        res["q"] = q

    # Build rebound curve k = 0..10
    curve: list[dict[str, Any]] = []
    for k in range(MAX_RETURN_K + 1):
        hrv_vals = [t["k_devs"][k]["hrv"] for t in trips if k in t["k_devs"] and t["k_devs"][k].get("hrv") is not None]
        rhr_vals = [t["k_devs"][k]["rhr"] for t in trips if k in t["k_devs"] and t["k_devs"][k].get("rhr") is not None]
        h_boot = _trip_bootstrap_stat(hrv_vals, "median", rng) if len(hrv_vals) >= 3 else None
        r_boot = _trip_bootstrap_stat(rhr_vals, "median", rng) if len(rhr_vals) >= 3 else None
        h_med = float(np.median(hrv_vals)) if hrv_vals else None
        r_med = float(np.median(rhr_vals)) if rhr_vals else None
        curve.append(
            {
                "k": k,
                "hrv": _clean_float(h_med, 2),
                "hrv_lo": _clean_float(h_boot["ci"][0], 2) if h_boot else None,
                "hrv_hi": _clean_float(h_boot["ci"][1], 2) if h_boot else None,
                "rhr": _clean_float(r_med, 2),
                "rhr_lo": _clean_float(r_boot["ci"][0], 2) if r_boot else None,
                "rhr_hi": _clean_float(r_boot["ci"][1], 2) if r_boot else None,
                "n": int(len(hrv_vals) if hrv_vals else len(rhr_vals)),
            }
        )

    findings: list[Finding] = []

    # --- Finding 1: Post-trip recovery cost (overall)
    post_valid = [(col, res) for col, res in overall_post.items() if res is not None]
    post_sig = [(col, res) for col, res in post_valid if _travel_confidence(res) != "null"]
    if post_valid:
        if post_sig:
            # Prefer HRV/RHR/score if significant, otherwise largest |est/sd|
            def _post_key(item: tuple[str, dict[str, Any]]) -> tuple[int, float]:
                c, r = item
                prio = 1 if c in PRIMARY_METRICS else 0
                es = abs(r["est"] / r["sd"]) if r["sd"] > 0 else 0.0
                return (prio, es)

            head_col, head_res = max(post_sig, key=_post_key)
            conf = _travel_confidence(head_res)
            label, unit, good_hi, nd, _ = METRICS[head_col]
            good = (head_res["est"] > 0) == good_hi
            word = "higher" if head_res["est"] > 0 else "lower"
            reb_bit = ""
            if overall_rebound is not None:
                reb_med = overall_rebound["est"]
                reb_str = ">10" if reb_med > MAX_RETURN_K else f"{reb_med:.0f}"
                reb_bit = f" Full HRV+RHR rebound takes a median {reb_str} nights (n={overall_rebound['n']} HRV-era trips)."
            txt = (
                f"After a trip, your {label} averages {abs(head_res['est']):.{nd}f}{unit} {word} than your pre-trip clean-home "
                f"normal across the first 3 nights back (k=1..3, {fmt_ci(head_res['ci'], nd, unit)}, n={head_res['n']} trips, {fmt_q(head_res['q'])}).{reb_bit} "
                f"Caveat: earlier trips without overnight HRV or sleep scores contribute only to the metrics recorded at the time."
            )
            direction = "good" if good else "bad"
        else:
            head_col, head_res = max(post_valid, key=lambda item: abs(item[1]["est"] / item[1]["sd"]) if item[1]["sd"] > 0 else 0.0)
            conf = "null"
            label, unit, _, nd, _ = METRICS[head_col]
            txt = (
                f"Looked, found nothing: across {len(trips)} qualifying trips, no post-trip (k=1..3) metric shift "
                f"survives FDR (largest: {label} {head_res['est']:+.{nd}f}{unit}, {fmt_ci(head_res['ci'], nd, unit)}, "
                f"n={head_res['n']} trips, {fmt_q(head_res['q'])})."
            )
            direction = "neutral"

        details = [
            f"{'*' if _travel_confidence(res) != 'null' else ' '} k=1..3 {_fmt_metric_effect(col, res, 'vs pre-trip')}"
            for col, res in post_valid
        ]
        for t in trips[-10:]:
            h_s = f"{t['k1_3_dev']['hrv']:+.1f} ms" if t["k1_3_dev"]["hrv"] is not None else "n/a"
            r_s = f"{t['k1_3_dev']['rhr']:+.1f} bpm" if t["k1_3_dev"]["rhr"] is not None else "n/a"
            rb_s = ">10" if t["rebound"] == MAX_RETURN_K + 1 else (str(t["rebound"]) if t["rebound"] is not None else "n/a")
            details.append(f"  {t['start']}..{t['end']} ({t['nights']}n, {t['kind']}): HRV k1-3 {h_s}, RHR k1-3 {r_s}, rebound {rb_s}n")

        findings.append(
            Finding(
                id="travel_post_overall",
                module="travel",
                title="Recovery cost after trips" if conf != "null" else "Post-trip recovery cost: none survives FDR",
                text=txt,
                confidence=conf,
                effect=_to_effect(head_res),
                n_text=f"n={head_res['n']} trips (of {len(trips)} total)",
                q=head_res["q"],
                direction=direction,
                actionable=True,
                details=details,
                extra={"n_trips_total": len(trips)},
            )
        )

    # --- Finding 2: By trip kind
    for kind, k_tests in by_kind_post.items():
        k_valid = [(col, res) for col, res in k_tests.items() if res is not None]
        if not k_valid:
            continue
        k_sig = [(col, res) for col, res in k_valid if _travel_confidence(res) != "null"]
        kt_all = kind_counts[kind]
        reb = by_kind_rebound.get(kind)
        reb_sent = ""
        if reb is not None:
            r_val = ">10" if reb["est"] > MAX_RETURN_K else f"{reb['est']:.0f}"
            reb_sent = f" HRV+RHR rebound takes a median {r_val} nights (95% CI {reb['ci'][0]:.0f} to {reb['ci'][1]:.0f}, n={reb['n']} HRV-era trips)."

        slug = kind.lower().replace(" / ", "_").replace(" ", "_")
        if k_sig:
            # Prefer HRV if significant
            sig_dict = dict(k_sig)
            if "hrv" in sig_dict:
                h_col, h_res = "hrv", sig_dict["hrv"]
            else:
                h_col, h_res = max(k_sig, key=lambda item: abs(item[1]["est"] / item[1]["sd"]) if item[1]["sd"] > 0 else 0.0)
            conf = _travel_confidence(h_res)
            label, unit, good_hi, nd, _ = METRICS[h_col]
            good = (h_res["est"] > 0) == good_hi
            rel_word = "above" if h_res["est"] > 0 else "below"
            txt = (
                f"After a {kind} trip, your {label} is ~{abs(h_res['est']):.{nd}f}{unit} {rel_word} your pre-trip normal "
                f"for the first 3 nights home ({fmt_ci(h_res['ci'], nd, unit)}, n={h_res['n']} trips, {fmt_q(h_res['q'])}).{reb_sent} "
                f"Total {kind} trips analysed: {len(kt_all)}."
            )
            direction = "good" if good else "bad"
        else:
            h_col, h_res = max(k_valid, key=lambda item: abs(item[1]["est"] / item[1]["sd"]) if item[1]["sd"] > 0 else 0.0)
            conf = "null"
            label, unit, _, nd, _ = METRICS[h_col]
            if h_res["n"] < 5:
                reason = f"too few trips (n={h_res['n']}, below the 5-trip minimum for a lead)"
            else:
                reason = "no k=1..3 recovery shift survives FDR"
            txt = (
                f"Looked, found nothing: after {kind} trips (n={len(kt_all)} total), {reason} "
                f"(largest: {label} {h_res['est']:+.{nd}f}{unit}, {fmt_ci(h_res['ci'], nd, unit)}, n={h_res['n']} trips, {fmt_q(h_res['q'])})."
            )
            direction = "neutral"

        details = [
            f"{'*' if _travel_confidence(res) != 'null' else ' '} k=1..3 {_fmt_metric_effect(col, res, '')}"
            for col, res in k_valid
        ]
        findings.append(
            Finding(
                id=f"travel_kind_{slug}",
                module="travel",
                title=f"Trips ({kind}): post-trip impact" if conf != "null" else f"Trips ({kind}): no post-trip shift",
                text=txt,
                confidence=conf,
                effect=_to_effect(h_res),
                n_text=f"n={h_res['n']} trips",
                q=h_res["q"],
                direction=direction,
                actionable=True,
                details=details,
                extra={"kind": kind, "n_trips": len(kt_all)},
            )
        )

    # --- Finding 3: During-trip cost
    dur_valid = [(col, res) for col, res in overall_during.items() if res is not None]
    dur_sig = [(col, res) for col, res in dur_valid if _travel_confidence(res) != "null"]
    if dur_valid:
        if dur_sig:
            h_col, h_res = max(dur_sig, key=lambda item: abs(item[1]["est"] / item[1]["sd"]) if item[1]["sd"] > 0 else 0.0)
            conf = _travel_confidence(h_res)
            label, unit, good_hi, nd, _ = METRICS[h_col]
            good = (h_res["est"] > 0) == good_hi
            word = "higher" if h_res["est"] > 0 else "lower"
            other_sig = [
                f"{METRICS[c][0]} {r['est']:+.{METRICS[c][3]}f}{METRICS[c][1]}"
                for c, r in dur_sig
                if c != h_col
            ]
            other_txt = f" Other during-trip shifts: {', '.join(other_sig)}." if other_sig else ""
            txt = (
                f"While away on trips, your {label} sits {abs(h_res['est']):.{nd}f}{unit} {word} than your pre-trip clean-home "
                f"baseline ({fmt_ci(h_res['ci'], nd, unit)}, n={h_res['n']} trips, {fmt_q(h_res['q'])}).{other_txt} "
                f"Caveat: travel mixes timezone shifts, unfamiliar beds, schedule changes and social dining."
            )
            direction = "good" if good else "bad"
        else:
            h_col, h_res = max(dur_valid, key=lambda item: abs(item[1]["est"] / item[1]["sd"]) if item[1]["sd"] > 0 else 0.0)
            conf = "null"
            label, unit, _, nd, _ = METRICS[h_col]
            txt = (
                f"Looked, found nothing: while away on trips (n={len(trips)}), no during-trip sleep or recovery metric shift "
                f"survives FDR (largest: {label} {h_res['est']:+.{nd}f}{unit}, {fmt_ci(h_res['ci'], nd, unit)}, "
                f"n={h_res['n']} trips, {fmt_q(h_res['q'])})."
            )
            direction = "neutral"

        details = [
            f"{'*' if _travel_confidence(res) != 'null' else ' '} during trip {_fmt_metric_effect(col, res, 'vs pre-trip')}"
            for col, res in dur_valid
        ]
        findings.append(
            Finding(
                id="travel_during",
                module="travel",
                title="Sleep and recovery while away" if conf != "null" else "During-trip sleep: no reliable shift",
                text=txt,
                confidence=conf,
                effect=_to_effect(h_res),
                n_text=f"n={h_res['n']} trips",
                q=h_res["q"],
                direction=direction,
                actionable=False,
                details=details,
            )
        )

    # --- Finding 4: How many nights to rebound (descriptive summary)
    if overall_rebound is not None:
        med_r = overall_rebound["est"]
        lo_r, hi_r = overall_rebound["ci"]
        med_s = ">10" if med_r > MAX_RETURN_K else f"{med_r:.0f}"
        n_gt10 = sum(1 for v in all_reb_vals if v > MAX_RETURN_K)
        kind_bits = []
        for kind, reb in by_kind_rebound.items():
            if reb is not None:
                kv = ">10" if reb["est"] > MAX_RETURN_K else f"{reb['est']:.0f}"
                kind_bits.append(f"{kind}: median {kv}n (n={reb['n']})")
        kind_s = (" By trip type: " + "; ".join(kind_bits) + ".") if kind_bits else ""
        txt = (
            f"After returning home, your HRV and resting HR both return within 1 MAD of pre-trip normal for two consecutive "
            f"nights in a median {med_s} nights (95% bootstrap CI {lo_r:.0f} to {hi_r:.0f} nights, n={overall_rebound['n']} HRV-era trips; "
            f"{n_gt10} took >10 nights).{kind_s} Plan easy training during that bounce-back window."
        )
        reb_details = [
            f"k={row['k']}: median HRV dev {row['hrv']:+.1f} ms [{row['hrv_lo']:+.1f}, {row['hrv_hi']:+.1f}], "
            f"RHR dev {row['rhr']:+.1f} bpm (n={row['n']})"
            for row in curve
            if row["hrv"] is not None and row["hrv_lo"] is not None and row["rhr"] is not None
        ]
        findings.append(
            Finding(
                id="travel_rebound",
                module="travel",
                title="How many nights to rebound after travel",
                text=txt,
                confidence="info",
                n_text=f"n={overall_rebound['n']} HRV-era trips ({len(trips)} total)",
                direction="neutral",
                actionable=True,
                details=reb_details,
                extra={"median_rebound": med_r, "rebound_ci": list(overall_rebound["ci"])},
            )
        )

    # --- Fallback descriptive finding when 1-2 trips are detected (below bootstrap minimum of 3)
    if not findings and trips:
        parts = []
        det_lines = []
        for t in trips:
            d_hrv = t["during_dev"].get("hrv")
            d_sc = t["during_dev"].get("score")
            k_hrv = t["k1_3_dev"].get("hrv")
            k_rhr = t["k1_3_dev"].get("rhr")
            rb_s = ">10" if t["rebound"] == MAX_RETURN_K + 1 else (str(t["rebound"]) if t["rebound"] is not None else "n/a")
            bits = [f"{t['start']} to {t['end']} ({t['nights']} nights, {t['kind']})"]
            if d_hrv is not None:
                bits.append(f"during-trip HRV {d_hrv:+.1f} ms")
            if d_sc is not None:
                bits.append(f"sleep score {d_sc:+.1f} pts")
            if k_hrv is not None:
                bits.append(f"first 3 nights back HRV {k_hrv:+.1f} ms")
            if k_rhr is not None:
                bits.append(f"RHR {k_rhr:+.1f} bpm")
            if t["rebound"] is not None:
                bits.append(f"rebound in {rb_s} night(s)")
            parts.append(", ".join(bits))
            det_lines.append(
                f"{t['start']}..{t['end']} ({t['nights']}n, {t['kind']}): "
                f"during HRV {f'{d_hrv:+.1f} ms' if d_hrv is not None else 'n/a'}, "
                f"k=1..3 HRV {f'{k_hrv:+.1f} ms' if k_hrv is not None else 'n/a'}, "
                f"RHR {f'{k_rhr:+.1f} bpm' if k_rhr is not None else 'n/a'}, rebound {rb_s}n"
            )
        txt = (
            f"Detected {len(trips)} qualifying trip(s) in your record: "
            + "; ".join(parts)
            + ". Trip-level statistical CIs require at least 3 trips; treat this as a descriptive readout."
        )
        findings.append(
            Finding(
                id="travel_summary",
                module="travel",
                title="Travel detected (descriptive summary)",
                text=txt,
                confidence="info",
                n_text=f"n={len(trips)} trip(s)",
                direction="neutral",
                actionable=True,
                details=det_lines,
                extra={"n_trips_total": len(trips)},
            )
        )

    # Shape ctx strictly to contract
    trips_ctx = [
        {
            "start": t["start"],
            "end": t["end"],
            "nights": t["nights"],
            "kind": t["kind"],
            "rebound": t["rebound"],
            "hrv_k1_3": _clean_float(t["k1_3_dev"]["hrv"], 2),
            "rhr_k1_3": _clean_float(t["k1_3_dev"]["rhr"], 2),
            "score_k1_3": _clean_float(t["k1_3_dev"]["score"], 2),
        }
        for t in trips
    ]

    return findings, {"trips": trips_ctx, "curve": curve, "charts": {}}

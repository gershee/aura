"""Module: multi-source training look-back (volume, boom-bust, long runs, intensity, recovery)."""
from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import pandas as pd

from ..findings import Finding, SkippedModule, fmt_ci, fmt_q
from ..stats import bh_fdr, compare, confidence


def _as_date(val: Any) -> dt.date:
    if isinstance(val, pd.Timestamp):
        return val.date()
    if isinstance(val, dt.datetime):
        return val.date()
    if isinstance(val, dt.date):
        return val
    return dt.date.fromisoformat(str(val)[:10])


def _monday_of(d: dt.date) -> dt.date:
    return d - dt.timedelta(days=d.weekday())


def _pace_str(p: float | None) -> str:
    if p is None or (isinstance(p, float) and (math.isnan(p) or math.isinf(p))):
        return "n/a"
    total_sec = int(round(float(p) * 60.0))
    return f"{total_sec // 60}:{total_sec % 60:02d}/mi"


def _boom_bust(miles_seq: list[float], min_prev: float = 0.0) -> float | None:
    changes = []
    for i in range(1, len(miles_seq)):
        prev, cur = miles_seq[i - 1], miles_seq[i]
        if prev > min_prev:
            changes.append(abs(cur - prev) / prev * 100.0)
    return float(np.mean(changes)) if changes else None


def run(
    df: pd.DataFrame,
    activities: list[dict[str, Any]] | None = None,
    runs_analysed: pd.DataFrame | None = None,
    lookback_weeks: int = 26,
) -> tuple[list[Finding], dict[str, Any]]:
    """Run multi-source 26-week training look-back analysis."""
    runs_raw = [a for a in (activities or []) if a.get("is_run")]
    if df is None or df.empty or len(runs_raw) < 10:
        return [], {
            "skipped": SkippedModule(
                "training",
                "Training pattern",
                "Needs at least 10 logged runs to evaluate weekly volume, long-run placement, and recovery response.",
                ["activities"],
            )
        }

    work = df.sort_values("date").reset_index(drop=True).copy()
    work["date"] = pd.to_datetime(work["date"])
    today = work["date"].max().date()

    rdf = runs_analysed.copy() if (runs_analysed is not None and not runs_analysed.empty) else pd.DataFrame(runs_raw)
    rdf["date_obj"] = rdf["date"].map(_as_date)
    rdf = rdf[rdf["date_obj"] <= today].copy()
    rdf["date"] = pd.to_datetime(rdf["date_obj"])
    for col in ("miles", "min", "avg_hr", "pace_min_mi", "load", "pace150", "ef"):
        rdf[col] = pd.to_numeric(rdf[col], errors="coerce") if col in rdf.columns else np.nan
    rdf["miles"] = rdf["miles"].fillna(0.0)
    rdf["week_start"] = rdf["date_obj"].map(_monday_of)
    rdf["dow"] = rdf["date_obj"].map(lambda d: d.strftime("%a"))

    mon_this = _monday_of(today)
    win_start = mon_this - dt.timedelta(weeks=lookback_weeks)
    complete_weeks = [win_start + dt.timedelta(weeks=i) for i in range(lookback_weeks)]

    wk_miles: dict[dt.date, float] = {}
    wk_runs: dict[dt.date, int] = {}
    for row in rdf.itertuples(index=False):
        wk_miles[row.week_start] = wk_miles.get(row.week_start, 0.0) + float(row.miles)
        wk_runs[row.week_start] = wk_runs.get(row.week_start, 0) + 1

    comp_miles = [wk_miles.get(ws, 0.0) for ws in complete_weeks]
    comp_runs = [wk_runs.get(ws, 0) for ws in complete_weeks]
    total_mi = float(sum(comp_miles))
    mean_wk = float(np.mean(comp_miles)) if comp_miles else 0.0
    med_wk = float(np.median(comp_miles)) if comp_miles else 0.0
    last4_mean = float(np.mean(comp_miles[-4:])) if len(comp_miles) >= 4 else mean_wk
    weeks_zero = sum(1 for c in comp_runs if c == 0)
    consistency_ge3 = (sum(1 for c in comp_runs if c >= 3) / len(comp_runs)) if comp_runs else 0.0
    boom_bust = _boom_bust(comp_miles, min_prev=0.0)
    bb_flag = bool(boom_bust is not None and boom_bust > 35.0)

    win_runs = rdf[(rdf["date_obj"] >= win_start) & (rdf["date_obj"] <= today)].copy()
    findings: list[Finding] = []

    findings.append(
        Finding(
            id="train_volume",
            module="training",
            title=f"Volume pattern: sawtooth swings around {last4_mean:.0f} mi/wk" if bb_flag else "Running volume and weekly consistency",
            text=(
                f"Over {len(complete_weeks)} complete weeks, you logged {total_mi:.1f} mi "
                f"(mean {mean_wk:.1f} mi/wk, median {med_wk:.1f} mi/wk; last 4 weeks {last4_mean:.1f} mi/wk). "
                f"Weeks with 3+ runs: {100.0 * consistency_ge3:.0f}%; zero-run weeks: {weeks_zero}. "
                + (f"Week-to-week volume swings average {boom_bust:.0f}%." if boom_bust is not None else "")
            ).strip(),
            confidence="info",
            direction="bad" if bb_flag else "neutral",
            actionable=bb_flag or (consistency_ge3 < 0.5),
            n_text=f"n={len(win_runs)} runs ({lookback_weeks} wks)",
            extra={"no_headline": True},
        )
    )

    # Long runs (>= 8.0 mi)
    long_df = win_runs[win_runs["miles"] >= 8.0].copy()
    sun_n = int((long_df["dow"] == "Sun").sum())
    sat_n = int((long_df["dow"] == "Sat").sum())
    n_long = int(len(long_df))
    long_summary = {
        "n": n_long,
        "sun_n": sun_n,
        "sat_n": sat_n,
        "longest_mi": round(float(long_df["miles"].max()), 2) if n_long else None,
    }
    if n_long > 0:
        per_4wk = n_long / max(1.0, lookback_weeks / 4.0)
        sat_warn = (
            f" More fell on Saturday than Sunday ({sat_n} vs {sun_n}), stacking long-run strain onto Saturday night."
            if sat_n > sun_n
            else ""
        )
        findings.append(
            Finding(
                id="train_long",
                module="training",
                title="Long runs: frequency and weekend placement",
                text=(
                    f"You completed {n_long} long runs (8.0+ mi) over the last {lookback_weeks} weeks "
                    f"({per_4wk:.1f} per 4 weeks; longest {long_summary['longest_mi']:.1f} mi). "
                    f"Weekend split: {sun_n} on Sunday vs {sat_n} on Saturday.{sat_warn}"
                ),
                confidence="lead" if n_long < 5 else "info",
                direction="bad" if (sat_n > sun_n and n_long >= 3) else "neutral",
                actionable=bool(sat_n > sun_n and n_long >= 2),
                n_text=f"n={n_long} long runs",
                extra={"no_headline": True},
            )
        )

    # Pace-based intensity mix (plus HR stream zones if present)
    p150_med = win_runs["pace150"].dropna().median() if "pace150" in win_runs.columns else np.nan
    p_ref = round(float(p150_med) * 20.0) / 20.0 if pd.notna(p150_med) else 8.8
    pace_runs = win_runs.dropna(subset=["pace_min_mi"]).copy()
    p_easy = p_steady = p_hard = 0.0
    for r in pace_runs.itertuples(index=False):
        dur = float(r.min) if pd.notna(r.min) and r.min > 0 else float(r.miles * r.pace_min_mi)
        if r.pace_min_mi >= p_ref:
            p_easy += dur
        elif r.pace_min_mi < p_ref - 0.75:
            p_hard += dur
        else:
            p_steady += dur
    p_tot = p_easy + p_steady + p_hard
    intensity_ctx = {}
    if p_tot > 0:
        easy_pct = round(100.0 * p_easy / p_tot, 1)
        steady_pct = round(100.0 * p_steady / p_tot, 1)
        hard_pct = round(100.0 * p_hard / p_tot, 1)
        below_hard = round(easy_pct + steady_pct, 1)
        intensity_ctx = {
            "easy_pct": easy_pct,
            "steady_pct": steady_pct,
            "hard_pct": hard_pct,
            "pct_below_hard": below_hard,
            "p_ref": p_ref,
        }
        findings.append(
            Finding(
                id="train_intensity",
                module="training",
                title="Intensity mix across runs",
                text=(
                    f"Across {len(pace_runs)} runs in the last {lookback_weeks} weeks (reference aerobic pace {_pace_str(p_ref)}), "
                    f"effort splits {easy_pct:.0f}% easy, {steady_pct:.0f}% steady, and {hard_pct:.0f}% hard "
                    f"({below_hard:.0f}% below hard threshold vs an 80% aerobic target)."
                ),
                confidence="info",
                direction="bad" if hard_pct > 25.0 else ("good" if below_hard >= 80.0 else "neutral"),
                actionable=bool(hard_pct > 25.0),
                n_text=f"n={len(pace_runs)} runs",
                extra={"no_headline": True},
            )
        )

    # Next-night recovery response by run size (only if HRV/score data exist)
    rec_buckets_ctx: list[dict[str, Any]] = []
    if "hrv_dev" in work.columns and work["hrv_dev"].notna().sum() >= 30 and "clean_home" in work.columns:
        clean = work["clean_home"].fillna(False).astype(bool)
        next_clean = clean & clean.shift(-1, fill_value=False)
        mi_s = pd.to_numeric(work["run_miles"], errors="coerce").fillna(0.0)
        hrv_next = pd.to_numeric(work["hrv_dev"], errors="coerce").shift(-1)
        no_run = mi_s == 0.0

        tests = []
        bucket_defs = [
            ("short", "Short (<5 mi)", (mi_s > 0.0) & (mi_s < 5.0)),
            ("medium", "Medium (5\u20138 mi)", (mi_s >= 5.0) & (mi_s < 8.0)),
            ("long", "Long (8+ mi)", mi_s >= 8.0),
        ]
        for bkey, blab, bmask in bucket_defs:
            sub_mask = next_clean & (bmask | no_run)
            if int((sub_mask & bmask).sum()) < 5:
                continue
            eff = compare(hrv_next.where(sub_mask).to_numpy(float), bmask.where(sub_mask).astype(float).to_numpy(float))
            if eff is not None:
                tests.append((bkey, blab, eff))
        if tests:
            qs = bh_fdr([t[2].p for t in tests])
            for (bkey, blab, eff), q in zip(tests, qs):
                eff.q = q
                rec_buckets_ctx.append({"bucket": bkey, "label": blab, "diff_hrv": round(float(eff.diff), 2), "n": eff.n_exp, "q": round(float(q), 4) if q is not None else None})
            long_t = next((t for t in tests if t[0] == "long"), tests[-1])
            eff_l = long_t[2]
            conf_l = confidence(eff_l)
            findings.append(
                Finding(
                    id="train_recovery",
                    module="training",
                    title="Next-night recovery cost by run size",
                    text=(
                        f"{long_t[1]} runs shift next-night HRV by {eff_l.diff:+.1f} ms vs rest days "
                        f"({fmt_ci(eff_l.ci, 1, ' ms')}, n={eff_l.n_exp} runs, {fmt_q(eff_l.q)})."
                    ),
                    confidence=conf_l,
                    effect=eff_l,
                    n_text=f"n={eff_l.n_exp} runs",
                    q=eff_l.q,
                    direction="bad" if (conf_l != "null" and eff_l.diff < 0) else "neutral",
                )
            )

    return findings, {
        "headline": {
            "complete_weeks": len(complete_weeks),
            "mean_weekly_miles": round(mean_wk, 2),
            "weeks_zero_runs": int(weeks_zero),
            "boom_bust_pct": round(boom_bust, 1) if boom_bust is not None else None,
        },
        "long_run_summary": long_summary,
        "intensity": intensity_ctx,
        "recovery_buckets": rec_buckets_ctx,
    }

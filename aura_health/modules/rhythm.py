"""Module: weekly rhythm and data-driven ideal week."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ..findings import Finding, SkippedModule, fmt_ci, fmt_q
from ..schema import fmt_clock
from ..stats import bh_fdr, compare, confidence, hinge_fit

DOW_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

DOW_OUTCOMES: list[tuple[str, str, str, str, bool, int]] = [
    ("score_dev", "next", "next-night sleep score", " pts", True, 1),
    ("hrv_dev", "next", "next-night HRV", " ms", True, 1),
    ("rhr_dev", "next", "next-night resting HR", " bpm", False, 1),
    ("sleep_stress_dev", "next", "next-night sleep stress", "", False, 1),
    ("in_bed_h_dev", "next", "next-night time in bed", " h", True, 2),
    ("asleep_h_dev", "next", "next-night asleep time", " h", True, 2),
    ("day_stress_dev", "same", "daytime stress", "", False, 1),
]


def _clean_float(val: Any, nd: int = 2) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, nd)


def run(df: pd.DataFrame) -> tuple[list[Finding], dict[str, Any]]:
    if df is None or df.empty:
        return [], {"skipped": SkippedModule("rhythm", "Weekly rhythm", "No data available.", ["sleep"])}

    sleep_metric = next(
        (c for c in ("score", "hrv", "in_bed_h", "asleep_h") if c in df.columns and df[c].notna().sum() >= 28),
        None,
    )
    if sleep_metric is None:
        return [], {
            "skipped": SkippedModule(
                "rhythm",
                "Weekly rhythm",
                "Needs at least 4 weeks of sleep or overnight HRV data — connect Garmin Connect or import Apple Health / Health Connect.",
                ["sleep or hrv"],
            )
        }

    work = df.sort_values("date").reset_index(drop=True).copy()
    work["date"] = pd.to_datetime(work["date"])
    work["dow_d"] = work["date"].dt.day_of_week.map(dict(enumerate(DOW_ORDER)))
    clean = work["clean_home"].astype(bool)

    if "day_stress_avg" in work.columns:
        ds_base = pd.to_numeric(work["day_stress_avg"], errors="coerce").where(clean).rolling(28, min_periods=10).median().shift(1)
        work["day_stress_dev"] = pd.to_numeric(work["day_stress_avg"], errors="coerce") - ds_base

    next_is_consec = (work["date"].shift(-1) - work["date"]) == pd.Timedelta(days=1)
    both_clean = clean & clean.shift(-1, fill_value=False) & next_is_consec

    avail_outcomes = []
    for col, src, label, unit, good_hi, nd in DOW_OUTCOMES:
        if col not in work.columns or work[col].notna().sum() < 20:
            continue
        if src == "next":
            work[f"next_{col}"] = pd.to_numeric(work[col], errors="coerce").shift(-1).where(both_clean)
        avail_outcomes.append((col, src, label, unit, good_hi, nd))

    for raw_col in ("score", "hrv", "hrv_dev", "in_bed_h", "asleep_h", "bed_h18"):
        if raw_col in work.columns:
            work[f"next_{raw_col}"] = pd.to_numeric(work[raw_col], errors="coerce").shift(-1).where(both_clean)

    dow_rows: list[dict[str, Any]] = []
    for d in DOW_ORDER:
        is_d = work["dow_d"] == d
        sub_act = work[clean & is_d]
        sub_pair = work[both_clean & is_d]

        steps = float(sub_act["day_steps"].mean()) if ("day_steps" in work and sub_act["day_steps"].notna().any()) else None
        run_share = float((sub_act["run_n"] > 0).mean()) if ("run_n" in work and len(sub_act)) else None
        run_days = sub_act[sub_act["run_n"] > 0] if "run_n" in work else pd.DataFrame()
        run_miles = float(run_days["run_miles"].mean()) if len(run_days) else None
        long_run_share = float((sub_act["run_miles"] >= 8.0).mean()) if ("run_miles" in work and len(sub_act)) else None

        next_metric_col = f"next_{sleep_metric}"
        metric_mean = float(sub_pair[next_metric_col].mean()) if (next_metric_col in sub_pair and sub_pair[next_metric_col].notna().any()) else None
        hrv_dev = float(sub_pair["next_hrv_dev"].mean()) if ("next_hrv_dev" in sub_pair and sub_pair["next_hrv_dev"].notna().any()) else None
        bed_med = float(sub_pair["next_bed_h18"].median()) if ("next_bed_h18" in sub_pair and sub_pair["next_bed_h18"].notna().any()) else None

        dow_rows.append({
            "dow": d,
            "n": int(sub_pair[next_metric_col].notna().sum()) if next_metric_col in sub_pair else 0,
            "primary": _clean_float(metric_mean, 1),
            "score": _clean_float(float(sub_pair["next_score"].mean()), 1) if ("next_score" in sub_pair and sub_pair["next_score"].notna().any()) else None,
            "hrv_dev": _clean_float(hrv_dev, 2),
            "steps": _clean_float(steps, 0),
            "run_share": _clean_float(run_share, 3),
            "run_miles": _clean_float(run_miles, 2),
            "long_run_share": _clean_float(long_run_share, 3),
            "bed": fmt_clock(bed_med),
        })

    tests: list[tuple[str, str, str, str, bool, int, Any]] = []
    for d in DOW_ORDER:
        is_d = (work["dow_d"] == d).astype(float)
        for col, src, label, unit, good_hi, nd in avail_outcomes:
            if src == "next":
                y = work[f"next_{col}"].where(both_clean)
                e = is_d.where(both_clean)
            else:
                y = work[col].where(clean)
                e = is_d.where(clean)
            eff = compare(y.to_numpy(dtype=float), e.to_numpy(dtype=float))
            if eff is not None:
                tests.append((d, col, label, unit, good_hi, nd, eff))

    qs = bh_fdr([t[6].p for t in tests])
    for t, q in zip(tests, qs):
        t[6].q = q

    sig = [t for t in tests if t[6].q is not None and t[6].q < 0.10 and t[6].ci_excludes_zero()]
    bad_dows = {d for d, col, _, _, good_hi, _, eff in sig if col != "day_stress_dev" and ((eff.diff > 0) != good_hi)}

    findings: list[Finding] = []
    if tests:
        det_lines = [
            f"{r['dow']} (n={r['n']}): next {sleep_metric} {r['primary']}, HRV dev {r['hrv_dev']} ms, "
            f"bed {r['bed'] or 'n/a'}, runs {100 * r['run_share']:.0f}%" if r["run_share"] is not None else f"{r['dow']} (n={r['n']})"
            for r in dow_rows
        ]
        if sig:
            pick = max(sig, key=lambda t: abs(t[6].g or 0.0))
            pdow, _, plab, punit, pgood, pnd, peff = pick
            conf = confidence(peff)
            good = (peff.diff > 0) == pgood
            parts = [
                f"{d} {label} {eff.diff:+.{nd}f}{unit} ({fmt_ci(eff.ci, nd, unit)}, {fmt_q(eff.q)})"
                for d, _, label, unit, _, nd, eff in sorted(sig, key=lambda t: -abs(t[6].g or 0.0))[:4]
            ]
            txt = (
                f"Across clean home days, your weekly rhythm shows {len(sig)} weekday {'shift' if len(sig) == 1 else 'shifts'} surviving FDR: "
                + "; ".join(parts)
                + f". Strongest: {pdow} {plab} ({peff.diff:+.{pnd}f}{punit}, n={peff.n_exp} vs {peff.n_ctl}, {fmt_q(peff.q)})."
            )
            title = f"Weekly rhythm: {pdow} stands out on {plab}"
            direction = "good" if good else "bad"
        else:
            pick = max(tests, key=lambda t: abs(t[6].g or 0.0))
            pdow, _, plab, punit, _, pnd, peff = pick
            conf = "null"
            txt = (
                f"Looked, found nothing: no weekday differs reliably from the other six after FDR "
                f"(largest: {pdow} {plab} {peff.diff:+.{pnd}f}{punit}, {fmt_ci(peff.ci, pnd, punit)}, {fmt_q(peff.q)})."
            )
            title = "Weekly rhythm: no weekday shift survives FDR"
            direction = "neutral"

        findings.append(
            Finding(
                id="rhythm_dow_effects",
                module="rhythm",
                title=title,
                text=txt,
                confidence=conf,
                effect=peff,
                n_text=f"n={peff.n_exp} vs {peff.n_ctl} clean home days",
                q=peff.q,
                direction=direction,
                actionable=True,
                details=det_lines,
            )
        )

    # Targets + ideal week
    clean_df = work[clean].dropna(subset=[sleep_metric])
    bed_target_h18 = 4.5
    in_bed_target = 8.0
    if len(clean_df) >= 20:
        q80 = float(clean_df[sleep_metric].quantile(0.80))
        top_q = clean_df[clean_df[sleep_metric] >= q80]
        if "bed_h18" in top_q and top_q["bed_h18"].notna().sum() >= 4:
            bed_target_h18 = float(top_q["bed_h18"].median())
        dur_col = "in_bed_h" if "in_bed_h" in top_q else ("asleep_h" if "asleep_h" in top_q else None)
        if dur_col and top_q[dur_col].notna().sum() >= 4:
            in_bed_target = float(top_q[dur_col].median())

    bed_ceiling_h18 = 5.5
    if "bed_h18" in clean_df and len(clean_df) >= 35:
        fit = hinge_fit(clean_df["bed_h18"].to_numpy(dtype=float), clean_df[sleep_metric].to_numpy(dtype=float))
        if fit and fit["bic_gain"] > 2.0 and fit["slope_above"] < fit["slope_below"] and 3.5 <= fit["break"] <= 7.5:
            bed_ceiling_h18 = float(fit["break"])

    targets = {
        "bed": fmt_clock(bed_target_h18) or "22:30",
        "bed_ceiling": fmt_clock(bed_ceiling_h18) or "23:30",
        "in_bed_h": round(in_bed_target, 1),
    }

    by_day = {r["dow"]: r for r in dow_rows}
    scored_days = [r for r in dow_rows if r["primary"] is not None]
    weakest = min(scored_days, key=lambda r: r["primary"])["dow"] if scored_days else "Fri"
    wk_opts = [d for d in ("Sat", "Sun") if d != weakest and by_day[d]["primary"] is not None] or ["Sun", "Sat"]
    long_run_day = max(wk_opts, key=lambda d: (by_day[d]["primary"] or 0.0, by_day[d]["long_run_share"] or 0.0))

    total_runs_wk = sum((r["run_share"] or 0.0) for r in dow_rows)
    n_run_days = max(2, min(5, int(round(total_runs_wk)))) if total_runs_wk > 0.5 else 0
    others = [d for d in DOW_ORDER if d != long_run_day]
    safe = sorted([d for d in others if d not in bad_dows], key=lambda d: (by_day[d]["run_share"] or 0.0), reverse=True)
    fb = sorted([d for d in others if d in bad_dows], key=lambda d: (by_day[d]["run_share"] or 0.0), reverse=True)
    chosen_other = (safe + fb)[: max(0, n_run_days - 1)]

    ideal_week: list[dict[str, str]] = []
    for d in DOW_ORDER:
        r = by_day[d]
        rs_pct = 100.0 * (r["run_share"] or 0.0)
        if n_run_days == 0:
            slot = "activity / recovery"
            note = f"Usual bedtime {r['bed'] or targets['bed']}."
        elif d == long_run_day:
            slot = "long run"
            note = f"Best weekend recovery night follows (run share {rs_pct:.0f}%)."
        elif d in chosen_other:
            slot = "run"
            note = f"Historically active day ({rs_pct:.0f}% run share) with solid next-night recovery."
        else:
            slot = "rest / easy"
            note = "Lower recovery cost on rest/mobility days."
        if d == weakest:
            note += f" Protect this night (weakest recovery night after {d}; respect {targets['bed_ceiling']} ceiling)."
        ideal_week.append({"day": d, "run": slot, "bed": targets["bed"], "note": note})

    findings.append(
        Finding(
            id="rhythm_ideal_week",
            module="rhythm",
            title="Your ideal week",
            text=(
                f"Lights out by {targets['bed']} (ceiling {targets['bed_ceiling']}) for ~{targets['in_bed_h']:.1f} h in bed. "
                f"Weakest following night is after {weakest}."
            ),
            confidence="info",
            n_text=f"n={int(both_clean.sum())} clean home nights",
            direction="good",
            actionable=True,
            details=[f"{r['day']}: {r['run']} | bed {r['bed']} — {r['note']}" for r in ideal_week],
            extra={"targets": targets},
        )
    )

    return findings, {"dow": dow_rows, "ideal_week": ideal_week, "targets": targets}

"""Module: weekly rhythm and data-driven ideal week ("My week, and my ideal week").

Profiles every weekday (day D) on clean-home rows:
- Day D activity & daytime load: steps, run share, mean run miles on run days,
  long-run share (>=8 mi), daytime stress, Body Battery low.
- Night following day D (row D+1, requiring both D and D+1 clean_home, HRV era):
  bedtime, sleep score, HRV dev, sleep stress, time in bed.
Tests each weekday vs the other six on night-after *_dev outcomes + daytime stress dev
(vs trailing 28-day median) using compare() + BH FDR. Builds a 7-row ideal week whose
every note cites your own numbers.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ..findings import Finding, fmt_ci, fmt_q
from ..stats import bh_fdr, compare, confidence, hinge_fit

DOW_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# (outcome_col, source_row: 'next'|'same', label, unit, good_when_higher, decimals)
DOW_OUTCOMES: list[tuple[str, str, str, str, bool, int]] = [
    ("score_dev", "next", "next-night sleep score", " pts", True, 1),
    ("hrv_dev", "next", "next-night HRV", " ms", True, 1),
    ("rhr_dev", "next", "next-night resting HR", " bpm", False, 1),
    ("sleep_stress_dev", "next", "next-night sleep stress", "", False, 1),
    ("in_bed_h_dev", "next", "next-night time in bed", " h", True, 2),
    ("day_stress_dev", "same", "daytime stress", "", False, 1),
]


def _clock(h18: float | None) -> str | None:
    if h18 is None or (isinstance(h18, float) and math.isnan(h18)):
        return None
    total_min = int(round(((float(h18) + 18.0) % 24.0) * 60.0)) % (24 * 60)
    return f"{total_min // 60:02d}:{total_min % 60:02d}"


def _clean_float(val: Any, nd: int = 2) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, nd)


def _norm_dow(series_date: pd.Series) -> pd.Series:
    return series_date.dt.day_of_week.map(dict(enumerate(DOW_ORDER)))


def _compute_targets(df_hrv_clean: pd.DataFrame) -> dict[str, Any]:
    """Compute lights-out target, hard ceiling (via hinge_fit), and time-in-bed target."""
    scored = df_hrv_clean.dropna(subset=["score"])
    if len(scored) >= 25:
        q80 = float(scored["score"].quantile(0.80))
        top_q = scored[scored["score"] >= q80]
        bed_target_h18 = float(top_q["bed_h18"].median()) if top_q["bed_h18"].notna().sum() >= 5 else 4.5
        in_bed_target = float(top_q["in_bed_h"].median()) if top_q["in_bed_h"].notna().sum() >= 5 else 8.2
        top_q_n = int(len(top_q))
        top_q_thr = q80
    else:
        bed_target_h18 = 4.5
        in_bed_target = 8.2
        top_q_n = 0
        top_q_thr = float("nan")

    # Hard bedtime ceiling via hinge_fit(bed_h18, score) on clean home nights; fallback 23:40 (5.667)
    bed_ceiling_h18 = 5.0 + 40.0 / 60.0
    ceiling_source = "fallback 23:40"
    if len(scored) >= 40 and "bed_h18" in scored.columns:
        fit = hinge_fit(scored["bed_h18"].to_numpy(dtype=float), scored["score"].to_numpy(dtype=float))
        if (
            fit is not None
            and fit["bic_gain"] > 2.0
            and fit["slope_above"] < fit["slope_below"]
            and 3.5 <= fit["break"] <= 7.5
        ):
            bed_ceiling_h18 = float(fit["break"])
            ceiling_source = (
                f"hinge bend, BIC +{fit['bic_gain']:.1f}, slope {fit['slope_below']:+.1f} to "
                f"{fit['slope_above']:+.1f} pts/h"
            )

    return {
        "bed_h18": bed_target_h18,
        "bed": _clock(bed_target_h18) or "22:30",
        "bed_ceiling_h18": bed_ceiling_h18,
        "bed_ceiling": _clock(bed_ceiling_h18) or "23:40",
        "ceiling_source": ceiling_source,
        "in_bed_h": round(in_bed_target, 2),
        "top_q_n": top_q_n,
        "top_q_thr": top_q_thr,
    }


def _build_ideal_week(
    dow_rows: list[dict[str, Any]],
    bad_next_night_dows: set[str],
    targets: dict[str, Any],
    cal_evening_by_dow: dict[str, tuple[float, int]] | None,
) -> list[dict[str, str]]:
    """Construct 7-row Mon..Sun ideal week plan where every note cites your data."""
    by_day = {r["dow"]: r for r in dow_rows}

    # Weakest night of the week: day D whose following night (D+1) has lowest mean score
    scored_days = [r for r in dow_rows if r["score"] is not None]
    weakest_day = min(scored_days, key=lambda r: r["score"])["dow"] if scored_days else "Fri"

    # Long run day: Sat or Sun morning, whichever has better following-night score, never day before weakest night
    weekend_opts = [d for d in ("Sat", "Sun") if d != weakest_day and by_day[d]["score"] is not None]
    if not weekend_opts:
        weekend_opts = ["Sun", "Sat"]
    long_run_day = max(weekend_opts, key=lambda d: (by_day[d]["score"] or 0.0, by_day[d]["long_run_share"] or 0.0))

    # Typical weekly run frequency from historical run_share (clamped 3..5)
    total_runs_wk = sum((r["run_share"] or 0.0) for r in dow_rows)
    n_run_days = max(3, min(5, int(round(total_runs_wk))))

    # Eligible non-long run days: prefer highest historical run_share AND no significant next-night cost
    other_days = [d for d in DOW_ORDER if d != long_run_day]
    safe_others = [d for d in other_days if d not in bad_next_night_dows]
    ranked_safe = sorted(
        safe_others,
        key=lambda d: (by_day[d]["run_share"] or 0.0, by_day[d]["score"] or 0.0),
        reverse=True,
    )
    ranked_fallback = sorted(
        [d for d in other_days if d in bad_next_night_dows],
        key=lambda d: (by_day[d]["run_share"] or 0.0),
        reverse=True,
    )
    chosen_other = (ranked_safe + ranked_fallback)[: n_run_days - 1]

    # Pick 1 quality day among chosen_other: never on weakest_day, never adjacent to long_run_day if avoidable,
    # best next-night score among weekday candidates
    lr_idx = DOW_ORDER.index(long_run_day)
    adj_lr = {DOW_ORDER[(lr_idx - 1) % 7], DOW_ORDER[(lr_idx + 1) % 7]}
    qual_cands = [d for d in chosen_other if d != weakest_day and d not in adj_lr and d not in bad_next_night_dows]
    if not qual_cands:
        qual_cands = [d for d in chosen_other if d != weakest_day and d not in bad_next_night_dows]
    if not qual_cands:
        qual_cands = [d for d in chosen_other if d != weakest_day] or chosen_other[:1]
    quality_day = max(qual_cands, key=lambda d: (by_day[d]["score"] or 0.0, by_day[d]["run_share"] or 0.0))

    # Typical easy / long mileage bands from your own data
    all_run_mi = [r["run_miles"] for r in dow_rows if r["run_miles"] is not None]
    med_mi = float(np.median(all_run_mi)) if all_run_mi else 4.5
    easy_lo = max(3, int(math.floor(med_mi - 0.5)))
    easy_hi = max(easy_lo + 1, int(math.ceil(med_mi + 0.5)))
    lr_mi = by_day[long_run_day]["run_miles"] or 8.0
    lr_lo = max(8, int(round(lr_mi)))
    lr_hi = lr_lo + 2

    # Calendar busiest evening weekday (if cal_days given)
    busiest_cal_day: str | None = None
    if cal_evening_by_dow:
        busiest_cal_day = max(cal_evening_by_dow.items(), key=lambda kv: kv[1][0])[0]
        if cal_evening_by_dow[busiest_cal_day][0] <= 0:
            busiest_cal_day = None

    ideal: list[dict[str, str]] = []
    for d in DOW_ORDER:
        r = by_day[d]
        rs_pct = 100.0 * (r["run_share"] or 0.0)
        sc = r["score"]
        sc_txt = f"{sc:.1f}" if sc is not None else "n/a"
        mi_txt = f"{r['run_miles']:.1f} mi" if r["run_miles"] is not None else "n/a"
        bed_hist = r["bed"] or targets["bed"]
        ds_txt = f"{r['day_stress']:.0f}" if r["day_stress"] is not None else "n/a"

        if d == long_run_day:
            run_str = f"long run {lr_lo}-{lr_hi} mi"
            note = (
                f"Best weekend recovery night follows (mean score {sc_txt}, hist. run share {rs_pct:.0f}%, "
                f"avg {mi_txt} on run days); go out in the morning."
            )
        elif d == quality_day:
            run_str = "quality"
            note = (
                f"Strong midweek recovery night follows (score {sc_txt}, hist. run share {rs_pct:.0f}%, avg {mi_txt}); "
                f"good slot for tempo/threshold work."
            )
        elif d in chosen_other:
            run_str = f"easy {easy_lo}-{easy_hi} mi"
            note = (
                f"Historically one of your top run days ({rs_pct:.0f}% run share, avg {mi_txt}, "
                f"next-night score {sc_txt})."
            )
        else:
            run_str = "rest"
            steps_part = f"avg {r['steps']:,.0f} steps, " if r["steps"] is not None else ""
            if d in bad_next_night_dows:
                note = (
                    f"Historically active ({rs_pct:.0f}% run share, {steps_part}day stress {ds_txt}), "
                    f"but the following night carries a significant sleep/recovery drop (mean score {sc_txt})—keep load light."
                )
            else:
                med_rs = float(np.median([(x["run_share"] or 0.0) for x in dow_rows]))
                rate_adj = "Lower" if (r["run_share"] or 0.0) <= med_rs else "Moderate"
                note = (
                    f"{rate_adj} historical run rate ({rs_pct:.0f}%, {steps_part}day stress {ds_txt}); "
                    f"keep as recovery/mobility day."
                )

        if d == weakest_day:
            note += (
                f" Protect this night: your weakest sleep night of the week (mean score {sc_txt}, "
                f"usual bedtime {bed_hist})—respect the {targets['bed_ceiling']} ceiling."
            )
        if busiest_cal_day == d and cal_evening_by_dow is not None:
            ev_rate, ev_n = cal_evening_by_dow[d]
            note += f" Keep this evening light: highest calendar evening load ({100 * ev_rate:.0f}% of {d} evenings, n={ev_n})."

        ideal.append(
            {
                "day": d,
                "run": run_str,
                "bed": targets["bed"],
                "note": note,
            }
        )
    return ideal


def run(df: pd.DataFrame, cal_days: pd.DataFrame | None = None) -> tuple[list[Finding], dict[str, Any]]:
    """Run weekly rhythm profile, weekday statistical tests, and ideal-week builder."""
    if df is None or df.empty:
        return [], {"error": "empty dataframe"}
    need = {"date", "clean_home", "score", "hrv_dev", "sleep_stress", "in_bed_h", "bed_h18"}
    missing = need - set(df.columns)
    if missing:
        return [], {"error": f"missing columns: {sorted(missing)}"}

    work = df.sort_values("date").reset_index(drop=True).copy()
    work["date"] = pd.to_datetime(work["date"])
    work["dow_d"] = _norm_dow(work["date"])
    clean = work["clean_home"].astype(bool)

    # Trailing 28-day median deviation for daytime stress (on clean_home rows, excluding day D)
    if "day_stress_avg" in work.columns:
        ds_base = work["day_stress_avg"].where(clean).rolling(28, min_periods=10).median().shift(1)
        work["day_stress_dev"] = work["day_stress_avg"] - ds_base
    else:
        work["day_stress_dev"] = np.nan

    # Align D -> D+1 (verify consecutive calendar days and both rows clean_home)
    next_is_consec = (work["date"].shift(-1) - work["date"]) == pd.Timedelta(days=1)
    both_clean = clean & clean.shift(-1, fill_value=False) & next_is_consec

    next_cols = ["score", "score_dev", "hrv_dev", "rhr_dev", "sleep_stress", "sleep_stress_dev", "in_bed_h", "in_bed_h_dev", "bed_h18"]
    for c in next_cols:
        if c in work.columns:
            work[f"next_{c}"] = work[c].shift(-1).where(both_clean)
        else:
            work[f"next_{c}"] = np.nan

    hrv_dates = work.loc[work["hrv"].notna(), "date"] if "hrv" in work.columns else pd.Series(dtype="datetime64[ns]")
    hrv_start = hrv_dates.min() if len(hrv_dates) else work["date"].min()
    act_mask = pd.Series(False, index=work.index)
    if "day_steps" in work.columns:
        act_mask |= work["day_steps"].notna()
    if "run_n" in work.columns:
        act_mask |= work["run_n"].fillna(0) > 0
    act_start = work.loc[act_mask, "date"].min() if act_mask.any() else work["date"].min()

    mask_act = clean & (work["date"] >= act_start)
    mask_hrv_pair = both_clean & (work["date"] >= hrv_start)
    mask_hrv_day = clean & (work["date"] >= hrv_start)
    hrv_since_lbl = hrv_start.strftime("%b %Y")

    # Per-weekday descriptive table (day D)
    dow_rows: list[dict[str, Any]] = []
    for d in DOW_ORDER:
        is_d = work["dow_d"] == d
        sub_act = work[mask_act & is_d]
        sub_hrv = work[mask_hrv_pair & is_d]
        sub_ds = work[mask_hrv_day & is_d]

        steps = float(sub_act["day_steps"].mean()) if ("day_steps" in work and sub_act["day_steps"].notna().any()) else None
        if "run_n" in work and len(sub_act):
            run_days = sub_act[sub_act["run_n"] > 0]
            run_share = float((sub_act["run_n"] > 0).mean())
            run_miles = float(run_days["run_miles"].mean()) if len(run_days) else None
            long_run_share = float((sub_act["run_miles"] >= 8.0).mean())
        else:
            run_share, run_miles, long_run_share = None, None, None

        day_stress = float(sub_ds["day_stress_avg"].mean()) if ("day_stress_avg" in work and sub_ds["day_stress_avg"].notna().any()) else None
        day_bb_low = float(sub_ds["day_bb_low"].mean()) if ("day_bb_low" in work and sub_ds["day_bb_low"].notna().any()) else None

        score = float(sub_hrv["next_score"].mean()) if sub_hrv["next_score"].notna().any() else None
        hrv_dev = float(sub_hrv["next_hrv_dev"].mean()) if sub_hrv["next_hrv_dev"].notna().any() else None
        slp_str = float(sub_hrv["next_sleep_stress"].mean()) if sub_hrv["next_sleep_stress"].notna().any() else None
        in_bed = float(sub_hrv["next_in_bed_h"].mean()) if sub_hrv["next_in_bed_h"].notna().any() else None
        bed_med = float(sub_hrv["next_bed_h18"].median()) if sub_hrv["next_bed_h18"].notna().any() else None

        dow_rows.append(
            {
                "dow": d,
                "n": int(sub_hrv["next_score"].notna().sum()),
                "n_act": int(len(sub_act)),
                "score": _clean_float(score, 1),
                "hrv_dev": _clean_float(hrv_dev, 2),
                "sleep_stress": _clean_float(slp_str, 1),
                "in_bed_h": _clean_float(in_bed, 2),
                "steps": _clean_float(steps, 0),
                "run_share": _clean_float(run_share, 3),
                "run_miles": _clean_float(run_miles, 2),
                "long_run_share": _clean_float(long_run_share, 3),
                "bed": _clock(bed_med),
                "day_stress": _clean_float(day_stress, 1),
                "day_bb_low": _clean_float(day_bb_low, 1),
            }
        )

    # Statistical tests: each weekday vs the other six on night-after dev outcomes + day_stress_dev
    tests: list[tuple[str, str, str, str, bool, int, Any]] = []
    for d in DOW_ORDER:
        is_d = (work["dow_d"] == d).astype(float)
        for col, src, label, unit, good_hi, nd in DOW_OUTCOMES:
            if src == "next":
                ycol = f"next_{col}"
                if ycol not in work.columns:
                    continue
                y = work[ycol].where(mask_hrv_pair)
                e = is_d.where(mask_hrv_pair)
            else:
                if col not in work.columns:
                    continue
                y = work[col].where(mask_hrv_day)
                e = is_d.where(mask_hrv_day)
            eff = compare(y.to_numpy(dtype=float), e.to_numpy(dtype=float))
            if eff is not None:
                tests.append((d, col, label, unit, good_hi, nd, eff))

    qs = bh_fdr([t[6].p for t in tests])
    for t, q in zip(tests, qs):
        t[6].q = q

    sig = [t for t in tests if t[6].q is not None and t[6].q < 0.10 and t[6].ci_excludes_zero()]

    # Identify days with a significant negative next-night recovery cost
    bad_next_night_dows: set[str] = set()
    for d, col, _, _, good_hi, _, eff in sig:
        if col != "day_stress_dev":
            is_good = (eff.diff > 0) == good_hi
            if not is_good:
                bad_next_night_dows.add(d)

    findings: list[Finding] = []

    # --- Finding 1: Weekday rhythm statistical tests
    if tests:
        det_lines = []
        for r in dow_rows:
            rs_p = f"{100 * r['run_share']:.0f}%" if r["run_share"] is not None else "n/a"
            mi_s = f"{r['run_miles']:.1f} mi" if r["run_miles"] is not None else "n/a"
            st_s = f"{r['steps']:,.0f}" if r["steps"] is not None else "n/a"
            sc_s = f"{r['score']:.1f}" if r["score"] is not None else "n/a"
            hd_s = f"{r['hrv_dev']:+.1f} ms" if r["hrv_dev"] is not None else "n/a"
            det_lines.append(
                f"{r['dow']} (n={r['n']}): next score {sc_s}, HRV dev {hd_s}, bed {r['bed'] or 'n/a'}, "
                f"steps {st_s}, runs {rs_p} (avg {mi_s}), day stress {r['day_stress'] if r['day_stress'] is not None else 'n/a'}"
            )
        for d, col, label, unit, good_hi, nd, eff in sorted(sig, key=lambda t: -abs(t[6].g or 0.0)):
            det_lines.append(
                f"* {d} {label}: {eff.diff:+.{nd}f}{unit} ({fmt_ci(eff.ci, nd, unit)}, n={eff.n_exp}/{eff.n_ctl}, {fmt_q(eff.q)})"
            )

        if sig:
            pick = max(sig, key=lambda t: abs(t[6].g or 0.0))
            pdow, pcol, plab, punit, pgood, pnd, peff = pick
            conf = confidence(peff)
            good = (peff.diff > 0) == pgood
            parts = []
            for d, col, label, unit, good_hi, nd, eff in sorted(sig, key=lambda t: -abs(t[6].g or 0.0))[:5]:
                parts.append(f"{d} {label} {eff.diff:+.{nd}f}{unit} ({fmt_ci(eff.ci, nd, unit)}, {fmt_q(eff.q)})")
            txt = (
                f"On clean home days since {hrv_since_lbl}, your weekly rhythm shows {len(sig)} weekday differences vs the other six "
                f"days that survive FDR: " + "; ".join(parts) + f". Strongest shift: {pdow} {plab} "
                f"({peff.diff:+.{pnd}f}{punit}, n={peff.n_exp} vs {peff.n_ctl} clean home days, {fmt_q(peff.q)}). "
                f"Caveat: day-of-week patterns bundle work schedule, social plans, and training timing."
            )
            title = f"Weekly rhythm: {pdow} stands out on {plab}"
            direction = "good" if good else "bad"
        else:
            pick = max(tests, key=lambda t: abs(t[6].g or 0.0))
            pdow, pcol, plab, punit, _, pnd, peff = pick
            conf = "null"
            txt = (
                f"Looked, found nothing: across clean home days since {hrv_since_lbl}, no weekday differs reliably from the other six "
                f"on next-night recovery deviations or daytime stress after FDR (largest: {pdow} {plab} "
                f"{peff.diff:+.{pnd}f}{punit}, {fmt_ci(peff.ci, pnd, punit)}, n={peff.n_exp} vs {peff.n_ctl}, {fmt_q(peff.q)})."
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

    # --- Optional calendar evening share by weekday
    cal_evening_by_dow: dict[str, tuple[float, int]] | None = None
    if cal_days is not None and not cal_days.empty and "date" in cal_days.columns and "cal_evening" in cal_days.columns:
        cal_c = cal_days[["date", "cal_evening"]].copy()
        cal_c["date"] = pd.to_datetime(cal_c["date"])
        merged = work.loc[mask_hrv_day, ["date", "dow_d"]].merge(cal_c, on="date", how="inner")
        if len(merged) >= 28:
            cal_evening_by_dow = {}
            for d in DOW_ORDER:
                vals = merged.loc[merged["dow_d"] == d, "cal_evening"].dropna()
                if len(vals):
                    cal_evening_by_dow[d] = (float(vals.mean()), int(len(vals)))

    # --- Targets and Ideal Week
    targets = _compute_targets(work[mask_hrv_day])
    ideal_week = _build_ideal_week(dow_rows, bad_next_night_dows, targets, cal_evening_by_dow)

    weakest = min((r for r in dow_rows if r["score"] is not None), key=lambda r: r["score"], default=None)
    best_r = max((r for r in dow_rows if r["score"] is not None), key=lambda r: r["score"], default=None)
    run_plan_summary = ", ".join(f"{r['day']}: {r['run']}" for r in ideal_week if r["run"] != "rest")
    ideal_txt = (
        f"Data-driven weekly template: lights out by {targets['bed']} (median of your top-quintile sleep-score nights, "
        f"score >= {targets['top_q_thr']:.0f}, n={targets['top_q_n']}), hard ceiling {targets['bed_ceiling']} "
        f"({targets['ceiling_source']}), and {targets['in_bed_h']:.1f} h in bed. "
        f"Planned running slots ({run_plan_summary}). "
        + (f"Weakest following night is after {weakest['dow']} (mean score {weakest['score']:.1f}) vs best after {best_r['dow']} ({best_r['score']:.1f})." if weakest and best_r else "")
    )
    findings.append(
        Finding(
            id="rhythm_ideal_week",
            module="rhythm",
            title="Your ideal week",
            text=ideal_txt,
            confidence="info",
            n_text=f"n={int(mask_hrv_pair.sum())} clean home nights (since {hrv_since_lbl})",
            direction="good",
            actionable=True,
            details=[f"{r['day']}: {r['run']} | lights out {r['bed']} — {r['note']}" for r in ideal_week],
            extra={"targets": {"bed": targets["bed"], "bed_ceiling": targets["bed_ceiling"], "in_bed_h": targets["in_bed_h"]}},
        )
    )

    # --- Finding 3: Last 12 weeks vs long-run profile (descriptive)
    last_date = work["date"].max()
    recent_cut = last_date - pd.Timedelta(days=84)
    rec_hrv = work[mask_hrv_pair & (work["date"] > recent_cut)]
    rec_act = work[mask_act & (work["date"] > recent_cut)]
    long_hrv = work[mask_hrv_pair]
    long_act = work[mask_act]

    if len(rec_act) >= 14 and len(rec_hrv) >= 14:
        r_steps = float(rec_act["day_steps"].mean()) if "day_steps" in work else float("nan")
        l_steps = float(long_act["day_steps"].mean()) if "day_steps" in work else float("nan")
        r_runs_wk = float((rec_act["run_n"] > 0).mean() * 7.0) if "run_n" in work else float("nan")
        l_runs_wk = float((long_act["run_n"] > 0).mean() * 7.0) if "run_n" in work else float("nan")
        r_mi_wk = float(rec_act["run_miles"].mean() * 7.0) if "run_miles" in work else float("nan")
        l_mi_wk = float(long_act["run_miles"].mean() * 7.0) if "run_miles" in work else float("nan")
        r_score = float(rec_hrv["next_score"].mean())
        l_score = float(long_hrv["next_score"].mean())
        r_bed = _clock(float(rec_hrv["next_bed_h18"].median()))
        l_bed = _clock(float(long_hrv["next_bed_h18"].median()))
        r_inbed = float(rec_hrv["next_in_bed_h"].mean())
        l_inbed = float(long_hrv["next_in_bed_h"].mean())

        txt12 = (
            f"Over the last 12 weeks on clean home days (n={len(rec_act)} days, {len(rec_hrv)} sleep nights), you averaged "
            f"{r_runs_wk:.1f} runs/wk and {r_mi_wk:.1f} mi/wk (long-run {act_start.year}+ average: {l_runs_wk:.1f} runs/wk, {l_mi_wk:.1f} mi/wk), "
            f"{r_steps:,.0f} steps/day (vs {l_steps:,.0f}), median bedtime {r_bed} (vs {l_bed}), "
            f"{r_inbed:.2f} h in bed (vs {l_inbed:.2f} h), and mean sleep score {r_score:.1f} (vs {l_score:.1f})."
        )
        findings.append(
            Finding(
                id="rhythm_last_12w",
                module="rhythm",
                title="Last 12 weeks vs your usual week",
                text=txt12,
                confidence="info",
                n_text=f"n={len(rec_hrv)} recent clean nights vs {len(long_hrv)} overall",
                direction="neutral",
                actionable=False,
                details=[
                    f"Steps/day: {r_steps:,.0f} vs {l_steps:,.0f} long-run",
                    f"Runs/week: {r_runs_wk:.1f} ({r_mi_wk:.1f} mi/wk) vs {l_runs_wk:.1f} ({l_mi_wk:.1f} mi/wk)",
                    f"Sleep score: {r_score:.1f} vs {l_score:.1f}; time in bed {r_inbed:.2f}h vs {l_inbed:.2f}h; bedtime {r_bed} vs {l_bed}",
                ],
            )
        )

    # Shape ctx strictly to contract
    dow_ctx = [
        {
            "dow": r["dow"],
            "n": r["n"],
            "score": r["score"],
            "hrv_dev": r["hrv_dev"],
            "sleep_stress": r["sleep_stress"],
            "steps": r["steps"],
            "run_share": r["run_share"],
            "run_miles": r["run_miles"],
            "bed": r["bed"],
            "day_stress": r["day_stress"],
        }
        for r in dow_rows
    ]
    targets_ctx = {
        "bed": targets["bed"],
        "bed_ceiling": targets["bed_ceiling"],
        "in_bed_h": targets["in_bed_h"],
    }
    return findings, {"dow": dow_ctx, "ideal_week": ideal_week, "targets": targets_ctx, "charts": {}}

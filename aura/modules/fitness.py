"""Module: aerobic fitness and running economy trends ("Am I getting fitter?").

Computes running economy (median pace min/mi in HR bands 135-145, 145-155, 155-165 bpm)
from 1 Hz activity details on reliable-HR outdoor runs (>= 2 mi, steady portion t >= 300 s,
speed >= 1.5 m/s, >= 180 samples in band), aggregates by half-year with run-level bootstrap
CIs, tests multi-year trends (plus heat-adjusted 40-70 °F variant when wx_daily is supplied),
tracks monthly Garmin VO2max, 52-week mileage/load, and evaluates the current training block.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .. import config
from ..findings import Finding, fmt_ci, fmt_q
from ..stats import bh_fdr, compare, confidence, spearman_block
from .runfit import MI, _load_detail, _series

HR_BANDS: list[tuple[str, int, int]] = [
    ("pace_135_145", 135, 145),
    ("pace_145_155", 145, 155),
    ("pace_155_165", 155, 165),
]
MIN_BAND_SAMPLES = 180
OPTICAL_CAVEAT = (
    "Caveat: wrist optical HR is sensitive to watch fit, cold weather, and cadence lock; "
    "runs failing automated HR reliability checks are excluded."
)


def _derive_block_start(work: pd.DataFrame, runs_df: pd.DataFrame) -> pd.Timestamp:
    """Derive current training block start: AURA_BLOCK_START if set, else start of last continuous >=1 run/wk streak (or last 12 weeks)."""
    if config.BLOCK_START is not None:
        return pd.Timestamp(config.BLOCK_START)
    max_date = pd.Timestamp(work["date"].max())
    default_start = max_date - pd.Timedelta(weeks=12)
    if runs_df.empty:
        return default_start
    run_dates = pd.to_datetime(runs_df["date"]).dropna()
    if run_dates.empty:
        return default_start
    # Weekly Monday buckets with >=1 run
    mondays = (run_dates - pd.to_timedelta(run_dates.dt.day_of_week, unit="D")).dt.normalize()
    active_weeks = set(mondays.unique())
    last_mon = (max_date - pd.Timedelta(days=int(max_date.day_of_week))).normalize()
    # Allow current partial week to be empty if prior week had a run
    cur = last_mon if last_mon in active_weeks else (last_mon - pd.Timedelta(weeks=1))
    if cur not in active_weeks:
        return default_start
    streak_start = cur
    while (streak_start - pd.Timedelta(weeks=1)) in active_weeks:
        streak_start -= pd.Timedelta(weeks=1)
    # Require at least 2 weeks in streak, else default to last 12 weeks
    if (cur - streak_start).days < 7:
        return default_start
    return streak_start


def _clean_float(val: Any, nd: int = 3) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, nd)


def _pace_str(p: float | None) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n/a"
    total_sec = int(round(float(p) * 60.0))
    return f"{total_sec // 60}:{total_sec % 60:02d}/mi"


def _sec_diff_str(diff_min: float) -> str:
    sec = diff_min * 60.0
    direction = "faster" if sec < 0 else "slower"
    return f"{abs(sec):.0f} sec/mi {direction}"


def _median_boot_ci(
    vals: np.ndarray,
    rng: np.random.Generator,
    n_boot: int | None = None,
) -> tuple[float | None, float | None]:
    if n_boot is None:
        n_boot = config.BOOT_N
    vals = vals[~np.isnan(vals)]
    n = len(vals)
    if n < 3:
        return None, None
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.median(vals[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3)


def _extract_run_band_paces(runs_rel: pd.DataFrame) -> pd.DataFrame:
    """Reload 1 Hz detail for each reliable outdoor run and compute median pace per HR band."""
    records: list[dict[str, Any]] = []
    for row in runs_rel.itertuples(index=False):
        rec: dict[str, Any] = {
            "id": row.id,
            "date": row.date,
            "miles": float(row.miles),
            "pace_135_145": np.nan,
            "pace_145_155": np.nan,
            "pace_155_165": np.nan,
        }
        det, _ = _load_detail(row.id)
        if det is not None:
            s = _series(det)
            if s is not None and len(s) >= MIN_BAND_SAMPLES:
                st = s[(s["t"] >= 300) & (s["speed"] >= 1.5) & (s["hr"] >= 95) & (s["hr"] <= 200)]
                if len(st) >= MIN_BAND_SAMPLES:
                    hr = st["hr"].to_numpy(dtype=float)
                    spd = st["speed"].to_numpy(dtype=float)
                    for col, lo, hi in HR_BANDS:
                        m = (hr >= lo) & (hr <= hi)
                        if int(m.sum()) >= MIN_BAND_SAMPLES:
                            sp = float(np.median(spd[m]))
                            if sp > 0:
                                rec[col] = (MI / sp) / 60.0
        records.append(rec)
    return pd.DataFrame(records)


def run(
    df: pd.DataFrame,
    runs_analysed: pd.DataFrame | None = None,
    wx_daily: pd.DataFrame | None = None,
) -> tuple[list[Finding], dict[str, Any]]:
    """Run fitness trend analysis: HR-band running economy, VO2max, load, current block."""
    if df is None or df.empty:
        return [], {"error": "empty dataframe"}
    if runs_analysed is None or runs_analysed.empty:
        return [], {"error": "runs_analysed is missing or empty"}

    work = df.sort_values("date").reset_index(drop=True).copy()
    work["date"] = pd.to_datetime(work["date"])

    R = runs_analysed.copy()
    R["date"] = pd.to_datetime(R["date"])
    R = R.sort_values("date").reset_index(drop=True)

    # Reliable-HR outdoor runs (>= 2 mi), matching runfit outdoor filter
    type_s = R["type"].fillna("").astype(str)
    outdoor_rel = R[
        (~type_s.str.contains("treadmill|indoor|trail|track", regex=True))
        & (R["miles"] >= 2.0)
        & (R["hr_ok"] == True)  # noqa: E712
    ].copy()

    band_df = _extract_run_band_paces(outdoor_rel)
    if not band_df.empty:
        band_df = band_df.sort_values("date").reset_index(drop=True)
        band_df["year"] = band_df["date"].dt.year
        band_df["month"] = band_df["date"].dt.month
        band_df["period"] = band_df["year"].astype(str) + "-H" + ((band_df["month"] > 6).astype(int) + 1).astype(str)

    # Optional weather merge for heat-adjusted 40-70 °F variant
    has_wx = (
        wx_daily is not None
        and not wx_daily.empty
        and "date" in wx_daily.columns
        and "wx_tmean_f" in wx_daily.columns
        and not band_df.empty
    )
    if has_wx:
        wx_c = wx_daily[["date", "wx_tmean_f"]].copy()
        wx_c["date"] = pd.to_datetime(wx_c["date"]).dt.normalize()
        band_df["date_norm"] = band_df["date"].dt.normalize()
        band_df = band_df.merge(wx_c, left_on="date_norm", right_on="date", how="left", suffixes=("", "_wx"))
        band_df = band_df.drop(columns=[c for c in ("date_norm", "date_wx") if c in band_df.columns])

    rng = np.random.default_rng(20261209)

    # --- 1. Half-year running economy table
    economy_ctx: list[dict[str, Any]] = []
    if not band_df.empty:
        for period, grp in band_df.groupby("period", sort=True):
            p135 = grp["pace_135_145"].dropna().to_numpy(dtype=float)
            p145 = grp["pace_145_155"].dropna().to_numpy(dtype=float)
            p155 = grp["pace_155_165"].dropna().to_numpy(dtype=float)
            if len(p135) == 0 and len(p145) == 0 and len(p155) == 0:
                continue
            ci_lo, ci_hi = _median_boot_ci(p145, rng)
            economy_ctx.append(
                {
                    "period": str(period),
                    "pace_135_145": _clean_float(float(np.median(p135)), 3) if len(p135) >= 3 else None,
                    "pace_145_155": _clean_float(float(np.median(p145)), 3) if len(p145) >= 3 else None,
                    "pace_155_165": _clean_float(float(np.median(p155)), 3) if len(p155) >= 3 else None,
                    "ci": [ci_lo, ci_hi],
                    "n": int(len(p145)),
                }
            )

    # --- Statistical tests (collect all p-values for BH FDR across module)
    pvals: list[float | None] = []
    test_names: list[str] = []

    p145_all = band_df.dropna(subset=["pace_145_155"]).copy() if not band_df.empty else pd.DataFrame()
    max_run_date = p145_all["date"].max() if not p145_all.empty else work["date"].max()

    # Test A: 3-year Spearman trend on pace_145_155
    trend_3y: dict[str, Any] | None = None
    if not p145_all.empty:
        sub3y = p145_all[p145_all["date"] >= max_run_date - pd.Timedelta(days=3 * 365)].sort_values("date")
        if len(sub3y) >= 8:
            ord_x = sub3y["date"].map(lambda d: d.toordinal()).to_numpy(dtype=float)
            trend_3y = spearman_block(ord_x, sub3y["pace_145_155"].to_numpy(dtype=float))
            if trend_3y is not None:
                test_names.append("trend_3y")
                pvals.append(trend_3y["p"])

    # Test B: Latest year vs 2 years prior (or earliest year if span < 2 years)
    eff_yr_cmp = None
    cmp_yr_new: int | None = None
    cmp_yr_old: int | None = None
    if not p145_all.empty:
        yrs_avail = sorted(int(y) for y in p145_all["year"].unique())
        if len(yrs_avail) >= 2:
            cmp_yr_new = yrs_avail[-1]
            cmp_yr_old = (cmp_yr_new - 2) if (cmp_yr_new - 2) in yrs_avail else yrs_avail[0]
            sub_yc = p145_all[p145_all["year"].isin([cmp_yr_old, cmp_yr_new])].sort_values("date")
            if len(sub_yc) >= 6:
                eff_yr_cmp = compare(
                    sub_yc["pace_145_155"].to_numpy(dtype=float),
                    (sub_yc["year"] == cmp_yr_new).astype(float).to_numpy(),
                )
                if eff_yr_cmp is not None:
                    test_names.append("eff_yr_cmp")
                    pvals.append(eff_yr_cmp.p)

    # Test C: Heat-adjusted 3-year trend (40-70 °F) if wx_daily provided
    trend_3y_wx: dict[str, Any] | None = None
    if has_wx and not p145_all.empty and "wx_tmean_f" in p145_all.columns:
        sub_wx = p145_all[
            (p145_all["date"] >= max_run_date - pd.Timedelta(days=3 * 365))
            & (p145_all["wx_tmean_f"] >= 40.0)
            & (p145_all["wx_tmean_f"] <= 70.0)
        ].sort_values("date")
        if len(sub_wx) >= 8:
            ord_wx = sub_wx["date"].map(lambda d: d.toordinal()).to_numpy(dtype=float)
            trend_3y_wx = spearman_block(ord_wx, sub_wx["pace_145_155"].to_numpy(dtype=float))
            if trend_3y_wx is not None:
                test_names.append("trend_3y_wx")
                pvals.append(trend_3y_wx["p"])

    # Test D: Current block first half vs second half
    block_start = _derive_block_start(work, R)
    block_runs = p145_all[p145_all["date"] >= block_start].sort_values("date") if not p145_all.empty else pd.DataFrame()
    eff_block = None
    block_h1 = pd.DataFrame()
    block_h2 = pd.DataFrame()
    if len(block_runs) >= 6:
        mid_i = len(block_runs) // 2
        block_h1 = block_runs.iloc[:mid_i]
        block_h2 = block_runs.iloc[mid_i:]
        is_second = np.zeros(len(block_runs), dtype=float)
        is_second[mid_i:] = 1.0
        eff_block = compare(block_runs["pace_145_155"].to_numpy(dtype=float), is_second)
        if eff_block is not None:
            test_names.append("eff_block")
            pvals.append(eff_block.p)

    # Apply BH FDR across all hypothesis tests in the module
    qs = bh_fdr(pvals)
    q_map = dict(zip(test_names, qs))
    if trend_3y is not None:
        trend_3y["q"] = q_map.get("trend_3y")
    if eff_yr_cmp is not None:
        eff_yr_cmp.q = q_map.get("eff_yr_cmp")
    if trend_3y_wx is not None:
        trend_3y_wx["q"] = q_map.get("trend_3y_wx")
    if eff_block is not None:
        eff_block.q = q_map.get("eff_block")

    findings: list[Finding] = []

    # --- Season-matched comparison: last 90 days vs same calendar months in each prior year
    season_rows: list[str] = []
    season_summary = ""
    if not p145_all.empty:
        last_d = work["date"].max()
        rec90 = p145_all[p145_all["date"] > last_d - pd.Timedelta(days=90)]
        if len(rec90):
            rec_months = sorted(rec90["month"].unique().tolist())
            month_names = ", ".join(pd.Timestamp(2024, m, 1).strftime("%b") for m in rec_months)
            rec_med = float(rec90["pace_145_155"].median())
            season_rows.append(f"Last 90d ({month_names} {last_d.year}): {_pace_str(rec_med)} (n={len(rec90)})")
            prior_bits = []
            for yr in sorted(p145_all["year"].unique()):
                if yr >= last_d.year:
                    continue
                sub_m = p145_all[(p145_all["year"] == yr) & (p145_all["month"].isin(rec_months))]
                if len(sub_m) >= 3:
                    ymed = float(sub_m["pace_145_155"].median())
                    season_rows.append(f"{yr} ({month_names}): {_pace_str(ymed)} (n={len(sub_m)})")
                    prior_bits.append(f"{yr}: {_pace_str(ymed)} (n={len(sub_m)})")
            if prior_bits:
                season_summary = (
                    f" Season-matched ({month_names}): last 90 days {_pace_str(rec_med)} (n={len(rec90)}) vs "
                    + "; ".join(prior_bits[-3:])
                    + "."
                )

    # --- Finding 1: Economy trend
    if trend_3y is not None or eff_yr_cmp is not None:
        t3_sig = (
            trend_3y is not None
            and trend_3y.get("q") is not None
            and trend_3y["q"] < 0.10
            and trend_3y["ci"][0] is not None
            and (trend_3y["ci"][0] > 0 or trend_3y["ci"][1] < 0)
        )
        yc_conf = confidence(eff_yr_cmp) if eff_yr_cmp is not None else "null"

        t3_txt = ""
        if trend_3y is not None:
            ci_t = (
                f"95% CI {trend_3y['ci'][0]:+.2f} to {trend_3y['ci'][1]:+.2f}"
                if trend_3y["ci"][0] is not None
                else "CI n/a"
            )
            t3_txt = f"3-year trend in pace at HR 145–155 bpm: Spearman rho {trend_3y['rho']:+.2f} ({ci_t}, n={trend_3y['n']} runs, {fmt_q(trend_3y.get('q'))})"

        yc_txt = ""
        if eff_yr_cmp is not None and cmp_yr_new is not None and cmp_yr_old is not None:
            yc_txt = (
                f"{cmp_yr_new} vs {cmp_yr_old}: {_pace_str(eff_yr_cmp.mean_exp)} vs {_pace_str(eff_yr_cmp.mean_ctl)} "
                f"({_sec_diff_str(eff_yr_cmp.diff)}, {fmt_ci(eff_yr_cmp.ci, 2, ' min/mi')}, "
                f"n={eff_yr_cmp.n_exp} vs {eff_yr_cmp.n_ctl}, {fmt_q(eff_yr_cmp.q)})"
            )

        wx_txt = ""
        if trend_3y_wx is not None and trend_3y_wx["ci"][0] is not None:
            wx_txt = (
                f" Heat-adjusted (40–70 °F days only, n={trend_3y_wx['n']}): "
                f"rho {trend_3y_wx['rho']:+.2f} (95% CI {trend_3y_wx['ci'][0]:+.2f} to {trend_3y_wx['ci'][1]:+.2f}, "
                f"{fmt_q(trend_3y_wx.get('q'))})."
            )

        if yc_conf != "null" and eff_yr_cmp is not None:
            conf = yc_conf
            direction = "good" if eff_yr_cmp.diff < 0 else "bad"
            q_val = eff_yr_cmp.q
            txt = (
                f"At a steady HR of 145–155 bpm, your running economy in {cmp_yr_new} is {_sec_diff_str(eff_yr_cmp.diff)} than in {cmp_yr_old} "
                f"({yc_txt}). {t3_txt}.{season_summary}{wx_txt} {OPTICAL_CAVEAT}"
            )
            title = (
                "Running economy: faster at the same heart rate"
                if eff_yr_cmp.diff < 0
                else "Running economy: slower at the same heart rate"
            )
        elif t3_sig and trend_3y is not None:
            conf = "high" if (trend_3y["n"] >= 60 and (trend_3y["q"] or 1.0) < 0.05) else "medium"
            direction = "good" if trend_3y["rho"] < 0 else "bad"
            q_val = trend_3y["q"]
            txt = (
                f"Over the last 3 years, your pace at HR 145–155 bpm has trended "
                f"{'faster' if trend_3y['rho'] < 0 else 'slower'} ({t3_txt}). "
                + (f"{yc_txt}. " if yc_txt else "")
                + f"{season_summary}{wx_txt} {OPTICAL_CAVEAT}"
            )
            title = "Running economy trend (3-year HR 145–155)"
        else:
            conf = "null"
            direction = "neutral"
            q_val = eff_yr_cmp.q if eff_yr_cmp is not None else (trend_3y.get("q") if trend_3y else None)
            txt = (
                f"Looked, found nothing: no reliable multi-year shift in running economy at HR 145–155 bpm survives FDR "
                f"({t3_txt}" + (f"; {yc_txt}" if yc_txt else "") + f").{season_summary}{wx_txt} {OPTICAL_CAVEAT}"
            )
            title = "Running economy: no reliable 3-year shift"

        econ_details = [
            f"{row['period']} (n={row['n']}): HR 135-145 {_pace_str(row['pace_135_145'])}, "
            f"145-155 {_pace_str(row['pace_145_155'])} "
            + (f"[{_pace_str(row['ci'][0])}–{_pace_str(row['ci'][1])}]" if row["ci"][0] is not None else "")
            + f", 155-165 {_pace_str(row['pace_155_165'])}"
            for row in economy_ctx
        ]
        econ_details.extend([f"Season-matched: {s}" for s in season_rows])

        findings.append(
            Finding(
                id="fit_economy",
                module="fitness",
                title=title,
                text=txt,
                confidence=conf,
                effect=eff_yr_cmp,
                n_text=f"n={len(p145_all)} reliable outdoor runs",
                q=q_val,
                direction=direction,
                actionable=False,
                details=econ_details,
            )
        )

    # --- Finding 2: VO2max monthly median
    vo2_df = R.dropna(subset=["vo2max"]).copy()
    vo2_ctx: list[dict[str, Any]] = []
    if not vo2_df.empty:
        vo2_df["month_str"] = vo2_df["date"].dt.strftime("%Y-%m")
        by_m = vo2_df.groupby("month_str", sort=True)["vo2max"].median()
        vo2_ctx = [{"month": str(m), "vo2": round(float(v), 1)} for m, v in by_m.items()]
        peak_m = str(by_m.idxmax())
        peak_v = float(by_m.max())
        curr_m = str(by_m.index[-1])
        curr_v = float(by_m.iloc[-1])

        cut_12m = vo2_df["date"].max() - pd.Timedelta(days=365)
        prior_12m = vo2_df[vo2_df["date"] <= cut_12m]
        yr_ago_txt = ""
        vo2_dir = "neutral"
        if len(prior_12m) >= 3:
            # Nearest month ~12 months ago
            prev_win = vo2_df[(vo2_df["date"] >= cut_12m - pd.Timedelta(days=45)) & (vo2_df["date"] <= cut_12m + pd.Timedelta(days=45))]
            if len(prev_win):
                v12 = float(prev_win["vo2max"].median())
                dv = curr_v - v12
                yr_ago_txt = f" Over the last 12 months it moved {dv:+.1f} (from {v12:.1f} to {curr_v:.1f})."
                vo2_dir = "good" if dv >= 1.0 else "bad" if dv <= -1.0 else "neutral"

        vo2_txt = (
            f"Garmin estimated VO2max sits at {curr_v:.1f} ({curr_m}), compared to an all-time monthly peak of "
            f"{peak_v:.1f} in {peak_m} (n={len(vo2_df)} runs across {len(vo2_ctx)} months).{yr_ago_txt} "
            f"Caveat: Garmin VO2max is a wrist-HR model estimate rather than a lab test."
        )
        findings.append(
            Finding(
                id="fit_vo2",
                module="fitness",
                title="Estimated VO2max trend",
                text=vo2_txt,
                confidence="info",
                n_text=f"n={len(vo2_df)} runs ({len(vo2_ctx)} months)",
                direction=vo2_dir,
                actionable=False,
                details=[f"{r['month']}: {r['vo2']:.1f}" for r in vo2_ctx[-12:]],
            )
        )

    # --- Finding 3: Weekly load & chronic mileage (last 52 weeks)
    weekly_ctx: list[dict[str, Any]] = []
    if "run_miles" in work.columns:
        idx_df = work.set_index("date")
        wk_mi = idx_df["run_miles"].fillna(0.0).resample("W-SUN").sum()
        wk_ld = idx_df["run_load"].fillna(0.0).resample("W-SUN").sum() if "run_load" in idx_df.columns else pd.Series(0.0, index=wk_mi.index)
        wk_df = pd.DataFrame({"miles": wk_mi, "load": wk_ld}).tail(52)
        weekly_ctx = [
            {
                "week": d.strftime("%Y-%m-%d"),
                "miles": round(float(r.miles), 2),
                "load": round(float(r.load), 1),
            }
            for d, r in wk_df.iterrows()
        ]
        now_28d = float(work["run_miles_28d"].dropna().iloc[-1]) if "run_miles_28d" in work.columns and work["run_miles_28d"].notna().any() else float(work["run_miles"].tail(28).sum())
        prior_yr = int(work["date"].dt.year.max()) - 1
        med_prior_28d = (
            float(work.loc[work["date"].dt.year == prior_yr, "run_miles_28d"].median())
            if "run_miles_28d" in work.columns and (work["date"].dt.year == prior_yr).any()
            else float("nan")
        )
        last4_avg = now_28d / 4.0
        last52_avg = float(wk_df["miles"].mean())
        cmp_prior = (
            f" vs your {prior_yr} median of {med_prior_28d:.1f} mi/28d ({now_28d - med_prior_28d:+.1f} mi)"
            if not math.isnan(med_prior_28d)
            else ""
        )
        load_txt = (
            f"Chronic running volume is {now_28d:.1f} miles over the last 28 days{cmp_prior}. "
            f"Over the last 4 weeks you averaged {last4_avg:.1f} mi/wk (52-week average {last52_avg:.1f} mi/wk, "
            f"peak week {wk_df['miles'].max():.1f} mi)."
        )
        findings.append(
            Finding(
                id="fit_load",
                module="fitness",
                title="Running volume and chronic load",
                text=load_txt,
                confidence="info",
                n_text="last 52 weeks",
                direction="good" if (not math.isnan(med_prior_28d) and now_28d >= med_prior_28d) else "neutral",
                actionable=False,
                details=[f"Week ending {r['week']}: {r['miles']:.1f} mi, load {r['load']:.0f}" for r in weekly_ctx[-8:]],
            )
        )

    # --- Finding 4: Current training block (lead at best)
    blk_label = block_start.strftime("%Y-%m-%d")
    blk_short = block_start.strftime("%b %Y")
    if len(block_runs) >= 6 and eff_block is not None:
        raw_conf = confidence(eff_block)
        # Spec: lead at best
        if raw_conf in ("high", "medium", "lead"):
            b_conf = "lead"
            b_dir = "good" if eff_block.diff < 0 else "bad"
            b_txt = (
                f"In the current training block since {blk_label} (reliable-HR runs only, n={len(block_runs)}), "
                f"pace at HR 145–155 bpm is {_sec_diff_str(eff_block.diff)} in the second half vs the first half "
                f"({_pace_str(eff_block.mean_exp)} vs {_pace_str(eff_block.mean_ctl)}, "
                f"{fmt_ci(eff_block.ci, 2, ' min/mi')}, n={eff_block.n_exp} vs {eff_block.n_ctl}, {fmt_q(eff_block.q)}). "
                f"Early lead only—short sample within the current block. {OPTICAL_CAVEAT}"
            )
            b_title = f"Current block (since {blk_short}): early economy signal"
        else:
            b_conf = "null"
            b_dir = "neutral"
            b_txt = (
                f"Looked, found nothing: in the current training block since {blk_label} (reliable-HR runs only, n={len(block_runs)}), "
                f"pace at HR 145–155 bpm does not yet separate second half from first half "
                f"({_pace_str(eff_block.mean_exp)} vs {_pace_str(eff_block.mean_ctl)}, diff {eff_block.diff:+.2f} min/mi, "
                f"{fmt_ci(eff_block.ci, 2, ' min/mi')}, n={eff_block.n_exp} vs {eff_block.n_ctl}, {fmt_q(eff_block.q)}). "
                f"{OPTICAL_CAVEAT}"
            )
            b_title = f"Current block (since {blk_short}): too early to separate"

        b_details = [
            f"{r.date.strftime('%Y-%m-%d')}: {r.miles:.1f} mi, pace@145-155 {_pace_str(r.pace_145_155)}"
            for r in block_runs.itertuples(index=False)
        ]
        findings.append(
            Finding(
                id="fit_current_block",
                module="fitness",
                title=b_title,
                text=b_txt,
                confidence=b_conf,
                effect=eff_block,
                n_text=f"n={eff_block.n_exp} vs {eff_block.n_ctl} reliable runs",
                q=eff_block.q,
                direction=b_dir,
                actionable=False,
                details=b_details,
            )
        )
    else:
        n_blk = len(block_runs)
        med_blk = float(block_runs["pace_145_155"].median()) if n_blk else None
        findings.append(
            Finding(
                id="fit_current_block",
                module="fitness",
                title=f"Current block (since {blk_short}): building reliable baseline",
                text=(
                    f"Since {blk_label}, only {n_blk} reliable-HR runs have >= 180 samples in the 145–155 bpm band "
                    + (f"(median pace {_pace_str(med_blk)}) " if med_blk is not None else "")
                    + f"— too few for a first-half vs second-half test yet. "
                    f"{OPTICAL_CAVEAT}"
                ),
                confidence="info",
                n_text=f"n={n_blk} reliable runs",
                direction="neutral",
                actionable=False,
                details=[
                    f"{r.date.strftime('%Y-%m-%d')}: {r.miles:.1f} mi, pace@145-155 {_pace_str(r.pace_145_155)}"
                    for r in block_runs.itertuples(index=False)
                ],
            )
        )

    return findings, {"economy": economy_ctx, "vo2": vo2_ctx, "weekly": weekly_ctx, "charts": {}}

"""Module: multi-source aerobic fitness and running economy trends."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ..findings import Finding, SkippedModule, fmt_ci, fmt_q
from ..stats import bh_fdr, compare, confidence, spearman_block

OPTICAL_CAVEAT = (
    "Wrist optical HR is sensitive to watch fit and cold air; runs failing automated HR reliability checks are excluded."
)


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


def _median_boot_ci(vals: np.ndarray, rng: np.random.Generator, n_boot: int = 400) -> tuple[float | None, float | None]:
    vals = vals[~np.isnan(vals)]
    n = len(vals)
    if n < 3:
        return None, None
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.median(vals[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3)


def _derive_block_start(work: pd.DataFrame, runs_df: pd.DataFrame) -> pd.Timestamp:
    max_date = pd.Timestamp(work["date"].max())
    default_start = max_date - pd.Timedelta(weeks=12)
    if runs_df.empty:
        return default_start
    run_dates = pd.to_datetime(runs_df["date"]).dropna()
    if run_dates.empty:
        return default_start
    mondays = (run_dates - pd.to_timedelta(run_dates.dt.day_of_week, unit="D")).dt.normalize()
    active_weeks = set(mondays.unique())
    last_mon = (max_date - pd.Timedelta(days=int(max_date.day_of_week))).normalize()
    cur = last_mon if last_mon in active_weeks else (last_mon - pd.Timedelta(weeks=1))
    if cur not in active_weeks:
        return default_start
    streak_start = cur
    while (streak_start - pd.Timedelta(weeks=1)) in active_weeks:
        streak_start -= pd.Timedelta(weeks=1)
    return default_start if (cur - streak_start).days < 7 else streak_start


def run(
    df: pd.DataFrame,
    runs_analysed: pd.DataFrame | None = None,
    wx_daily: pd.DataFrame | None = None,
) -> tuple[list[Finding], dict[str, Any]]:
    """Compute running economy trends (pace@150), heat-adjusted check, chronic volume, and current block."""
    if df is None or df.empty or runs_analysed is None or runs_analysed.empty:
        return [], {
            "skipped": SkippedModule(
                "fitness",
                "Aerobic fitness & economy",
                "Needs running activities with heart rate data.",
                ["activities", "heart_rate"],
            )
        }

    work = df.sort_values("date").reset_index(drop=True).copy()
    work["date"] = pd.to_datetime(work["date"])

    R = runs_analysed.copy()
    R["date"] = pd.to_datetime(R["date"], errors="coerce")
    R = R.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    type_s = R.get("type", pd.Series("", index=R.index)).fillna("").astype(str).str.lower()
    outdoor_rel = R[
        (~type_s.str.contains("treadmill|indoor|trail|track", regex=True))
        & (pd.to_numeric(R["miles"], errors="coerce") >= 2.0)
        & (R["hr_ok"] == True)  # noqa: E712
    ].copy()

    p150_all = outdoor_rel.dropna(subset=["pace150"]).copy()
    if len(p150_all) < 8:
        return [], {
            "skipped": SkippedModule(
                "fitness",
                "Aerobic fitness & economy",
                "Needs at least 8 reliable-HR outdoor runs (2+ mi) to estimate running economy trends.",
                ["activities", "heart_rate"],
            )
        }

    p150_all["year"] = p150_all["date"].dt.year
    p150_all["month"] = p150_all["date"].dt.month
    p150_all["period"] = p150_all["year"].astype(str) + "-H" + ((p150_all["month"] > 6).astype(int) + 1).astype(str)

    # Optional weather merge (from wx_daily or df["wx_tmean_f"])
    wx_src = wx_daily
    if (wx_src is None or wx_src.empty) and "wx_tmean_f" in work.columns and work["wx_tmean_f"].notna().any():
        wx_src = work[["date", "wx_tmean_f"]].dropna(subset=["wx_tmean_f"]).copy()

    has_wx = wx_src is not None and not wx_src.empty and "date" in wx_src.columns and "wx_tmean_f" in wx_src.columns
    if has_wx:
        wx_c = wx_src[["date", "wx_tmean_f"]].copy()
        wx_c["date"] = pd.to_datetime(wx_c["date"]).dt.normalize()
        p150_all["date_norm"] = p150_all["date"].dt.normalize()
        p150_all = p150_all.merge(wx_c, left_on="date_norm", right_on="date", how="left", suffixes=("", "_wx"))
        p150_all = p150_all.drop(columns=[c for c in ("date_norm", "date_wx") if c in p150_all.columns])

    rng = np.random.default_rng(20261209)
    economy_ctx: list[dict[str, Any]] = []
    for period, grp in p150_all.groupby("period", sort=True):
        vals = pd.to_numeric(grp["pace150"], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) < 3:
            continue
        ci_lo, ci_hi = _median_boot_ci(vals, rng)
        economy_ctx.append({
            "period": str(period),
            "pace_150": _clean_float(float(np.median(vals)), 3),
            "ci": [ci_lo, ci_hi],
            "n": int(len(vals)),
        })

    pvals: list[float | None] = []
    test_names: list[str] = []
    max_run_date = p150_all["date"].max()

    trend_3y = None
    sub3y = p150_all[p150_all["date"] >= max_run_date - pd.Timedelta(days=3 * 365)].sort_values("date")
    if len(sub3y) >= 8:
        ord_x = sub3y["date"].map(lambda d: d.toordinal()).to_numpy(dtype=float)
        trend_3y = spearman_block(ord_x, sub3y["pace150"].to_numpy(dtype=float))
        if trend_3y is not None:
            test_names.append("trend_3y")
            pvals.append(trend_3y["p"])

    eff_yr_cmp = None
    cmp_yr_new = cmp_yr_old = None
    yrs_avail = sorted(int(y) for y in p150_all["year"].unique())
    if len(yrs_avail) >= 2:
        cmp_yr_new = yrs_avail[-1]
        cmp_yr_old = (cmp_yr_new - 2) if (cmp_yr_new - 2) in yrs_avail else yrs_avail[0]
        sub_yc = p150_all[p150_all["year"].isin([cmp_yr_old, cmp_yr_new])].sort_values("date")
        if len(sub_yc) >= 6:
            eff_yr_cmp = compare(
                sub_yc["pace150"].to_numpy(dtype=float),
                (sub_yc["year"] == cmp_yr_new).astype(float).to_numpy(),
            )
            if eff_yr_cmp is not None:
                test_names.append("eff_yr_cmp")
                pvals.append(eff_yr_cmp.p)

    trend_3y_wx = None
    if has_wx and "wx_tmean_f" in p150_all.columns:
        sub_wx = p150_all[
            (p150_all["date"] >= max_run_date - pd.Timedelta(days=3 * 365))
            & (p150_all["wx_tmean_f"] >= 40.0)
            & (p150_all["wx_tmean_f"] <= 70.0)
        ].sort_values("date")
        if len(sub_wx) >= 8:
            ord_wx = sub_wx["date"].map(lambda d: d.toordinal()).to_numpy(dtype=float)
            trend_3y_wx = spearman_block(ord_wx, sub_wx["pace150"].to_numpy(dtype=float))
            if trend_3y_wx is not None:
                test_names.append("trend_3y_wx")
                pvals.append(trend_3y_wx["p"])

    block_start = _derive_block_start(work, R)
    block_runs = p150_all[p150_all["date"] >= block_start].sort_values("date")
    eff_block = None
    if len(block_runs) >= 6:
        mid_i = len(block_runs) // 2
        is_second = np.zeros(len(block_runs), dtype=float)
        is_second[mid_i:] = 1.0
        eff_block = compare(block_runs["pace150"].to_numpy(dtype=float), is_second)
        if eff_block is not None:
            test_names.append("eff_block")
            pvals.append(eff_block.p)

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
    if trend_3y is not None or eff_yr_cmp is not None:
        t3_sig = bool(
            trend_3y is not None
            and trend_3y.get("q") is not None
            and trend_3y["q"] < 0.10
            and trend_3y["ci"][0] is not None
            and (trend_3y["ci"][0] > 0 or trend_3y["ci"][1] < 0)
        )
        yc_conf = confidence(eff_yr_cmp) if eff_yr_cmp is not None else "null"
        t3_txt = ""
        if trend_3y is not None:
            ci_t = f"95% CI {trend_3y['ci'][0]:+.2f} to {trend_3y['ci'][1]:+.2f}" if trend_3y["ci"][0] is not None else "CI n/a"
            t3_txt = f"Multi-year trend in pace at 150 bpm: Spearman rho {trend_3y['rho']:+.2f} ({ci_t}, n={trend_3y['n']} runs, {fmt_q(trend_3y.get('q'))})"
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
                f" Heat-adjusted (40\u201370\u00b0F days, n={trend_3y_wx['n']}): "
                f"rho {trend_3y_wx['rho']:+.2f} ({fmt_q(trend_3y_wx.get('q'))})."
            )

        if yc_conf != "null" and eff_yr_cmp is not None:
            conf = yc_conf
            direction = "good" if eff_yr_cmp.diff < 0 else "bad"
            q_val = eff_yr_cmp.q
            title = "Running economy: faster at the same heart rate" if eff_yr_cmp.diff < 0 else "Running economy: slower at the same heart rate"
            txt = f"At 150 bpm, your running economy in {cmp_yr_new} is {_sec_diff_str(eff_yr_cmp.diff)} than in {cmp_yr_old} ({yc_txt}). {t3_txt}.{wx_txt} {OPTICAL_CAVEAT}"
        elif t3_sig and trend_3y is not None:
            conf = "high" if (trend_3y["n"] >= 60 and (trend_3y["q"] or 1.0) < 0.05) else "medium"
            direction = "good" if trend_3y["rho"] < 0 else "bad"
            q_val = trend_3y["q"]
            title = "Running economy trend (pace at 150 bpm)"
            txt = f"Your pace at 150 bpm has trended {'faster' if trend_3y['rho'] < 0 else 'slower'} ({t3_txt}). {wx_txt} {OPTICAL_CAVEAT}"
        else:
            conf = "null"
            direction = "neutral"
            q_val = eff_yr_cmp.q if eff_yr_cmp is not None else (trend_3y.get("q") if trend_3y else None)
            title = "Running economy: no reliable multi-year shift"
            txt = f"Looked, found nothing: no reliable shift in pace at 150 bpm survives FDR ({t3_txt}" + (f"; {yc_txt}" if yc_txt else "") + f").{wx_txt} {OPTICAL_CAVEAT}"

        findings.append(
            Finding(
                id="fit_economy",
                module="fitness",
                title=title,
                text=txt.strip(),
                confidence=conf,
                effect=eff_yr_cmp,
                n_text=f"n={len(p150_all)} reliable outdoor runs",
                q=q_val,
                direction=direction,
                details=[
                    f"{row['period']} (n={row['n']}): pace at 150 bpm {_pace_str(row['pace_150'])}"
                    for row in economy_ctx
                ],
            )
        )

    # VO2max if available
    vo2_ctx: list[dict[str, Any]] = []
    if "vo2max" in R.columns and R["vo2max"].notna().sum() >= 5:
        vo2_df = R.dropna(subset=["vo2max"]).copy()
        vo2_df["month_str"] = vo2_df["date"].dt.strftime("%Y-%m")
        by_m = vo2_df.groupby("month_str", sort=True)["vo2max"].median()
        vo2_ctx = [{"month": str(m), "vo2": round(float(v), 1)} for m, v in by_m.items()]
        findings.append(
            Finding(
                id="fit_vo2",
                module="fitness",
                title="Estimated VO2max trend",
                text=f"Estimated VO2max sits at {by_m.iloc[-1]:.1f} ({by_m.index[-1]}), peak {by_m.max():.1f} ({by_m.idxmax()}).",
                confidence="info",
                n_text=f"n={len(vo2_df)} runs",
            )
        )

    # Weekly chronic volume
    weekly_ctx: list[dict[str, Any]] = []
    if "run_miles" in work.columns:
        idx_df = work.set_index("date")
        wk_mi = idx_df["run_miles"].fillna(0.0).resample("W-MON").sum().tail(52)
        weekly_ctx = [{"week": d.strftime("%Y-%m-%d"), "miles": round(float(v), 2)} for d, v in wk_mi.items()]
        now_28d = float(work["run_miles_28d"].dropna().iloc[-1]) if "run_miles_28d" in work.columns and work["run_miles_28d"].notna().any() else float(work["run_miles"].tail(28).sum())
        findings.append(
            Finding(
                id="fit_load",
                module="fitness",
                title="Running volume and chronic load",
                text=f"Chronic running volume is {now_28d:.1f} mi over the last 28 days (52-week mean {wk_mi.mean():.1f} mi/wk, peak {wk_mi.max():.1f} mi).",
                confidence="info",
                n_text="last 52 weeks",
            )
        )

    if len(block_runs) >= 6 and eff_block is not None:
        raw_conf = confidence(eff_block)
        b_conf = "lead" if raw_conf in ("high", "medium", "lead") else "null"
        b_dir = ("good" if eff_block.diff < 0 else "bad") if b_conf == "lead" else "neutral"
        findings.append(
            Finding(
                id="fit_current_block",
                module="fitness",
                title=f"Current block (since {block_start.strftime('%b %Y')}): {'early economy signal' if b_conf == 'lead' else 'building baseline'}",
                text=(
                    f"In the current block since {block_start.strftime('%Y-%m-%d')} (n={len(block_runs)} reliable runs), "
                    f"pace at 150 bpm shifted {_sec_diff_str(eff_block.diff)} ({_pace_str(eff_block.mean_exp)} vs {_pace_str(eff_block.mean_ctl)}, {fmt_q(eff_block.q)})."
                ),
                confidence=b_conf,
                effect=eff_block,
                n_text=f"n={len(block_runs)} runs",
                q=eff_block.q,
                direction=b_dir,
            )
        )

    return findings, {"economy": economy_ctx, "vo2": vo2_ctx, "weekly": weekly_ctx}

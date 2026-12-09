"""Module: weather — What does local weather do to your runs and sleep?

Four analyses (all offline from Open-Meteo caches + Garmin daily/runs):
1. Local outdoor running economy (fitness-adjusted +-60d EF deviation) & decoupling vs dew point and temp.
2. Rainy days (>= 2 mm daytime precip) vs running probability and daily steps (clean home).
3. Summer heat nights (May 15 - Sep 15, >= 75th pct night temp) and winter cold snaps (Dec-Feb, <= 25th pct)
   vs same-row sleep/recovery deviations (clean home).
4. DST transitions (derived from configured AURA_TZ) and descriptive daylight correlations (collinear with season).

All hypothesis tests across Parts 1-3 share one module-wide Benjamini-Hochberg FDR pass.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .. import config
from ..findings import Finding, fmt_ci, fmt_q
from ..stats import Effect, bh_fdr, binned, compare, confidence, spearman_block

TEMP_EDGES = [-np.inf, 35.0, 50.0, 65.0, 75.0, np.inf]
TEMP_LABELS = ["<35", "35-50", "50-65", "65-75", ">=75"]
DEW_EDGES = [-np.inf, 40.0, 55.0, 65.0, np.inf]
DEW_LABELS = ["<40", "40-55", "55-65", ">=65"]

# (dev_col, raw_col, label, unit, good_when_higher, decimals)
SLEEP_OUTCOMES: list[tuple[str, str, str, str, bool, int]] = [
    ("score_dev", "score", "sleep score", " pts", True, 1),
    ("awake_min_dev", "awake_min", "awake time", " min", False, 0),
    ("deep_min_dev", "deep_min", "deep sleep", " min", True, 0),
    ("hrv_dev", "hrv", "overnight HRV", " ms", True, 1),
    ("rhr_dev", "rhr", "resting HR", " bpm", False, 1),
    ("sleep_avg_hr_dev", "sleep_avg_hr", "overnight avg HR", " bpm", False, 1),
]


@dataclass
class _SpearmanTest:
    res: dict[str, Any]
    q: float | None = None

    def ci_excludes_zero(self) -> bool:
        ci = self.res.get("ci")
        return bool(ci and ci[0] is not None and ci[1] is not None and (ci[0] > 0 or ci[1] < 0))

    def conf(self) -> str:
        n = int(self.res.get("n") or 0)
        q = self.q if self.q is not None else self.res.get("p")
        if not self.ci_excludes_zero() or q is None or q >= 0.10:
            return "null"
        if n >= 15 and q < 0.05:
            return "high"
        if n >= 10 and q < 0.10:
            return "medium"
        if n >= 5:
            return "lead"
        return "null"


def _is_home_outdoor_run(R: pd.DataFrame, away_dates: set[dt.date]) -> pd.Series:
    rtype = R["type"].fillna("").astype(str).str.lower() if "type" in R else pd.Series("", index=R.index)
    is_indoor = rtype.str.contains("treadmill|indoor|track", regex=True, na=False)
    hr_ok = R["hr_ok"].map(lambda v: v is True) if "hr_ok" in R else pd.Series(False, index=R.index)
    miles = pd.to_numeric(R["miles"], errors="coerce") if "miles" in R else pd.Series(np.nan, index=R.index)
    ef = pd.to_numeric(R["ef"], errors="coerce") if "ef" in R else pd.Series(np.nan, index=R.index)
    r_dates = pd.to_datetime(R["date"], errors="coerce").dt.date
    at_home = ~r_dates.isin(away_dates)
    return at_home & (~is_indoor) & hr_ok & (miles >= 2.0) & ef.notna()


def _attach_run_weather(runs: pd.DataFrame, wx_hourly: pd.DataFrame | None) -> pd.DataFrame:
    """Attach mean hourly temp_f and dew_f over [start, start + min] via linear interpolation."""
    runs = runs.copy()
    runs["temp_f"] = np.nan
    runs["dew_f"] = np.nan
    if runs.empty or wx_hourly is None or wx_hourly.empty:
        return runs

    wh = wx_hourly.dropna(subset=["time"]).sort_values("time")
    if wh.empty:
        return runs
    # Seconds since 1970-01-01 (timezone-naive) for unit-safe numpy interpolation
    epoch = pd.Timestamp("1970-01-01")
    t_sec = (wh["time"] - epoch).dt.total_seconds().values.astype(float)
    temp_v = pd.to_numeric(wh["temp_f"], errors="coerce").values.astype(float)
    dew_v = pd.to_numeric(wh["dew_f"], errors="coerce").values.astype(float)
    t_min, t_max = float(t_sec[0]), float(t_sec[-1])

    temps: list[float] = []
    dews: list[float] = []
    for _, r in runs.iterrows():
        st = pd.to_datetime(r.get("start"), errors="coerce")
        if pd.isna(st):
            temps.append(np.nan)
            dews.append(np.nan)
            continue
        dur_min = float(r["min"]) if pd.notna(r.get("min")) and float(r["min"]) > 0 else 30.0
        t0 = float((st - epoch).total_seconds())
        t1 = t0 + dur_min * 60.0
        if t0 < t_min - 3600 or t1 > t_max + 3600:
            temps.append(np.nan)
            dews.append(np.nan)
            continue
        # Guard against multi-hour gaps in hourly series
        idx0 = int(np.searchsorted(t_sec, t0, side="right")) - 1
        idx1 = int(np.searchsorted(t_sec, t1, side="left"))
        idx0 = max(0, min(idx0, len(t_sec) - 1))
        idx1 = max(0, min(idx1, len(t_sec) - 1))
        if abs(t0 - t_sec[idx0]) > 7200 or abs(t1 - t_sec[idx1]) > 7200:
            temps.append(np.nan)
            dews.append(np.nan)
            continue
        n_pts = max(2, int(round(dur_min / 5.0)) + 1)
        grid = np.linspace(t0, t1, n_pts)
        # Only interpolate over finite values in the local slice
        lo_i = max(0, idx0 - 1)
        hi_i = min(len(t_sec), idx1 + 2)
        ts_loc = t_sec[lo_i:hi_i]
        tv_loc = temp_v[lo_i:hi_i]
        dv_loc = dew_v[lo_i:hi_i]
        mt = ~np.isnan(tv_loc)
        md = ~np.isnan(dv_loc)
        temps.append(float(np.interp(grid, ts_loc[mt], tv_loc[mt]).mean()) if mt.sum() >= 1 else np.nan)
        dews.append(float(np.interp(grid, ts_loc[md], dv_loc[md]).mean()) if md.sum() >= 1 else np.nan)

    runs["temp_f"] = temps
    runs["dew_f"] = dews
    return runs


def _compute_ef_dev_pct(runs: pd.DataFrame, window_days: int = 60, min_neighbors: int = 5) -> pd.Series:
    """100 * (ef / median ef of other reliable home runs within +-60 days - 1)."""
    dates = pd.to_datetime(runs["date"]).values.astype("datetime64[D]").astype("int64")
    efs = pd.to_numeric(runs["ef"], errors="coerce").values.astype(float)
    out = np.full(len(runs), np.nan, dtype=float)
    for i in range(len(runs)):
        if np.isnan(efs[i]):
            continue
        m = (np.abs(dates - dates[i]) <= window_days) & (np.arange(len(runs)) != i) & (~np.isnan(efs))
        if int(m.sum()) >= min_neighbors:
            med = float(np.median(efs[m]))
            if med > 0:
                out[i] = 100.0 * (efs[i] / med - 1.0)
    return pd.Series(out, index=runs.index)


def _format_bins(raw_bins: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for b in raw_bins:
        ci = b.get("ci") or (None, None)
        out.append(
            {
                "bin": b["bin"],
                "n": int(b["n"]),
                "ef_dev_pct": round(float(b["mean"]), 2) if b.get("mean") is not None else None,
                "ci": [
                    round(float(ci[0]), 2) if ci[0] is not None else None,
                    round(float(ci[1]), 2) if ci[1] is not None else None,
                ],
            }
        )
    return out


def _pace_shift_sec_per_mi(ef_diff_pct: float, median_pace_min_mi: float | None) -> float | None:
    """Convert EF % change to pace change (sec/mi; positive = slower) at fixed HR."""
    if median_pace_min_mi is None or np.isnan(median_pace_min_mi) or (1.0 + ef_diff_pct / 100.0) <= 0:
        return None
    return float((median_pace_min_mi * 60.0) * (1.0 / (1.0 + ef_diff_pct / 100.0) - 1.0))


def _dst_transitions(years: range) -> list[tuple[dt.date, str]]:
    """Detect DST transition dates for config.LOCAL_TZ across the given years."""
    tz = config.LOCAL_TZ
    out: list[tuple[dt.date, str]] = []
    for y in years:
        d = dt.date(y, 1, 1)
        end = dt.date(y, 12, 31)
        prev_off = dt.datetime(d.year, d.month, d.day, 12, 0, tzinfo=tz).utcoffset()
        d += dt.timedelta(days=1)
        while d <= end:
            cur_off = dt.datetime(d.year, d.month, d.day, 12, 0, tzinfo=tz).utcoffset()
            if prev_off is not None and cur_off is not None and cur_off != prev_off:
                kind = "spring" if cur_off > prev_off else "fall"
                out.append((d, kind))
            prev_off = cur_off
            d += dt.timedelta(days=1)
    return sorted(out)


def _fmt_pace(p: float) -> str:
    mins = int(p)
    secs = int(round((p - mins) * 60))
    if secs == 60:
        mins += 1
        secs = 0
    return f"{mins}:{secs:02d}/mi"


def _eff_summary(eff: Effect | None, unit: str = "") -> dict[str, Any] | None:
    if eff is None:
        return None
    return {
        "diff": round(float(eff.diff), 3),
        "ci": [round(float(eff.ci[0]), 3), round(float(eff.ci[1]), 3)],
        "mean_exp": round(float(eff.mean_exp), 3),
        "mean_ctl": round(float(eff.mean_ctl), 3),
        "n_exp": int(eff.n_exp),
        "n_ctl": int(eff.n_ctl),
        "q": round(float(eff.q), 4) if eff.q is not None else None,
        "unit": unit.strip(),
    }


def run(
    df: pd.DataFrame,
    wx_daily: pd.DataFrame | None = None,
    wx_hourly: pd.DataFrame | None = None,
    runs_analysed: pd.DataFrame | None = None,
) -> tuple[list[Finding], dict[str, Any]]:
    if df is None or df.empty or wx_daily is None or wx_daily.empty:
        return [], {"skipped": "weather data unavailable (set AURA_LAT and AURA_LON to enable)"}

    d = df.sort_values("date").reset_index(drop=True).copy()
    wxd = wx_daily.copy()
    wxd["date"] = pd.to_datetime(wxd["date"])
    wx_cols = [c for c in wxd.columns if c != "date"]
    d = d.drop(columns=[c for c in wx_cols if c in d.columns])
    d = d.merge(wxd, on="date", how="left")

    # Central registry of all hypothesis tests for module-wide BH FDR
    fdr_items: list[Effect | _SpearmanTest] = []

    def _reg_eff(eff: Effect | None) -> Effect | None:
        if eff is not None:
            fdr_items.append(eff)
        return eff

    def _reg_sp(sp: dict[str, Any] | None) -> _SpearmanTest | None:
        if sp is None:
            return None
        st = _SpearmanTest(res=sp)
        if sp.get("p") is not None:
            fdr_items.append(st)
        return st

    # ------------------------------------------------------------------ 1. Runs
    temp_bins: list[dict[str, Any]] = []
    dew_bins: list[dict[str, Any]] = []
    runs_ctx: list[dict[str, Any]] = []

    sp_dew_ef: _SpearmanTest | None = None
    sp_temp_ef: _SpearmanTest | None = None
    eff_dew60: Effect | None = None
    eff_temp75: Effect | None = None
    eff_temp35: Effect | None = None
    sp_dew_dec: _SpearmanTest | None = None
    eff_dew60_dec: Effect | None = None
    median_pace_all: float | None = None
    n_home_with_wx = 0

    away_dates: set[dt.date] = set()
    if "away" in d.columns:
        away_dates = set(d.loc[d["away"] == 1, "date"].dt.date.tolist())

    if runs_analysed is not None and not runs_analysed.empty:
        R = runs_analysed.copy()
        R["date"] = pd.to_datetime(R["date"], errors="coerce")
        home_runs = R[_is_home_outdoor_run(R, away_dates)].copy()
        if not home_runs.empty:
            home_runs["_start_ts"] = pd.to_datetime(home_runs["start"], errors="coerce")
            home_runs = home_runs.sort_values(["_start_ts", "date"]).reset_index(drop=True)
            home_runs["ef_dev_pct"] = _compute_ef_dev_pct(home_runs, window_days=60, min_neighbors=5)
            home_runs = _attach_run_weather(home_runs, wx_hourly)

            wx_valid = home_runs[home_runs["temp_f"].notna() & home_runs["dew_f"].notna()].copy()
            n_home_with_wx = len(wx_valid)
            ef_valid = wx_valid[wx_valid["ef_dev_pct"].notna()].copy()

            if not ef_valid.empty:
                paces = pd.to_numeric(ef_valid["pace_min_mi"], errors="coerce").dropna()
                median_pace_all = float(paces.median()) if len(paces) else None

                temp_bins = _format_bins(binned(ef_valid["temp_f"].values, ef_valid["ef_dev_pct"].values, TEMP_EDGES, TEMP_LABELS))
                dew_bins = _format_bins(binned(ef_valid["dew_f"].values, ef_valid["ef_dev_pct"].values, DEW_EDGES, DEW_LABELS))

                sp_dew_ef = _reg_sp(spearman_block(ef_valid["dew_f"].values, ef_valid["ef_dev_pct"].values))
                sp_temp_ef = _reg_sp(spearman_block(ef_valid["temp_f"].values, ef_valid["ef_dev_pct"].values))
                eff_dew60 = _reg_eff(compare(ef_valid["ef_dev_pct"].values, (ef_valid["dew_f"] >= 60.0).astype(float).values))
                eff_temp75 = _reg_eff(compare(ef_valid["ef_dev_pct"].values, (ef_valid["temp_f"] >= 75.0).astype(float).values))
                eff_temp35 = _reg_eff(compare(ef_valid["ef_dev_pct"].values, (ef_valid["temp_f"] < 35.0).astype(float).values))

                for _, r in ef_valid.iterrows():
                    runs_ctx.append(
                        {
                            "date": r["date"].strftime("%Y-%m-%d"),
                            "temp_f": round(float(r["temp_f"]), 1),
                            "dew_f": round(float(r["dew_f"]), 1),
                            "ef_dev_pct": round(float(r["ef_dev_pct"]), 2),
                            "pace": round(float(r["pace_min_mi"]), 2) if pd.notna(r.get("pace_min_mi")) else None,
                        }
                    )

            # Decoupling (HR drift) vs dew point for runs >= 40 min
            dec_valid = wx_valid[(pd.to_numeric(wx_valid["min"], errors="coerce") >= 40.0) & wx_valid["decoupling"].notna()].copy()
            if not dec_valid.empty:
                sp_dew_dec = _reg_sp(spearman_block(dec_valid["dew_f"].values, dec_valid["decoupling"].values))
                eff_dew60_dec = _reg_eff(compare(dec_valid["decoupling"].values, (dec_valid["dew_f"] >= 60.0).astype(float).values))

    # ------------------------------------------------------------------ 2. Rain
    clean_wx = d[d["clean_home"].fillna(False).astype(bool) & d["wx_tmean_f"].notna()].reset_index(drop=True)
    eff_rain_run: Effect | None = None
    eff_rain_steps: Effect | None = None
    if not clean_wx.empty and "wx_day_precip_mm" in clean_wx:
        rain_exp = (clean_wx["wx_day_precip_mm"] >= 2.0).astype(float).where(clean_wx["wx_day_precip_mm"].notna())
        if "run_n" in clean_wx:
            ran_pct = (clean_wx["run_n"] > 0).astype(float) * 100.0
            eff_rain_run = _reg_eff(compare(ran_pct.values, rain_exp.values))
        if "day_steps" in clean_wx:
            eff_rain_steps = _reg_eff(compare(pd.to_numeric(clean_wx["day_steps"], errors="coerce").values, rain_exp.values))

    # ------------------------------------------------------------------ 3. Heat nights & cold snaps
    clean_all = d[d["clean_home"].fillna(False).astype(bool)].reset_index(drop=True)
    m = clean_all["date"].dt.month
    day_of_m = clean_all["date"].dt.day
    summer_mask = ((m == 5) & (day_of_m >= 15)) | m.isin([6, 7, 8]) | ((m == 9) & (day_of_m <= 15))
    winter_mask = m.isin([12, 1, 2])

    summer = clean_all[summer_mask].reset_index(drop=True)
    winter = clean_all[winter_mask].reset_index(drop=True)

    heat_thresh_f: float | None = None
    heat_tests: list[tuple[str, str, str, bool, int, Effect, float, float]] = []
    if len(summer) >= 20 and "wx_night_temp_f" in summer:
        nt = summer["wx_night_temp_f"].dropna()
        if len(nt) >= 20:
            heat_thresh_f = float(nt.quantile(0.75))
            h_exp = (summer["wx_night_temp_f"] >= heat_thresh_f).astype(float).where(summer["wx_night_temp_f"].notna())
            for dcol, rcol, label, unit, good_hi, nd in SLEEP_OUTCOMES:
                if dcol not in summer or rcol not in summer:
                    continue
                eff = _reg_eff(compare(pd.to_numeric(summer[dcol], errors="coerce").values, h_exp.values))
                if eff is None:
                    continue
                raw = pd.to_numeric(summer[rcol], errors="coerce")
                r_exp = float(raw[h_exp == 1].mean())
                r_ctl = float(raw[h_exp == 0].mean())
                heat_tests.append((dcol, label, unit, good_hi, nd, eff, r_exp, r_ctl))

    cold_thresh_f: float | None = None
    cold_tests: list[tuple[str, str, str, bool, int, Effect, float, float]] = []
    if len(winter) >= 20 and "wx_night_temp_f" in winter:
        nt = winter["wx_night_temp_f"].dropna()
        if len(nt) >= 20:
            cold_thresh_f = float(nt.quantile(0.25))
            c_exp = (winter["wx_night_temp_f"] <= cold_thresh_f).astype(float).where(winter["wx_night_temp_f"].notna())
            for dcol, rcol, label, unit, good_hi, nd in SLEEP_OUTCOMES:
                if dcol not in winter or rcol not in winter:
                    continue
                eff = _reg_eff(compare(pd.to_numeric(winter[dcol], errors="coerce").values, c_exp.values))
                if eff is None:
                    continue
                raw = pd.to_numeric(winter[rcol], errors="coerce")
                r_exp = float(raw[c_exp == 1].mean())
                r_ctl = float(raw[c_exp == 0].mean())
                cold_tests.append((dcol, label, unit, good_hi, nd, eff, r_exp, r_ctl))

    # ------------------------------------------------------------------ Module-wide BH FDR
    pvals = [item.p if isinstance(item, Effect) else item.res.get("p") for item in fdr_items]
    qs = bh_fdr(pvals)
    for item, q in zip(fdr_items, qs):
        item.q = q

    # ------------------------------------------------------------------ Build findings
    findings: list[Finding] = []

    # Finding 1a: Dew point & running economy
    def _is_sig_eff(eff: Effect | None) -> bool:
        return bool(eff is not None and eff.q is not None and eff.q < 0.10 and eff.ci_excludes_zero() and confidence(eff) != "null")

    if eff_dew60 is not None or sp_dew_ef is not None:
        dew_sig_eff = _is_sig_eff(eff_dew60)
        dew_sig_sp = sp_dew_ef is not None and sp_dew_ef.conf() != "null"
        sec_shift = _pace_shift_sec_per_mi(eff_dew60.diff, median_pace_all) if eff_dew60 is not None else None
        pace_str = _fmt_pace(median_pace_all) if median_pace_all is not None else "n/a"

        details_dew = []
        if sp_dew_ef is not None:
            r_ = sp_dew_ef.res
            details_dew.append(
                f"Spearman(dew point, EF dev): rho={r_['rho']:+.2f}, {fmt_ci(r_['ci'], 2)}, n={r_['n']}, {fmt_q(sp_dew_ef.q)}"
            )
        if eff_dew60 is not None:
            details_dew.append(
                f"Dew >= 60 °F vs < 60 °F: EF {eff_dew60.diff:+.2f}% ({fmt_ci(eff_dew60.ci, 2, '%')}), "
                f"n={eff_dew60.n_exp}/{eff_dew60.n_ctl}, {fmt_q(eff_dew60.q)}"
            )
        for b in dew_bins:
            if b["n"] > 0 and b["ef_dev_pct"] is not None:
                details_dew.append(
                    f"Dew {b['bin']} °F: {b['ef_dev_pct']:+.1f}% EF [{b['ci'][0]:+.1f}%, {b['ci'][1]:+.1f}%] (n={b['n']})"
                )

        if dew_sig_eff and eff_dew60 is not None:
            conf = confidence(eff_dew60)
            pace_clause = ""
            if sec_shift is not None:
                slower_word = "slower" if sec_shift > 0 else "faster"
                pace_clause = (
                    f" At the same heart rate (around your {pace_str} median pace), you run about "
                    f"{abs(sec_shift):.0f} sec/mi {slower_word} when the dew point is >= 60 °F."
                )
            sp_clause = (
                f" Across all runs, dew point tracks economy at Spearman rho={sp_dew_ef.res['rho']:+.2f} "
                f"({fmt_ci(sp_dew_ef.res['ci'], 2)}, {fmt_q(sp_dew_ef.q)})."
                if sp_dew_ef is not None
                else ""
            )
            txt = (
                f"On humid outdoor runs (dew point >= 60 °F), your fitness-adjusted running economy is "
                f"{eff_dew60.diff:+.1f}% compared with drier runs (raw EF dev {eff_dew60.mean_exp:+.1f}% vs "
                f"{eff_dew60.mean_ctl:+.1f}%).{pace_clause}{sp_clause} "
                f"n={eff_dew60.n_exp} vs {eff_dew60.n_ctl} reliable outdoor home runs; "
                f"{fmt_ci(eff_dew60.ci, 1, '%')}; {fmt_q(eff_dew60.q)}. "
                f"Caveat: wrist optical HR and route/effort mix vary across seasons, though the +-60-day baseline removes slow fitness drift."
            )
            findings.append(
                Finding(
                    id="wx_run_dew",
                    module="weather",
                    title="Humid air (dew point >= 60 °F) slows your running economy",
                    text=txt,
                    confidence=conf,
                    effect=eff_dew60,
                    n_text=f"n={eff_dew60.n_exp} vs {eff_dew60.n_ctl} outdoor runs",
                    q=eff_dew60.q,
                    direction="bad" if eff_dew60.diff < 0 else "good",
                    actionable=True,
                    details=details_dew,
                    extra={"pace_shift_sec_per_mi": round(sec_shift, 1) if sec_shift is not None else None, "n_home_with_wx": n_home_with_wx},
                )
            )
        elif dew_sig_sp and sp_dew_ef is not None:
            r_ = sp_dew_ef.res
            txt = (
                f"Across {r_['n']} reliable outdoor home runs, higher dew point correlates with "
                f"{'worse' if r_['rho'] < 0 else 'better'} fitness-adjusted running economy "
                f"(Spearman rho={r_['rho']:+.2f}, {fmt_ci(r_['ci'], 2)}, {fmt_q(sp_dew_ef.q)}). "
                f"Comparing dew >= 60 °F vs < 60 °F gives {eff_dew60.diff:+.1f}% ({fmt_ci(eff_dew60.ci, 1, '%')}, "
                f"n={eff_dew60.n_exp} vs {eff_dew60.n_ctl}, {fmt_q(eff_dew60.q)})."
                if eff_dew60 is not None
                else f"Across {r_['n']} reliable outdoor home runs, higher dew point correlates with running economy "
                f"(Spearman rho={r_['rho']:+.2f}, {fmt_ci(r_['ci'], 2)}, {fmt_q(sp_dew_ef.q)})."
            )
            findings.append(
                Finding(
                    id="wx_run_dew",
                    module="weather",
                    title="Higher dew point tracks lower running economy",
                    text=txt,
                    confidence=sp_dew_ef.conf(),
                    effect=eff_dew60,
                    n_text=f"n={r_['n']} outdoor runs",
                    q=sp_dew_ef.q,
                    direction="bad" if r_["rho"] < 0 else "good",
                    actionable=True,
                    details=details_dew,
                    extra={"n_home_with_wx": n_home_with_wx},
                )
            )
        else:
            ref = eff_dew60
            pace_clause = ""
            if ref is not None and sec_shift is not None:
                slower_word = "slower" if sec_shift > 0 else "faster"
                pace_clause = (
                    f" — about {abs(sec_shift):.0f} sec/mi {slower_word} at the same heart rate "
                    f"at your {pace_str} median pace, though not past the module-wide FDR bar"
                )
            txt = (
                f"Looked, found nothing: no reliable dew-point effect on fitness-adjusted outdoor running economy "
                f"(dew >= 60 °F: {ref.diff:+.1f}%, {fmt_ci(ref.ci, 1, '%')}, n={ref.n_exp} vs {ref.n_ctl}, "
                f"{fmt_q(ref.q)}{pace_clause})."
                if ref is not None
                else "Looked, found nothing: no reliable dew-point effect on outdoor running economy."
            )
            findings.append(
                Finding(
                    id="wx_run_dew",
                    module="weather",
                    title="Dew point and running economy: no reliable effect",
                    text=txt,
                    confidence="null",
                    effect=ref,
                    n_text=f"n={ref.n_exp} vs {ref.n_ctl} outdoor runs" if ref else "",
                    q=ref.q if ref else None,
                    direction="neutral",
                    actionable=True,
                    details=details_dew,
                    extra={"pace_shift_sec_per_mi": round(sec_shift, 1) if sec_shift is not None else None, "n_home_with_wx": n_home_with_wx},
                )
            )

    # Finding 1b: Temperature (hot >= 75 °F and cold < 35 °F) & running economy
    if any(x is not None for x in (eff_temp75, eff_temp35, sp_temp_ef)):
        details_temp = []
        if sp_temp_ef is not None:
            r_ = sp_temp_ef.res
            details_temp.append(
                f"Spearman(temp, EF dev): rho={r_['rho']:+.2f}, {fmt_ci(r_['ci'], 2)}, n={r_['n']}, {fmt_q(sp_temp_ef.q)}"
            )
        if eff_temp75 is not None:
            details_temp.append(
                f"Temp >= 75 °F vs < 75 °F: EF {eff_temp75.diff:+.2f}% ({fmt_ci(eff_temp75.ci, 2, '%')}), "
                f"n={eff_temp75.n_exp}/{eff_temp75.n_ctl}, {fmt_q(eff_temp75.q)}"
            )
        if eff_temp35 is not None:
            details_temp.append(
                f"Temp < 35 °F vs >= 35 °F: EF {eff_temp35.diff:+.2f}% ({fmt_ci(eff_temp35.ci, 2, '%')}), "
                f"n={eff_temp35.n_exp}/{eff_temp35.n_ctl}, {fmt_q(eff_temp35.q)}"
            )
        for b in temp_bins:
            if b["n"] > 0 and b["ef_dev_pct"] is not None:
                details_temp.append(
                    f"Temp {b['bin']} °F: {b['ef_dev_pct']:+.1f}% EF [{b['ci'][0]:+.1f}%, {b['ci'][1]:+.1f}%] (n={b['n']})"
                )

        # Hot runs finding
        if eff_temp75 is not None:
            hot_sig = _is_sig_eff(eff_temp75)
            sec_hot = _pace_shift_sec_per_mi(eff_temp75.diff, median_pace_all)
            if hot_sig:
                pace_c = f" (~{abs(sec_hot):.0f} sec/mi {'slower' if sec_hot > 0 else 'faster'} at the same HR)" if sec_hot is not None else ""
                txt = (
                    f"On hot outdoor runs (>= 75 °F), your fitness-adjusted running economy is {eff_temp75.diff:+.1f}% "
                    f"compared with cooler runs{pace_c} (raw EF dev {eff_temp75.mean_exp:+.1f}% vs {eff_temp75.mean_ctl:+.1f}%). "
                    f"n={eff_temp75.n_exp} vs {eff_temp75.n_ctl} reliable outdoor home runs; "
                    f"{fmt_ci(eff_temp75.ci, 1, '%')}; {fmt_q(eff_temp75.q)}."
                )
                findings.append(
                    Finding(
                        id="wx_run_hot",
                        module="weather",
                        title="Hot runs (>= 75 °F) reduce running economy",
                        text=txt,
                        confidence=confidence(eff_temp75),
                        effect=eff_temp75,
                        n_text=f"n={eff_temp75.n_exp} vs {eff_temp75.n_ctl} outdoor runs",
                        q=eff_temp75.q,
                        direction="bad" if eff_temp75.diff < 0 else "good",
                        actionable=True,
                        details=details_temp,
                    )
                )
            else:
                txt = (
                    f"Looked, found nothing: no reliable running-economy change on hot outdoor runs (>= 75 °F: "
                    f"{eff_temp75.diff:+.1f}%, {fmt_ci(eff_temp75.ci, 1, '%')}, n={eff_temp75.n_exp} vs {eff_temp75.n_ctl}, "
                    f"{fmt_q(eff_temp75.q)})."
                )
                findings.append(
                    Finding(
                        id="wx_run_hot",
                        module="weather",
                        title="Hot runs (>= 75 °F): no reliable economy drop",
                        text=txt,
                        confidence="null",
                        effect=eff_temp75,
                        n_text=f"n={eff_temp75.n_exp} vs {eff_temp75.n_ctl} outdoor runs",
                        q=eff_temp75.q,
                        direction="neutral",
                        actionable=True,
                        details=details_temp,
                    )
                )

        # Cold runs finding
        if eff_temp35 is not None:
            cold_sig = _is_sig_eff(eff_temp35)
            if cold_sig:
                txt = (
                    f"On freezing outdoor runs (< 35 °F), your fitness-adjusted running economy is {eff_temp35.diff:+.1f}% "
                    f"compared with warmer runs (raw EF dev {eff_temp35.mean_exp:+.1f}% vs {eff_temp35.mean_ctl:+.1f}%). "
                    f"n={eff_temp35.n_exp} vs {eff_temp35.n_ctl} reliable outdoor home runs; "
                    f"{fmt_ci(eff_temp35.ci, 1, '%')}; {fmt_q(eff_temp35.q)}."
                )
                findings.append(
                    Finding(
                        id="wx_run_cold",
                        module="weather",
                        title="Freezing runs (< 35 °F) shift running economy",
                        text=txt,
                        confidence=confidence(eff_temp35),
                        effect=eff_temp35,
                        n_text=f"n={eff_temp35.n_exp} vs {eff_temp35.n_ctl} outdoor runs",
                        q=eff_temp35.q,
                        direction="good" if eff_temp35.diff > 0 else "bad",
                        actionable=False,
                        details=details_temp[:4],
                    )
                )
            else:
                txt = (
                    f"Looked, found nothing: freezing outdoor runs (< 35 °F) show no reliable economy difference "
                    f"({eff_temp35.diff:+.1f}%, {fmt_ci(eff_temp35.ci, 1, '%')}, n={eff_temp35.n_exp} vs {eff_temp35.n_ctl}, "
                    f"{fmt_q(eff_temp35.q)})."
                )
                findings.append(
                    Finding(
                        id="wx_run_cold",
                        module="weather",
                        title="Freezing runs (< 35 °F): no reliable economy change",
                        text=txt,
                        confidence="null",
                        effect=eff_temp35,
                        n_text=f"n={eff_temp35.n_exp} vs {eff_temp35.n_ctl} outdoor runs",
                        q=eff_temp35.q,
                        direction="neutral",
                        actionable=False,
                        details=details_temp[:4],
                    )
                )
        elif temp_bins:
            n_cold = temp_bins[0]["n"]
            findings.append(
                Finding(
                    id="wx_run_cold",
                    module="weather",
                    title="Freezing runs (< 35 °F): too few runs to test",
                    text=(
                        f"Looked, found nothing: only {n_cold} reliable outdoor home run(s) below 35 °F "
                        f"with +-60-day neighbours (need at least 3 to compare)."
                    ),
                    confidence="null",
                    n_text=f"n={n_cold} freezing runs",
                    direction="neutral",
                    actionable=False,
                )
            )

    # Finding 1c: Aerobic decoupling vs dew point (runs >= 40 min)
    if sp_dew_dec is not None or eff_dew60_dec is not None:
        details_dec = []
        if sp_dew_dec is not None:
            r_ = sp_dew_dec.res
            details_dec.append(
                f"Spearman(dew point, decoupling): rho={r_['rho']:+.2f}, {fmt_ci(r_['ci'], 2)}, n={r_['n']}, {fmt_q(sp_dew_dec.q)}"
            )
        if eff_dew60_dec is not None:
            details_dec.append(
                f"Dew >= 60 °F vs < 60 °F: decoupling {eff_dew60_dec.diff:+.1f}% "
                f"(raw {eff_dew60_dec.mean_exp:.1f}% vs {eff_dew60_dec.mean_ctl:.1f}%), "
                f"{fmt_ci(eff_dew60_dec.ci, 1, '%')}, n={eff_dew60_dec.n_exp}/{eff_dew60_dec.n_ctl}, {fmt_q(eff_dew60_dec.q)}"
            )
        dec_sig_eff = _is_sig_eff(eff_dew60_dec)
        dec_sig_sp = sp_dew_dec is not None and sp_dew_dec.conf() != "null"

        if dec_sig_eff and eff_dew60_dec is not None:
            txt = (
                f"On outdoor runs of 40+ minutes in humid air (dew point >= 60 °F), your aerobic decoupling (second-half HR drift) "
                f"is {eff_dew60_dec.diff:+.1f} percentage points higher (raw {eff_dew60_dec.mean_exp:.1f}% vs {eff_dew60_dec.mean_ctl:.1f}%). "
                f"n={eff_dew60_dec.n_exp} vs {eff_dew60_dec.n_ctl} runs; {fmt_ci(eff_dew60_dec.ci, 1, '%')}; {fmt_q(eff_dew60_dec.q)}."
            )
            findings.append(
                Finding(
                    id="wx_run_decoupling",
                    module="weather",
                    title="Humidity increases HR drift on 40+ min runs",
                    text=txt,
                    confidence=confidence(eff_dew60_dec),
                    effect=eff_dew60_dec,
                    n_text=f"n={eff_dew60_dec.n_exp} vs {eff_dew60_dec.n_ctl} long runs",
                    q=eff_dew60_dec.q,
                    direction="bad" if eff_dew60_dec.diff > 0 else "good",
                    actionable=True,
                    details=details_dec,
                )
            )
        elif dec_sig_sp and sp_dew_dec is not None:
            r_ = sp_dew_dec.res
            txt = (
                f"Across {r_['n']} reliable outdoor runs of 40+ minutes, higher dew point tracks higher aerobic decoupling "
                f"(Spearman rho={r_['rho']:+.2f}, {fmt_ci(r_['ci'], 2)}, {fmt_q(sp_dew_dec.q)})."
            )
            findings.append(
                Finding(
                    id="wx_run_decoupling",
                    module="weather",
                    title="Higher dew point tracks greater HR drift on 40+ min runs",
                    text=txt,
                    confidence=sp_dew_dec.conf(),
                    effect=eff_dew60_dec,
                    n_text=f"n={r_['n']} long runs",
                    q=sp_dew_dec.q,
                    direction="bad" if r_["rho"] > 0 else "good",
                    actionable=True,
                    details=details_dec,
                )
            )
        else:
            ref = eff_dew60_dec
            if ref is not None:
                txt = (
                    f"Looked, found nothing: no reliable effect of dew point on aerobic decoupling in 40+ min outdoor runs "
                    f"(dew >= 60 °F: {ref.diff:+.1f}%, {fmt_ci(ref.ci, 1, '%')}, n={ref.n_exp} vs {ref.n_ctl}, {fmt_q(ref.q)})."
                )
                n_txt = f"n={ref.n_exp} vs {ref.n_ctl} long runs"
                q_val = ref.q
            else:
                r_ = sp_dew_dec.res  # type: ignore[union-attr]
                txt = (
                    f"Looked, found nothing: no reliable correlation between dew point and decoupling in 40+ min outdoor runs "
                    f"(rho={r_['rho']:+.2f}, {fmt_ci(r_['ci'], 2)}, n={r_['n']}, {fmt_q(sp_dew_dec.q)})."  # type: ignore[union-attr]
                )
                n_txt = f"n={r_['n']} long runs"
                q_val = sp_dew_dec.q  # type: ignore[union-attr]
            findings.append(
                Finding(
                    id="wx_run_decoupling",
                    module="weather",
                    title="Dew point and HR drift (40+ min runs): no reliable effect",
                    text=txt,
                    confidence="null",
                    effect=ref,
                    n_text=n_txt,
                    q=q_val,
                    direction="neutral",
                    actionable=False,
                    details=details_dec,
                )
            )

    # Finding 2: Rainy days
    rain_candidates = [
        ("run_prob", "chance of running", " pct pts", True, 1, eff_rain_run),
        ("day_steps", "daily steps", " steps", True, 0, eff_rain_steps),
    ]
    rain_avail = [c for c in rain_candidates if c[5] is not None]
    if rain_avail:
        rain_sig = [c for c in rain_avail if _is_sig_eff(c[5])]
        pick_r = max(rain_sig or rain_avail, key=lambda c: abs(c[5].g or 0.0))
        rkey, rlabel, runit, rgood_hi, rnd, reff = pick_r
        details_rain = []
        for _k, lbl, un, _gh, nd_, ef in rain_avail:
            fl = "*" if (ef.q is not None and ef.q < 0.10 and ef.ci_excludes_zero()) else " "
            details_rain.append(
                f"{fl} {lbl}: {ef.diff:+.{nd_}f}{un} [{ef.ci[0]:+.{nd_}f}, {ef.ci[1]:+.{nd_}f}] "
                f"(raw {ef.mean_exp:.{nd_}f} vs {ef.mean_ctl:.{nd_}f}{un}) n={ef.n_exp}/{ef.n_ctl} {fmt_q(ef.q)}"
            )
        n_text = f"n={reff.n_exp} rainy vs {reff.n_ctl} dry clean home days"
        if rain_sig:
            dir_w = "higher" if reff.diff > 0 else "lower"
            if rkey == "run_prob":
                txt = (
                    f"On rainy days (>= 2 mm daytime rain), your probability of running is {abs(reff.diff):.1f} percentage points "
                    f"{dir_w} ({reff.mean_exp:.1f}% vs {reff.mean_ctl:.1f}% of days). "
                    f"{n_text}; {fmt_ci(reff.ci, 1, ' pct pts')}; {fmt_q(reff.q)}."
                )
            else:
                txt = (
                    f"On rainy days (>= 2 mm daytime rain), you average {abs(reff.diff):,.0f} {('more' if reff.diff > 0 else 'fewer')} "
                    f"steps ({reff.mean_exp:,.0f} vs {reff.mean_ctl:,.0f} steps). "
                    f"{n_text}; {fmt_ci(reff.ci, 0, ' steps')}; {fmt_q(reff.q)}."
                )
            findings.append(
                Finding(
                    id="wx_rain",
                    module="weather",
                    title=f"Rainy days (>= 2 mm) -> {rlabel}",
                    text=txt,
                    confidence=confidence(reff),
                    effect=reff,
                    n_text=n_text,
                    q=reff.q,
                    direction="good" if ((reff.diff > 0) == rgood_hi) else "bad",
                    actionable=True,
                    details=details_rain,
                )
            )
        else:
            txt = (
                f"Looked, found nothing: rainy days (>= 2 mm daytime precip) do not reliably change whether you run or "
                f"your daily step count (largest: {rlabel} {reff.diff:+.{rnd}f}{runit}, {fmt_ci(reff.ci, rnd, runit)}, "
                f"{n_text}, {fmt_q(reff.q)})."
            )
            findings.append(
                Finding(
                    id="wx_rain",
                    module="weather",
                    title="Rainy days (>= 2 mm): no reliable effect on runs or steps",
                    text=txt,
                    confidence="null",
                    effect=reff,
                    n_text=n_text,
                    q=reff.q,
                    direction="neutral",
                    actionable=False,
                    details=details_rain,
                )
            )

    # Finding 3a & 3b: Heat nights & cold snaps
    def _night_temp_finding(
        fid: str,
        title_base: str,
        season_label: str,
        cond_label: str,
        rows: list[tuple[str, str, str, bool, int, Effect, float, float]],
    ) -> Finding | None:
        if not rows:
            return None
        sig = [r for r in rows if _is_sig_eff(r[5])]
        pick = max(sig or rows, key=lambda r: abs(r[5].g or 0.0))
        _dcol, olabel, unit, good_hi, nd, eff, r_exp, r_ctl = pick
        n_text = f"n={eff.n_exp} vs {eff.n_ctl} clean home {season_label} nights"
        details = []
        for _dc, ol, un, _gh, nd_, ef, re_, rc_ in rows:
            fl = "*" if (ef.q is not None and ef.q < 0.10 and ef.ci_excludes_zero()) else " "
            details.append(
                f"{fl} {ol}: {ef.diff:+.{nd_}f}{un} [{ef.ci[0]:+.{nd_}f}, {ef.ci[1]:+.{nd_}f}] "
                f"raw {re_:.{nd_}f} vs {rc_:.{nd_}f}{un} n={ef.n_exp}/{ef.n_ctl} {fmt_q(ef.q)}"
            )
        if sig:
            dir_w = "higher" if eff.diff > 0 else "lower"
            txt = (
                f"On {cond_label}, your {olabel} that night is {abs(eff.diff):.{nd}f}{unit} {dir_w} ({eff.diff:+.{nd}f}{unit}) "
                f"relative to your 5-week baseline (raw averages {r_exp:.{nd}f} vs {r_ctl:.{nd}f}{unit}). "
                f"{n_text}; {fmt_ci(eff.ci, nd, unit)}; {fmt_q(eff.q)}. "
                f"Caveat: outdoor temperature is used as a proxy; bedroom AC/heating buffers indoor conditions."
            )
            return Finding(
                id=fid,
                module="weather",
                title=f"{title_base} -> {olabel}",
                text=txt,
                confidence=confidence(eff),
                effect=eff,
                n_text=n_text,
                q=eff.q,
                direction="good" if ((eff.diff > 0) == good_hi) else "bad",
                actionable=True,
                details=details,
            )
        txt = (
            f"Looked, found nothing: {cond_label} show no reliable effect on sleep or overnight recovery "
            f"(largest: {olabel} {eff.diff:+.{nd}f}{unit}, raw {r_exp:.{nd}f} vs {r_ctl:.{nd}f}{unit}, "
            f"{fmt_ci(eff.ci, nd, unit)}, {n_text}, {fmt_q(eff.q)}). "
            f"Caveat: indoor AC/heating likely buffers outdoor swings."
        )
        return Finding(
            id=fid,
            module="weather",
            title=f"{title_base}: no reliable sleep effect",
            text=txt,
            confidence="null",
            effect=eff,
            n_text=n_text,
            q=eff.q,
            direction="neutral",
            actionable=False,
            details=details,
        )

    if heat_thresh_f is not None:
        fh = _night_temp_finding(
            "wx_heat_nights",
            f"Hot summer nights (>= {heat_thresh_f:.0f} °F)",
            "summer",
            f"hot summer nights (May 15 - Sep 15, outdoor night temp >= {heat_thresh_f:.1f} °F, top quarter)",
            heat_tests,
        )
        if fh is not None:
            findings.append(fh)

    if cold_thresh_f is not None:
        fc = _night_temp_finding(
            "wx_cold_nights",
            f"Winter cold snaps (<= {cold_thresh_f:.0f} °F)",
            "winter",
            f"winter cold snaps (Dec-Feb, outdoor night temp <= {cold_thresh_f:.1f} °F, bottom quarter)",
            cold_tests,
        )
        if fc is not None:
            findings.append(fc)

    # ------------------------------------------------------------------ 4a. DST transitions
    dst_rows: list[dict[str, Any]] = []
    min_d = d["date"].min().date()
    max_d = d["date"].max().date()
    clean_idx = d[d["clean_home"].fillna(False).astype(bool)].set_index("date")
    for tdate, kind in _dst_transitions(range(min_d.year, max_d.year + 1)):
        if not (min_d <= tdate <= max_d):
            continue
        ts = pd.Timestamp(tdate)
        bef = clean_idx.loc[(clean_idx.index >= ts - pd.Timedelta(days=7)) & (clean_idx.index <= ts - pd.Timedelta(days=1))]
        aft = clean_idx.loc[(clean_idx.index >= ts) & (clean_idx.index <= ts + pd.Timedelta(days=6))]
        if len(bef) < 4 or len(aft) < 4:
            continue

        def _mdiff(col: str, mult: float = 1.0) -> float | None:
            if col not in bef or col not in aft:
                return None
            b_v = pd.to_numeric(bef[col], errors="coerce").dropna()
            a_v = pd.to_numeric(aft[col], errors="coerce").dropna()
            if len(b_v) < 3 or len(a_v) < 3:
                return None
            return round(float((a_v.mean() - b_v.mean()) * mult), 1)

        dst_rows.append(
            {
                "date": tdate.isoformat(),
                "kind": kind,
                "bed_shift_min": _mdiff("bed_h18", 60.0),
                "wake_shift_min": _mdiff("wake_h", 60.0),
                "in_bed_diff_h": _mdiff("in_bed_h", 1.0),
                "score_diff": _mdiff("score", 1.0),
            }
        )

    if dst_rows:
        dst_details = []
        summary_bits = []
        any_consistent_lead = False
        for kind, label in (("spring", "Spring forward"), ("fall", "Fall back")):
            sub = [r for r in dst_rows if r["kind"] == kind]
            if not sub:
                continue
            beds = [r["bed_shift_min"] for r in sub if r["bed_shift_min"] is not None]
            wakes = [r["wake_shift_min"] for r in sub if r["wake_shift_min"] is not None]
            inbs = [r["in_bed_diff_h"] for r in sub if r["in_bed_diff_h"] is not None]
            scos = [r["score_diff"] for r in sub if r["score_diff"] is not None]
            parts = []
            if beds:
                parts.append(f"bedtime {np.median(beds):+.0f} min (range {min(beds):+.0f}..{max(beds):+.0f})")
                if len(beds) >= 3 and (all(x > 0 for x in beds) or all(x < 0 for x in beds)):
                    any_consistent_lead = True
            if wakes:
                parts.append(f"wake {np.median(wakes):+.0f} min ({min(wakes):+.0f}..{max(wakes):+.0f})")
                if len(wakes) >= 3 and (all(x > 0 for x in wakes) or all(x < 0 for x in wakes)):
                    any_consistent_lead = True
            if inbs:
                parts.append(f"in-bed {np.median(inbs):+.2f} h ({min(inbs):+.2f}..{max(inbs):+.2f})")
            if scos:
                parts.append(f"score {np.median(scos):+.1f} pts ({min(scos):+.1f}..{max(scos):+.1f})")
                if len(scos) >= 3 and (all(x > 0 for x in scos) or all(x < 0 for x in scos)):
                    any_consistent_lead = True
            summary_bits.append(f"{label} (n={len(sub)}): " + "; ".join(parts))
            for r in sub:
                b_s = f"{r['bed_shift_min']:+.1f} min" if r["bed_shift_min"] is not None else "n/a"
                w_s = f"{r['wake_shift_min']:+.1f} min" if r["wake_shift_min"] is not None else "n/a"
                i_s = f"{r['in_bed_diff_h']:+.2f} h" if r["in_bed_diff_h"] is not None else "n/a"
                s_s = f"{r['score_diff']:+.1f} pts" if r["score_diff"] is not None else "n/a"
                dst_details.append(f"{r['date']} ({kind}): bed {b_s}, wake {w_s}, in-bed {i_s}, score {s_s}")
        findings.append(
            Finding(
                id="wx_dst",
                module="weather",
                title="Daylight Saving Time clock shifts (7 nights after vs before)",
                text=(
                    f"Across clean home DST transitions ({min_d.year}-{max_d.year}), median 7-night shifts are — "
                    + " | ".join(summary_bits)
                    + ". Small number of transitions, so treat as a lead at most."
                ),
                confidence="lead" if any_consistent_lead else "info",
                n_text=f"n={len(dst_rows)} clean home DST transitions",
                direction="neutral",
                actionable=False,
                details=dst_details,
            )
        )

    # ------------------------------------------------------------------ 4b. Daylight & season (descriptive info)
    if not clean_wx.empty and "wx_daylight_h" in clean_wx:
        # Align day D daylight to evening D bedtime (row D+1 bed_h18) on clean_home pairs
        d_wx = d[d["wx_daylight_h"].notna()].reset_index(drop=True)
        m_wx = d_wx["clean_home"].fillna(False).astype(bool)
        ok_bed = m_wx & m_wx.shift(-1, fill_value=False)
        sp_dl_bed = spearman_block(
            d_wx["wx_daylight_h"].where(ok_bed).values,
            pd.to_numeric(d_wx["bed_h18"], errors="coerce").shift(-1).where(ok_bed).values,
        ) if "bed_h18" in d_wx else None
        sp_dl_steps = spearman_block(
            d_wx["wx_daylight_h"].where(m_wx).values,
            pd.to_numeric(d_wx["day_steps"], errors="coerce").where(m_wx).values,
        ) if "day_steps" in d_wx else None

        if sp_dl_bed is not None or sp_dl_steps is not None:
            dl_parts = []
            dl_details = []
            if sp_dl_bed is not None:
                dl_parts.append(
                    f"daylight vs bedtime: Spearman rho={sp_dl_bed['rho']:+.2f} "
                    f"({fmt_ci(sp_dl_bed['ci'], 2)}, n={sp_dl_bed['n']})"
                )
                dl_details.append(f"Daylight hours vs evening bedtime (bed_h18): rho={sp_dl_bed['rho']:+.2f} {fmt_ci(sp_dl_bed['ci'], 2)} n={sp_dl_bed['n']}")
            if sp_dl_steps is not None:
                dl_parts.append(
                    f"daylight vs daily steps: Spearman rho={sp_dl_steps['rho']:+.2f} "
                    f"({fmt_ci(sp_dl_steps['ci'], 2)}, n={sp_dl_steps['n']})"
                )
                dl_details.append(f"Daylight hours vs daily steps: rho={sp_dl_steps['rho']:+.2f} {fmt_ci(sp_dl_steps['ci'], 2)} n={sp_dl_steps['n']}")
            findings.append(
                Finding(
                    id="wx_daylight",
                    module="weather",
                    title="Daylight length vs bedtime and daily steps (seasonal)",
                    text=(
                        "Descriptive seasonal profile on clean home days: "
                        + "; ".join(dl_parts)
                        + ". Caveat: daylight length is strongly collinear with temperature, season, and routine / season."
                    ),
                    confidence="info",
                    n_text=f"n={int(m_wx.sum())} clean home days",
                    direction="neutral",
                    actionable=False,
                    details=dl_details,
                )
            )

    # Clean dst rows for ctx contract (exact keys requested in spec)
    dst_ctx = [
        {
            "date": r["date"],
            "kind": r["kind"],
            "bed_shift_min": r["bed_shift_min"],
            "wake_shift_min": r["wake_shift_min"],
            "score_diff": r["score_diff"],
        }
        for r in dst_rows
    ]

    ctx: dict[str, Any] = {
        "temp_bins": temp_bins,
        "dew_bins": dew_bins,
        "runs": runs_ctx,
        "rain": {
            "precip_threshold_mm": 2.0,
            "run_prob": _eff_summary(eff_rain_run, "pct pts"),
            "day_steps": _eff_summary(eff_rain_steps, "steps"),
        },
        "heat": {
            "summer_threshold_f": round(heat_thresh_f, 1) if heat_thresh_f is not None else None,
            "summer_outcomes": {dc: _eff_summary(ef, un) for dc, _l, un, _gh, _nd, ef, _re, _rc in heat_tests},
            "winter_threshold_f": round(cold_thresh_f, 1) if cold_thresh_f is not None else None,
            "winter_outcomes": {dc: _eff_summary(ef, un) for dc, _l, un, _gh, _nd, ef, _re, _rc in cold_tests},
        },
        "dst": dst_ctx,
        "charts": {},
    }
    return findings, ctx

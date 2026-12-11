"""Module: weather impact on outdoor running economy, rain activity, and sleep (offline-capable)."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..findings import Finding, fmt_ci, fmt_q
from ..stats import Effect, bh_fdr, compare, confidence, spearman_block

SLEEP_OUTCOMES: list[tuple[str, str, str, str, bool, int]] = [
    ("score_dev", "score", "sleep score", " pts", True, 1),
    ("awake_min_dev", "awake_min", "awake time", " min", False, 0),
    ("hrv_dev", "hrv", "overnight HRV", " ms", True, 1),
    ("rhr_dev", "rhr", "resting HR", " bpm", False, 1),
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
        return "lead" if n >= 5 else "null"


def _compute_ef_dev_pct(runs: pd.DataFrame, window_days: int = 60, min_neighbors: int = 5) -> pd.Series:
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


def run(
    df: pd.DataFrame,
    wx_daily: pd.DataFrame | None = None,
    wx_hourly: pd.DataFrame | None = None,
    runs_analysed: pd.DataFrame | None = None,
) -> tuple[list[Finding], dict[str, Any]]:
    """Evaluate local weather effects from cached Open-Meteo tables or embedded wx_* columns."""
    if df is None or df.empty:
        return [], {}

    d = df.sort_values("date").reset_index(drop=True).copy()
    d["date"] = pd.to_datetime(d["date"])

    if wx_daily is not None and not wx_daily.empty and "date" in wx_daily.columns:
        wxd = wx_daily.copy()
        wxd["date"] = pd.to_datetime(wxd["date"])
        wx_cols = [c for c in wxd.columns if c != "date"]
        d = d.drop(columns=[c for c in wx_cols if c in d.columns])
        d = d.merge(wxd, on="date", how="left")

    if "wx_tmean_f" not in d.columns or d["wx_tmean_f"].notna().sum() < 20:
        return [], {}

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

    away_dates: set[dt.date] = set()
    if "away" in d.columns:
        away_dates = set(d.loc[d["away"] == 1, "date"].dt.date.tolist())

    sp_dew_ef: _SpearmanTest | None = None
    eff_dew60: Effect | None = None
    eff_temp75: Effect | None = None
    runs_ctx: list[dict[str, Any]] = []

    if runs_analysed is not None and not runs_analysed.empty:
        R = runs_analysed.copy()
        R["date"] = pd.to_datetime(R["date"], errors="coerce")
        rtype = R.get("type", pd.Series("", index=R.index)).fillna("").astype(str).str.lower()
        is_indoor = rtype.str.contains("treadmill|indoor|track", regex=True, na=False)
        hr_ok = R["hr_ok"].map(lambda v: v is True) if "hr_ok" in R else pd.Series(False, index=R.index)
        miles = pd.to_numeric(R["miles"], errors="coerce")
        ef = pd.to_numeric(R["ef"], errors="coerce")
        at_home = ~R["date"].dt.date.isin(away_dates)
        home_runs = R[at_home & (~is_indoor) & hr_ok & (miles >= 2.0) & ef.notna()].copy()

        if not home_runs.empty:
            home_runs = home_runs.sort_values("date").reset_index(drop=True)
            home_runs["ef_dev_pct"] = _compute_ef_dev_pct(home_runs, window_days=60, min_neighbors=5)

            # Attach weather from wx_hourly if available, else daily wx_tmean_f / wx_dew_mean_f
            if wx_hourly is not None and not wx_hourly.empty:
                wh = wx_hourly.dropna(subset=["time"]).sort_values("time")
                wh_map = wh.set_index("time")[["temp_f", "dew_f"]].resample("h").mean()
                home_runs["hour_key"] = pd.to_datetime(home_runs["start"], errors="coerce").dt.floor("h")
                home_runs = home_runs.merge(wh_map, left_on="hour_key", right_index=True, how="left")
            else:
                daily_wx = d[["date"] + [c for c in ("wx_tmean_f", "wx_dew_mean_f") if c in d.columns]].copy()
                daily_wx = daily_wx.rename(columns={"wx_tmean_f": "temp_f", "wx_dew_mean_f": "dew_f"})
                home_runs["date_norm"] = home_runs["date"].dt.normalize()
                home_runs = home_runs.merge(daily_wx, left_on="date_norm", right_on="date", how="left", suffixes=("", "_y"))
                home_runs = home_runs.drop(columns=[c for c in ("date_norm", "date_y") if c in home_runs.columns])

            ef_valid = home_runs[home_runs["ef_dev_pct"].notna() & home_runs["temp_f"].notna() & home_runs["dew_f"].notna()].copy()
            if len(ef_valid) >= 12:
                sp_dew_ef = _reg_sp(spearman_block(ef_valid["dew_f"].values, ef_valid["ef_dev_pct"].values))
                eff_dew60 = _reg_eff(compare(ef_valid["ef_dev_pct"].values, (ef_valid["dew_f"] >= 60.0).astype(float).values))
                eff_temp75 = _reg_eff(compare(ef_valid["ef_dev_pct"].values, (ef_valid["temp_f"] >= 75.0).astype(float).values))
                for _, r in ef_valid.iterrows():
                    runs_ctx.append({
                        "date": r["date"].strftime("%Y-%m-%d"),
                        "temp_f": round(float(r["temp_f"]), 1),
                        "dew_f": round(float(r["dew_f"]), 1),
                        "ef_dev_pct": round(float(r["ef_dev_pct"]), 2),
                    })

    # Rainy days
    clean_wx = d[d["clean_home"].fillna(False).astype(bool) & d["wx_tmean_f"].notna()].reset_index(drop=True)
    eff_rain_run: Effect | None = None
    if not clean_wx.empty and "wx_day_precip_mm" in clean_wx.columns and "run_n" in clean_wx.columns:
        rain_exp = (pd.to_numeric(clean_wx["wx_day_precip_mm"], errors="coerce") >= 2.0).astype(float).where(clean_wx["wx_day_precip_mm"].notna())
        ran_pct = (pd.to_numeric(clean_wx["run_n"], errors="coerce").fillna(0.0) > 0).astype(float) * 100.0
        eff_rain_run = _reg_eff(compare(ran_pct.values, rain_exp.values))

    # Summer heat nights
    clean_all = d[d["clean_home"].fillna(False).astype(bool)].reset_index(drop=True)
    m = clean_all["date"].dt.month
    summer = clean_all[m.isin([6, 7, 8])].reset_index(drop=True)
    heat_tests: list[tuple[str, str, str, bool, int, Effect]] = []
    if len(summer) >= 20 and "wx_night_temp_f" in summer.columns:
        nt = pd.to_numeric(summer["wx_night_temp_f"], errors="coerce").dropna()
        if len(nt) >= 20:
            q75 = float(nt.quantile(0.75))
            h_exp = (pd.to_numeric(summer["wx_night_temp_f"], errors="coerce") >= q75).astype(float).where(summer["wx_night_temp_f"].notna())
            for dcol, _rcol, label, unit, good_hi, nd in SLEEP_OUTCOMES:
                if dcol not in summer.columns:
                    continue
                eff = _reg_eff(compare(pd.to_numeric(summer[dcol], errors="coerce").values, h_exp.values))
                if eff is not None:
                    heat_tests.append((dcol, label, unit, good_hi, nd, eff))

    pvals = [item.p if isinstance(item, Effect) else item.res.get("p") for item in fdr_items]
    qs = bh_fdr(pvals)
    for item, q in zip(fdr_items, qs):
        item.q = q

    def _is_sig(eff: Effect | None) -> bool:
        return bool(eff is not None and eff.q is not None and eff.q < 0.10 and eff.ci_excludes_zero() and confidence(eff) != "null")

    findings: list[Finding] = []
    if eff_dew60 is not None:
        if _is_sig(eff_dew60):
            findings.append(
                Finding(
                    id="wx_run_dew",
                    module="weather",
                    title="Humid air (dew point >= 60\u00b0F) slows running economy",
                    text=(
                        f"On humid outdoor runs (dew point 60\u00b0F+), fitness-adjusted running economy shifts "
                        f"{eff_dew60.diff:+.1f}% ({fmt_ci(eff_dew60.ci, 1, '%')}, n={eff_dew60.n_exp} vs {eff_dew60.n_ctl}, {fmt_q(eff_dew60.q)})."
                    ),
                    confidence=confidence(eff_dew60),
                    effect=eff_dew60,
                    n_text=f"n={eff_dew60.n_exp} vs {eff_dew60.n_ctl} runs",
                    q=eff_dew60.q,
                    direction="bad" if eff_dew60.diff < 0 else "good",
                )
            )
        else:
            findings.append(
                Finding(
                    id="wx_run_dew",
                    module="weather",
                    title="Dew point and running economy: no reliable shift",
                    text=f"Looked, found nothing: dew point 60\u00b0F+ showed {eff_dew60.diff:+.1f}% EF ({fmt_q(eff_dew60.q)}).",
                    confidence="null",
                    effect=eff_dew60,
                    q=eff_dew60.q,
                )
            )

    if eff_temp75 is not None and _is_sig(eff_temp75):
        findings.append(
            Finding(
                id="wx_run_hot",
                module="weather",
                title="Hot runs (>= 75\u00b0F) reduce running economy",
                text=f"Above 75\u00b0F, fitness-adjusted running economy is {eff_temp75.diff:+.1f}% ({fmt_ci(eff_temp75.ci, 1, '%')}, {fmt_q(eff_temp75.q)}).",
                confidence=confidence(eff_temp75),
                effect=eff_temp75,
                n_text=f"n={eff_temp75.n_exp} vs {eff_temp75.n_ctl} runs",
                q=eff_temp75.q,
                direction="bad" if eff_temp75.diff < 0 else "good",
            )
        )

    if eff_rain_run is not None and _is_sig(eff_rain_run):
        findings.append(
            Finding(
                id="wx_rain",
                module="weather",
                title="Rainy days shift run probability",
                text=f"On rainy days (>= 2 mm daytime rain), run probability changes by {eff_rain_run.diff:+.1f} percentage points ({fmt_q(eff_rain_run.q)}).",
                confidence=confidence(eff_rain_run),
                effect=eff_rain_run,
                q=eff_rain_run.q,
                direction="bad" if eff_rain_run.diff < 0 else "good",
            )
        )

    heat_sig = [t for t in heat_tests if _is_sig(t[5])]
    if heat_sig:
        _dcol, label, unit, good_hi, nd, eff = max(heat_sig, key=lambda t: abs(t[5].g or 0.0))
        findings.append(
            Finding(
                id="wx_heat_sleep",
                module="weather",
                title=f"Warm summer nights shift {label}",
                text=f"On warmer summer nights (top quartile), {label} shifts {eff.diff:+.{nd}f}{unit} ({fmt_ci(eff.ci, nd, unit)}, {fmt_q(eff.q)}).",
                confidence=confidence(eff),
                effect=eff,
                q=eff.q,
                direction="good" if ((eff.diff > 0) == good_hi) else "bad",
            )
        )

    return findings, {"runs": runs_ctx}

"""In-memory normalized analysis table builder for Aura deep insight cards."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..context import approx_daylight_hours


def _infer_lat(activities: list[dict[str, Any]] | None, lat: float | None = None) -> float | None:
    if lat is not None:
        return float(lat)
    lats: list[float] = []
    for a in (activities or []):
        st = a.get("start_latlng")
        if isinstance(st, (list, tuple)) and len(st) >= 2 and st[0] is not None:
            try:
                lats.append(float(st[0]))
            except (TypeError, ValueError):
                pass
    if lats:
        return float(np.median(lats))
    return None


def build_analysis_tables(
    df: pd.DataFrame,
    activities: list[dict[str, Any]] | None = None,
    wx_daily: pd.DataFrame | None = None,
    wx_hourly: pd.DataFrame | None = None,
    cal_days: pd.DataFrame | None = None,
    lat: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build enriched daily_full and runs_full DataFrames directly from normalized multi-source inputs."""
    if df is None or df.empty:
        return pd.DataFrame(), pd.DataFrame()

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    if work.empty:
        return work, pd.DataFrame()

    if wx_daily is not None and not wx_daily.empty and "date" in wx_daily.columns:
        wxd = wx_daily.copy()
        wxd["date"] = pd.to_datetime(wxd["date"])
        if wx_hourly is not None and not wx_hourly.empty:
            h = wx_hourly["time"].dt.hour
            norm_d = wx_hourly["time"].dt.normalize()
            night_mask = (h >= 22) | (h <= 6)
            night_dates = norm_d.where(h <= 6, norm_d + pd.Timedelta(days=1))
            nh = wx_hourly.loc[night_mask].copy()
            nh["night_date"] = night_dates.loc[night_mask]
            night_agg = nh.groupby("night_date").agg(
                wx_night_dew_f=("dew_f", "mean"),
                wx_night_rh=("rh", "mean"),
                wx_night_app_f=("app_temp_f", "mean"),
                wx_night_tmin_f=("temp_f", "min"),
                wx_night_tmax_f=("temp_f", "max"),
                wx_night_precip_mm=("precip_mm", "sum"),
            ).reset_index().rename(columns={"night_date": "date"})
            wxd = wxd.merge(night_agg, on="date", how="left")
        drop_wx = [c for c in wxd.columns if c != "date" and c in work.columns]
        if drop_wx:
            work = work.drop(columns=drop_wx)
        work = work.merge(wxd, on="date", how="left")

    if cal_days is not None and not cal_days.empty and "date" in cal_days.columns:
        cal = cal_days.copy()
        cal["date"] = pd.to_datetime(cal["date"])
        drop_cal = [c for c in cal.columns if c != "date" and c in work.columns]
        if drop_cal:
            work = work.drop(columns=drop_cal)
        work = work.merge(cal, on="date", how="left")

    # Astronomical daylight fallback (offline, zero network) if wx_daylight_h missing
    if "wx_daylight_h" not in work.columns or work["wx_daylight_h"].notna().sum() < 30:
        inferred_lat = _infer_lat(activities, lat=lat)
        if inferred_lat is not None and abs(inferred_lat) >= 15.0:
            work["wx_daylight_h"] = approx_daylight_hours(work["date"], inferred_lat)

    work["year"] = work["date"].dt.year
    work["month"] = work["date"].dt.month
    work["doy"] = work["date"].dt.day_of_year
    work["dow_num"] = work["date"].dt.day_of_week  # 0=Mon..6=Sun

    for col in ("run_miles", "run_load", "cycling_min", "yoga_min"):
        if col not in work.columns:
            work[col] = 0.0
        else:
            work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0)

    if "run_miles_28d" not in work.columns:
        work["run_miles_28d"] = work["run_miles"].rolling(28, min_periods=1).sum()
    if "cycling_h_28d" not in work.columns:
        work["cycling_h_28d"] = (work["cycling_min"] / 60.0).rolling(28, min_periods=1).sum()
    if "day_bb_drained" not in work.columns and "day_bb_high" in work.columns and "day_bb_low" in work.columns:
        work["day_bb_drained"] = pd.to_numeric(work["day_bb_high"], errors="coerce") - pd.to_numeric(work["day_bb_low"], errors="coerce")

    if "clean_home" not in work.columns:
        work["clean_home"] = True
    if "away" not in work.columns:
        work["away"] = 0.0
    if "ev_exclude" not in work.columns:
        tags = work["ev_tags"].fillna("").astype(str) if "ev_tags" in work.columns else pd.Series("", index=work.index)
        work["ev_exclude"] = tags.str.contains("illness|festival|substance|aftermath", regex=True)

    clean_arr = work["clean_home"].fillna(False).astype(bool).values
    n = len(work)
    new_cols: dict[str, np.ndarray] = {}

    causal_cols = (
        "hrv", "rhr", "score", "sleep_stress", "sleep_avg_hr", "resp_avg",
        "in_bed_h", "asleep_h", "bed_h18", "rem_min", "deep_min", "awake_min",
        "bb_change", "readiness", "day_stress_avg", "day_bb_low", "day_bb_high", "day_steps",
    )
    for c in causal_cols:
        if c not in work.columns:
            continue
        vals = pd.to_numeric(work[c], errors="coerce").values.astype(float)
        if np.isnan(vals).all():
            continue
        med28 = np.full(n, np.nan)
        mad28 = np.full(n, np.nan)
        med28_gap2 = np.full(n, np.nan)
        for i in range(n):
            lo, hi = max(0, i - 35), i
            w_v, w_c = vals[lo:hi], clean_arr[lo:hi]
            cv = w_v[w_c & ~np.isnan(w_v)]
            if len(cv) >= 10:
                m = float(np.median(cv))
                med28[i] = m
                mad28[i] = float(1.4826 * np.median(np.abs(cv - m)))
            else:
                av = w_v[~np.isnan(w_v)]
                if len(av) >= 10:
                    m = float(np.median(av))
                    med28[i] = m
                    mad28[i] = float(1.4826 * np.median(np.abs(av - m)))

            lo2, hi2 = max(0, i - 47), max(0, i - 2)
            w_v2, w_c2 = vals[lo2:hi2], clean_arr[lo2:hi2]
            cv2 = w_v2[w_c2 & ~np.isnan(w_v2)]
            if len(cv2) >= 10:
                med28_gap2[i] = float(np.median(cv2))

        new_cols[f"{c}_cbase"] = med28
        new_cols[f"{c}_cmad"] = mad28
        new_cols[f"{c}_cdev"] = vals - med28
        new_cols[f"{c}_g2base"] = med28_gap2
        new_cols[f"{c}_g2dev"] = vals - med28_gap2

    centered_need = (
        "hrv", "rhr", "score", "sleep_stress", "in_bed_h", "asleep_h",
        "rem_min", "deep_min", "awake_min", "day_stress_avg", "day_bb_low",
        "day_bb_high", "day_steps", "readiness", "bed_h18", "wake_h",
    )
    for c in centered_need:
        dev_name = f"{c}_dev"
        if dev_name in work.columns and work[dev_name].notna().any():
            continue
        if c not in work.columns:
            continue
        vals = pd.to_numeric(work[c], errors="coerce").values.astype(float)
        if np.isnan(vals).all():
            continue
        cmed = np.full(n, np.nan)
        for i in range(n):
            lo, hi = max(0, i - 17), min(n, i + 18)
            w_v = vals[lo:hi]
            w_c = clean_arr[lo:hi].copy()
            mask = w_c & ~np.isnan(w_v)
            mask[i - lo] = False
            cv = w_v[mask]
            if len(cv) >= 10:
                cmed[i] = float(np.median(cv))
        new_cols[dev_name] = vals - cmed

    if new_cols:
        work = pd.concat([work, pd.DataFrame(new_cols, index=work.index)], axis=1)

    # Build enriched runs table
    runs_raw = [a for a in (activities or []) if a.get("is_run")]
    if not runs_raw:
        return work, pd.DataFrame()

    from ..modules.runfit import analyse_run

    R = pd.DataFrame([analyse_run(r) for r in runs_raw])
    R["date"] = pd.to_datetime(R["date"], errors="coerce")
    R = R.dropna(subset=["date"]).copy()
    if R.empty:
        return work, R

    R["start_dt"] = pd.to_datetime(R.get("start"), errors="coerce")
    R["start_h"] = R["start_dt"].dt.hour + R["start_dt"].dt.minute / 60.0
    R["hour_key"] = R["start_dt"].dt.floor("h")
    type_s = R.get("type", pd.Series("", index=R.index)).fillna("").astype(str).str.lower()
    R["is_outdoor"] = (~type_s.str.contains("treadmill|indoor|trail|track", regex=True, na=False)) & (pd.to_numeric(R["miles"], errors="coerce") >= 2.0)

    if wx_hourly is not None and not wx_hourly.empty:
        wh = wx_hourly.rename(columns={
            "time": "hour_key",
            "temp_f": "run_wx_temp_f",
            "rh": "run_wx_rh",
            "dew_f": "run_wx_dew_f",
            "app_temp_f": "run_wx_app_f",
            "precip_mm": "run_wx_precip_mm",
        })
        R = R.merge(wh, on="hour_key", how="left")
    else:
        # Check if runs already carry wx fields or fall back to daily weather columns
        if "wx_temp_f" in R.columns and "run_wx_temp_f" not in R.columns:
            R["run_wx_temp_f"] = pd.to_numeric(R["wx_temp_f"], errors="coerce")
        if "wx_dew_f" in R.columns and "run_wx_dew_f" not in R.columns:
            R["run_wx_dew_f"] = pd.to_numeric(R["wx_dew_f"], errors="coerce")
        if "run_wx_temp_f" not in R.columns and "wx_tmean_f" in work.columns:
            dw = work[["date"] + [c for c in ("wx_tmean_f", "wx_dew_mean_f") if c in work.columns]].rename(
                columns={"wx_tmean_f": "run_wx_temp_f", "wx_dew_mean_f": "run_wx_dew_f"}
            )
            R = R.merge(dw, on="date", how="left")

    df_idx = work.set_index("date")
    morning_cols = [
        "hrv", "hrv_dev", "hrv_cdev", "rhr", "rhr_dev", "rhr_cdev",
        "score", "score_dev", "in_bed_h", "bed_h18", "rem_min", "deep_min", "awake_min",
        "sleep_stress", "sleep_stress_dev", "sleep_avg_hr", "bb_change", "readiness",
        "clean_home", "away", "ev_tags", "ev_exclude", "day_bb_wake",
    ]
    m_df = df_idx[[c for c in morning_cols if c in df_idx.columns]].copy()
    m_df.columns = [f"morn_{c}" for c in m_df.columns]
    R = R.merge(m_df, left_on="date", right_index=True, how="left")

    pre_load = pd.DataFrame(index=df_idx.index)
    pre_load["pre_miles_3d"] = df_idx["run_miles"].shift(1).rolling(3, min_periods=1).sum()
    pre_load["pre_miles_7d"] = df_idx["run_miles"].shift(1).rolling(7, min_periods=1).sum()
    pre_load["pre_miles_28d"] = df_idx["run_miles"].shift(1).rolling(28, min_periods=1).sum()

    is_run = (df_idx["run_miles"].fillna(0) > 0).values
    days_since = np.full(len(df_idx), np.nan)
    last_i = None
    for i in range(len(df_idx)):
        if last_i is not None:
            days_since[i] = i - last_i
        if is_run[i]:
            last_i = i
    pre_load["days_since_run"] = days_since
    R = R.merge(pre_load, left_on="date", right_index=True, how="left")

    R = R.sort_values("date").reset_index(drop=True)
    rel_mask = (R["is_outdoor"] == True) & (R["hr_ok"] == True) & R["ef"].notna()  # noqa: E712
    ef_rel = np.full(len(R), np.nan)
    p150_rel = np.full(len(R), np.nan)
    dates_ns = R["date"].values.astype("datetime64[D]").astype(int)
    ef_vals = pd.to_numeric(R["ef"], errors="coerce").values.astype(float)
    p150_vals = pd.to_numeric(R["pace150"], errors="coerce").values.astype(float) if "pace150" in R.columns else np.full(len(R), np.nan)

    for i in range(len(R)):
        if not rel_mask.iloc[i]:
            continue
        dt_diff = np.abs(dates_ns - dates_ns[i])
        nbrs = rel_mask.values & (dt_diff <= 60) & (np.arange(len(R)) != i)
        if nbrs.sum() >= 4:
            med_ef = float(np.nanmedian(ef_vals[nbrs]))
            if med_ef > 0:
                ef_rel[i] = 100.0 * (ef_vals[i] / med_ef - 1.0)
        nbrs_p = nbrs & ~np.isnan(p150_vals)
        if nbrs_p.sum() >= 4 and not np.isnan(p150_vals[i]):
            p150_rel[i] = (p150_vals[i] - float(np.nanmedian(p150_vals[nbrs_p]))) * 60.0

    R["ef_pct_vs_60d"] = ef_rel
    R["pace150_sec_vs_60d"] = p150_rel
    return work, R

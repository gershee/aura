"""Build normalized analysis tables for Aura deep insight cards.

Reads from call-time ``config.DATA`` and offline ``aura.context`` caches, writing:
  - ``config.WORK / "insights" / "cache" / "daily_full.csv"``
  - ``config.WORK / "insights" / "cache" / "runs_full.csv"``

Gracefully degrades when weather, calendar (.ics), or runs are absent.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config, context
from ..modules.runfit import analyse_run


def _default_cache_dir() -> Path:
    return config.WORK / "insights" / "cache"


def _write_csv_private(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    os.chmod(path, 0o600)


def build_daily(
    data_dir: Path | None = None,
    cache_dir: Path | None = None,
    write: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build enriched daily table with weather, .ics calendar classes, and causal baselines."""
    ddir = Path(data_dir) if data_dir is not None else config.DATA
    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()

    tagged_path = ddir / "daily_tagged.csv"
    if not tagged_path.is_file():
        raise FileNotFoundError(f"Missing daily_tagged.csv at {tagged_path}")

    df = pd.read_csv(tagged_path, parse_dates=["date"], low_memory=False)
    df = df.sort_values("date").reset_index(drop=True)
    if df.empty:
        return df, pd.DataFrame()

    d0, d1 = df["date"].min(), df["date"].max()

    # Weather (offline cache only)
    try:
        wx_d, wx_h = context.load_weather(d0, d1, refresh=False)
    except Exception:  # noqa: BLE001
        wx_d, wx_h = pd.DataFrame(), pd.DataFrame()

    if wx_d is not None and not wx_d.empty:
        if wx_h is not None and not wx_h.empty:
            h = wx_h["time"].dt.hour
            norm_d = wx_h["time"].dt.normalize()
            night_mask = (h >= 22) | (h <= 6)
            night_dates = norm_d.where(h <= 6, norm_d + pd.Timedelta(days=1))
            nh = wx_h.loc[night_mask].copy()
            nh["night_date"] = night_dates.loc[night_mask]
            night_agg = (
                nh.groupby("night_date")
                .agg(
                    wx_night_dew_f=("dew_f", "mean"),
                    wx_night_rh=("rh", "mean"),
                    wx_night_app_f=("app_temp_f", "mean"),
                    wx_night_tmin_f=("temp_f", "min"),
                    wx_night_tmax_f=("temp_f", "max"),
                    wx_night_precip_mm=("precip_mm", "sum"),
                )
                .reset_index()
                .rename(columns={"night_date": "date"})
            )

            eve_mask = (h >= 18) & (h <= 22)
            eh = wx_h.loc[eve_mask].copy()
            eh["date"] = norm_d.loc[eve_mask]
            eve_agg = eh.groupby("date").agg(
                wx_eve_temp_f=("temp_f", "mean"),
                wx_eve_dew_f=("dew_f", "mean"),
                wx_eve_precip_mm=("precip_mm", "sum"),
            ).reset_index()

            wx_d = wx_d.merge(night_agg, on="date", how="left").merge(eve_agg, on="date", how="left")

        drop_wx = [c for c in wx_d.columns if c != "date" and c in df.columns]
        if drop_wx:
            df = df.drop(columns=drop_wx)
        df = df.merge(wx_d, on="date", how="left")
    else:
        wx_h = pd.DataFrame()

    # Calendar (.ics via aura.context, generic classes only)
    try:
        cal = context.load_calendar_days(d0, d1, refresh=False)
    except Exception:  # noqa: BLE001
        cal = pd.DataFrame()

    if cal is not None and not cal.empty:
        cal = cal.copy()
        cal["date"] = pd.to_datetime(cal["date"])
        drop_cal = [c for c in cal.columns if c != "date" and c in df.columns]
        if drop_cal:
            df = df.drop(columns=drop_cal)
        df = df.merge(cal, on="date", how="left")

    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["doy"] = df["date"].dt.day_of_year
    df["dow_num"] = df["date"].dt.day_of_week  # 0=Mon..6=Sun

    if "run_miles" not in df.columns:
        df["run_miles"] = 0.0
    if "run_load" not in df.columns:
        df["run_load"] = 0.0
    if "run_miles_28d" not in df.columns:
        df["run_miles_28d"] = df["run_miles"].fillna(0.0).rolling(28, min_periods=1).sum()

    clean_arr = df["clean_home"].fillna(False).astype(bool).values if "clean_home" in df.columns else np.ones(len(df), dtype=bool)
    n = len(df)
    new_cols: dict[str, np.ndarray] = {}

    causal_cols = [
        "hrv", "rhr", "score", "sleep_stress", "sleep_avg_hr", "resp_avg",
        "in_bed_h", "bed_h18", "rem_min", "deep_min", "awake_min", "bb_change",
        "readiness", "day_stress_avg", "day_bb_low", "day_bb_high", "day_steps",
    ]
    for c in causal_cols:
        if c not in df.columns:
            continue
        vals = pd.to_numeric(df[c], errors="coerce").values.astype(float)
        med28 = np.full(n, np.nan)
        mad28 = np.full(n, np.nan)
        med28_gap2 = np.full(n, np.nan)
        for i in range(n):
            lo = max(0, i - 35)
            hi = i
            w_v = vals[lo:hi]
            w_c = clean_arr[lo:hi]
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

            lo2 = max(0, i - 47)
            hi2 = max(0, i - 2)
            w_v2 = vals[lo2:hi2]
            w_c2 = clean_arr[lo2:hi2]
            cv2 = w_v2[w_c2 & ~np.isnan(w_v2)]
            if len(cv2) >= 10:
                med28_gap2[i] = float(np.median(cv2))

        new_cols[f"{c}_cbase"] = med28
        new_cols[f"{c}_cmad"] = mad28
        new_cols[f"{c}_cdev"] = vals - med28
        new_cols[f"{c}_g2base"] = med28_gap2
        new_cols[f"{c}_g2dev"] = vals - med28_gap2

    for c in ("day_stress_avg", "day_bb_low", "day_bb_high", "day_steps", "readiness", "bed_h18", "wake_h"):
        if c not in df.columns:
            continue
        vals = pd.to_numeric(df[c], errors="coerce").values.astype(float)
        cmed = np.full(n, np.nan)
        for i in range(n):
            lo = max(0, i - 17)
            hi = min(n, i + 18)
            w_v = vals[lo:hi]
            w_c = clean_arr[lo:hi].copy()
            idx_self = i - lo
            mask = w_c & ~np.isnan(w_v)
            mask[idx_self] = False
            cv = w_v[mask]
            if len(cv) >= 10:
                cmed[i] = float(np.median(cv))
        new_cols[f"{c}_dev"] = vals - cmed

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    if write:
        _write_csv_private(df, cdir / "daily_full.csv")
    return df, wx_h


def build_runs(
    df: pd.DataFrame,
    wx_h: pd.DataFrame | None = None,
    data_dir: Path | None = None,
    cache_dir: Path | None = None,
    write: bool = True,
) -> pd.DataFrame:
    """Build enriched per-run table with HR reliability, EF, pace@150, weather, and prior load."""
    ddir = Path(data_dir) if data_dir is not None else config.DATA
    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()

    runs_path = ddir / "runs.json"
    if not runs_path.is_file():
        empty = pd.DataFrame()
        if write:
            _write_csv_private(empty, cdir / "runs_full.csv")
        return empty

    runs = json.loads(runs_path.read_text(encoding="utf-8"))
    if not runs:
        empty = pd.DataFrame()
        if write:
            _write_csv_private(empty, cdir / "runs_full.csv")
        return empty

    rows = [analyse_run(r) for r in runs]
    R = pd.DataFrame(rows)
    R["date"] = pd.to_datetime(R["date"])
    R["start_dt"] = pd.to_datetime(R["start"], errors="coerce")
    R["start_h"] = R["start_dt"].dt.hour + R["start_dt"].dt.minute / 60.0
    R["hour_key"] = R["start_dt"].dt.floor("h")
    R["is_outdoor"] = (~R["type"].astype(str).str.contains("treadmill|indoor|trail|track", regex=True, na=False)) & (R["miles"] >= 2.0)

    if wx_h is not None and not wx_h.empty:
        wh = wx_h.rename(
            columns={
                "time": "hour_key",
                "temp_f": "run_wx_temp_f",
                "rh": "run_wx_rh",
                "dew_f": "run_wx_dew_f",
                "app_temp_f": "run_wx_app_f",
                "precip_mm": "run_wx_precip_mm",
            }
        )
        R = R.merge(wh, on="hour_key", how="left")

    df_idx = df.set_index("date")
    morning_cols = [
        "hrv", "hrv_dev", "hrv_cdev", "rhr", "rhr_dev", "rhr_cdev",
        "score", "score_dev", "in_bed_h", "bed_h18", "rem_min", "deep_min", "awake_min",
        "sleep_stress", "sleep_stress_dev", "sleep_avg_hr", "bb_change", "readiness",
        "clean_home", "away", "ev_tags", "ev_exclude", "day_bb_wake",
    ]
    m_df = df_idx[[c for c in morning_cols if c in df_idx.columns]].copy()
    m_df.columns = [f"morn_{c}" for c in m_df.columns]
    R = R.merge(m_df, left_on="date", right_index=True, how="left")

    prev_cols = [
        "day_stress_avg", "day_stress_avg_dev", "day_steps", "day_bb_low",
        "run_miles", "run_load", "in_bed_h", "bed_h18", "score", "hrv", "hrv_dev", "rhr", "rhr_dev",
        "sleep_stress", "cal_late", "cal_evening", "cal_busy_h", "cal_social", "cal_work", "cal_build",
    ]
    avail_prev = [c for c in prev_cols if c in df_idx.columns]
    if avail_prev:
        for lag in (1, 2, 3):
            shifted = df_idx[avail_prev].shift(lag)
            shifted.columns = [f"d{lag}_{c}" for c in shifted.columns]
            R = R.merge(shifted, left_on="date", right_index=True, how="left")

    pre_load = pd.DataFrame(index=df_idx.index)
    pre_load["pre_miles_3d"] = df_idx["run_miles"].shift(1).rolling(3, min_periods=1).sum()
    pre_load["pre_miles_7d"] = df_idx["run_miles"].shift(1).rolling(7, min_periods=1).sum()
    pre_load["pre_miles_28d"] = df_idx["run_miles"].shift(1).rolling(28, min_periods=1).sum()
    pre_load["pre_load_3d"] = df_idx["run_load"].shift(1).rolling(3, min_periods=1).sum()
    pre_load["pre_load_7d"] = df_idx["run_load"].shift(1).rolling(7, min_periods=1).sum()
    if "day_steps" in df_idx.columns:
        pre_load["pre_steps_3d_mean"] = df_idx["day_steps"].shift(1).rolling(3, min_periods=1).mean()
    if "day_stress_avg" in df_idx.columns:
        pre_load["pre_stress_3d_mean"] = df_idx["day_stress_avg"].shift(1).rolling(3, min_periods=1).mean()
    if "in_bed_h" in df_idx.columns:
        pre_load["pre_sleep_3d_mean"] = df_idx["in_bed_h"].shift(1).rolling(3, min_periods=1).mean()
    if "score" in df_idx.columns:
        pre_load["pre_score_3d_mean"] = df_idx["score"].shift(1).rolling(3, min_periods=1).mean()
    if "hrv_cdev" in df_idx.columns:
        pre_load["pre_hrv_3d_dev"] = df_idx["hrv_cdev"].shift(1).rolling(3, min_periods=1).mean()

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
    ef_vals = R["ef"].values.astype(float)
    p150_vals = R["pace150"].values.astype(float) if "pace150" in R.columns else np.full(len(R), np.nan)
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

    if write:
        _write_csv_private(R, cdir / "runs_full.csv")
    return R

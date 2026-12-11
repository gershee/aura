"""Multi-source normalization into the canonical wake-date daily table."""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import data_dir, ensure_private_dir
from .schema import DEV_COLS
from .sources import SourceResult

SOURCE_PRIORITY: tuple[str, ...] = ("garmin", "apple_health", "health_connect", "strava", "demo")


def centered_baseline(vals: Any, half: int = 17, gap: int = 3, min_n: int = 10) -> np.ndarray:
    """Median of vals[t-half..t-gap-1] U vals[t+gap+1..t+half]; NaN where fewer than min_n values."""
    v = np.asarray(vals, dtype=float)
    n = len(v)
    out = np.full(n, np.nan)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        idx = np.r_[lo : max(lo, i - gap), min(hi, i + gap + 1) : hi]
        if len(idx) == 0:
            continue
        b = v[idx]
        b = b[~np.isnan(b)]
        if len(b) >= min_n:
            out[i] = np.median(b)
    return out


def infer_home_tz_offset(tz_series: pd.Series, configured: float | None = None) -> float | None:
    if configured is not None:
        return float(configured)
    valid = pd.to_numeric(tz_series, errors="coerce").dropna()
    if valid.empty:
        return None
    # Round to nearest hour to combine standard/DST cleanly, pick modal offset
    rounded = valid.round(0)
    return float(rounded.mode().iloc[0])


def _dedupe_activities(activities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate overlapping activities across sources (same day, start within 5 min, distance within 10%)."""
    prio = {name: idx for idx, name in enumerate(SOURCE_PRIORITY)}
    ordered = sorted(
        activities,
        key=lambda a: (prio.get(str(a.get("source", "")), 99), str(a.get("start") or a.get("date") or "")),
    )
    kept: list[dict[str, Any]] = []
    for act in ordered:
        start_s = str(act.get("start") or "")
        miles = float(act.get("miles") or 0.0)
        dup = False
        try:
            t1 = dt.datetime.fromisoformat(start_s[:19]) if len(start_s) >= 16 else None
        except ValueError:
            t1 = None
        for existing in kept:
            if existing.get("date") != act.get("date"):
                continue
            es = str(existing.get("start") or "")
            try:
                t2 = dt.datetime.fromisoformat(es[:19]) if len(es) >= 16 else None
            except ValueError:
                t2 = None
            close_time = (t1 is not None and t2 is not None and abs((t1 - t2).total_seconds()) <= 300)
            em = float(existing.get("miles") or 0.0)
            close_dist = abs(miles - em) <= max(0.15, 0.10 * max(miles, em))
            if close_time and close_dist:
                # Backfill GPS / stream fields from lower-priority duplicate if missing on kept record
                for field in ("polyline", "start_latlng", "track_stream", "hr_stream"):
                    if not existing.get(field) and act.get(field):
                        existing[field] = act[field]
                if not existing.get("has_hr_stream") and act.get("has_hr_stream"):
                    existing["has_hr_stream"] = True
                dup = True
                break
        if not dup:
            kept.append(act)
    kept.sort(key=lambda a: str(a.get("start") or a.get("date") or ""))
    return kept


def merge_sources(
    results: list[SourceResult],
    home_tz_offset: float | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Merge multiple SourceResult objects into a canonical daily table, nights_detail, and activities."""
    prio = {name: idx for idx, name in enumerate(SOURCE_PRIORITY)}
    non_empty = [r for r in results if r.daily is not None and not r.daily.empty]
    if not non_empty:
        return pd.DataFrame(), {}, []

    ordered = sorted(non_empty, key=lambda r: prio.get(r.source, 99))

    merged_df: pd.DataFrame | None = None
    for res in ordered:
        part = res.daily.copy()
        part["date"] = pd.to_datetime(part["date"]).dt.strftime("%Y-%m-%d")
        part = part.drop_duplicates(subset=["date"]).set_index("date")
        if merged_df is None:
            merged_df = part
        else:
            merged_df = merged_df.combine_first(part)

    assert merged_df is not None
    df = merged_df.reset_index()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Reindex to continuous daily calendar so lag shifts match exact calendar nights
    full_idx = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df = df.set_index("date").reindex(full_idx).rename_axis("date").reset_index()

    df["dow"] = df["date"].dt.day_name().str[:3]
    df["month"] = df["date"].dt.month
    df["season"] = df["month"].map(
        lambda m: "winter" if m in (12, 1, 2) else "spring" if m in (3, 4, 5) else "summer" if m in (6, 7, 8) else "fall"
    )

    for col in (
        "run_miles",
        "run_load",
        "load_total",
        "run_n",
        "run_min",
        "run_evening",
        "n_activities",
        "cycling_min",
        "yoga_min",
        "other_min",
    ):
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # Merge nights_detail & activities by source priority early so activity durations backfill daily columns
    merged_details: dict[str, dict[str, Any]] = {}
    all_acts: list[dict[str, Any]] = []
    for res in reversed(ordered):
        merged_details.update(res.nights_detail)
        all_acts.extend(res.activities)
    kept_acts = _dedupe_activities(all_acts)

    if kept_acts:
        cyc_by_date: dict[str, float] = {}
        yoga_by_date: dict[str, float] = {}
        for act in kept_acts:
            d_str = str(act.get("date") or "")[:10]
            if not d_str:
                continue
            mins = float(act.get("min") or 0.0)
            if mins <= 0.0:
                continue
            kind_txt = f"{act.get('type') or ''} {act.get('name') or ''}".lower()
            if any(tok in kind_txt for tok in ("cycl", "ride", "bik", "spin")):
                cyc_by_date[d_str] = cyc_by_date.get(d_str, 0.0) + mins
            elif "yoga" in kind_txt:
                yoga_by_date[d_str] = yoga_by_date.get(d_str, 0.0) + mins
        if cyc_by_date or yoga_by_date:
            d_iso = df["date"].dt.strftime("%Y-%m-%d")
            if cyc_by_date:
                mapped_c = d_iso.map(cyc_by_date).fillna(0.0)
                df["cycling_min"] = np.where(df["cycling_min"] > 0.0, df["cycling_min"], mapped_c)
            if yoga_by_date:
                mapped_y = d_iso.map(yoga_by_date).fillna(0.0)
                df["yoga_min"] = np.where(df["yoga_min"] > 0.0, df["yoga_min"], mapped_y)

    df["run_miles_7d"] = df["run_miles"].rolling(7, min_periods=1).sum()
    df["run_miles_28d"] = df["run_miles"].rolling(28, min_periods=1).sum()
    df["cycling_h_28d"] = (df["cycling_min"] / 60.0).rolling(28, min_periods=1).sum()
    df["load_7d"] = df["load_total"].rolling(7, min_periods=1).sum()
    df["load_28d"] = df["load_total"].rolling(28, min_periods=1).sum()
    df["acwr"] = df["load_7d"] / (df["load_28d"] / 4.0).replace(0, np.nan)

    if "day_bb_high" in df.columns and "day_bb_low" in df.columns:
        df["day_bb_high"] = pd.to_numeric(df["day_bb_high"], errors="coerce")
        df["day_bb_low"] = pd.to_numeric(df["day_bb_low"], errors="coerce")
        df["day_bb_drained"] = df["day_bb_high"] - df["day_bb_low"]

    if "day_steps" in df.columns:
        df["day_steps"] = pd.to_numeric(df["day_steps"], errors="coerce")
        df["steps_7d_mean"] = df["day_steps"].rolling(7, min_periods=3).mean()

    if "bed_h18" in df.columns:
        df["bed_h18"] = pd.to_numeric(df["bed_h18"], errors="coerce")
        df["late_bed"] = (df["bed_h18"] >= 6.0).astype(float)
        df.loc[df["bed_h18"].isna(), "late_bed"] = np.nan
        df["very_late_bed"] = (df["bed_h18"] >= 7.5).astype(float)
        df.loc[df["bed_h18"].isna(), "very_late_bed"] = np.nan

    # Dynamic home timezone detection (accounts for +/- 1h DST automatically)
    if "tz_offset_h" in df.columns:
        df["tz_offset_h"] = pd.to_numeric(df["tz_offset_h"], errors="coerce")
        home_off = infer_home_tz_offset(df["tz_offset_h"], home_tz_offset)
        if home_off is not None:
            df["away"] = df["tz_offset_h"].map(
                lambda o: np.nan if pd.isna(o) else float(abs(float(o) - home_off) > 1.25)
            )
        else:
            df["away"] = 0.0
    else:
        df["away"] = 0.0

    if "ev_tags" not in df.columns:
        df["ev_tags"] = ""
    else:
        df["ev_tags"] = df["ev_tags"].fillna("")

    if "sleep_present" not in df.columns:
        df["sleep_present"] = 0.0
    else:
        df["sleep_present"] = pd.to_numeric(df["sleep_present"], errors="coerce").fillna(0.0)

    df["clean_home"] = (df["away"].fillna(0.0) == 0.0) & (df["ev_tags"].astype(str).str.strip() == "")

    for col in DEV_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col + "_dev"] = df[col] - centered_baseline(df[col].to_numpy(dtype=float))

    return df, merged_details, kept_acts


def save_normalized(
    df: pd.DataFrame,
    nights_detail: dict[str, dict[str, Any]],
    activities: list[dict[str, Any]],
    base_dir: Path | None = None,
) -> Path:
    d_dir = ensure_private_dir(data_dir(base_dir))
    csv_path = d_dir / "daily.csv"
    det_path = d_dir / "nights_detail.json"
    act_path = d_dir / "activities.json"

    df.to_csv(csv_path, index=False)
    det_path.write_text(json.dumps(nights_detail), encoding="utf-8")
    act_path.write_text(json.dumps(activities, default=str), encoding="utf-8")
    for p in (csv_path, det_path, act_path):
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass
    return csv_path


def load_normalized(base_dir: Path | None = None) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], list[dict[str, Any]]]:
    d_dir = data_dir(base_dir)
    csv_path = d_dir / "daily.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"No normalized daily table at {csv_path}. Run 'aura pull' or 'aura demo'.")
    df = pd.read_csv(csv_path, parse_dates=["date"])
    det_path = d_dir / "nights_detail.json"
    act_path = d_dir / "activities.json"
    details = json.loads(det_path.read_text(encoding="utf-8")) if det_path.exists() else {}
    acts = json.loads(act_path.read_text(encoding="utf-8")) if act_path.exists() else []
    return df, details, acts


def coverage_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    g = df.groupby(df["date"].dt.year)
    return pd.DataFrame({
        "days": g.size(),
        "sleep_nights": g["sleep_present"].apply(lambda s: int((s == 1).sum())) if "sleep_present" in df else 0,
        "hrv_nights": g["hrv"].count() if "hrv" in df else 0,
        "rhr_days": g["rhr"].count() if "rhr" in df else 0,
        "steps_days": g["day_steps"].count() if "day_steps" in df else 0,
        "run_days": g["run_n"].apply(lambda s: int((s > 0).sum())) if "run_n" in df else 0,
        "away_nights": g["away"].apply(lambda s: int((s == 1).sum())) if "away" in df else 0,
    })

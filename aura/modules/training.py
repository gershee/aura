"""Module: training insights (look-back analysis) + personalized coaching game plan.

Analyses the trailing `lookback_weeks` (default 26) against all-history context:
  1. Volume & consistency (Mon-Sun weeks, boom-bust volatility, streaks, gaps)
  2. Long runs (>= 8.0 mi frequency, weekday split, weekly share)
  3. Intensity distribution (Garmin HR time-in-zone 80/20 + truly easy share, pace cross-check)
  4. Running economy (pace at HR 145-155 & EF trend, heat-adjusted, season-matched, best 12w)
  5. Aerobic decoupling / HR drift on >= 40 min runs (raw + humidity-adjusted)
  6. Cadence (monthly median + pace-adjusted residual trend)
  7. Next-night recovery response by run size (clean-home nights, block bootstrap + BH FDR)
  8. Load spikes (weekly ACWR > 1.3) and run-free gaps >= 7 days (cause attribution & precursors)
  9. Best historical 8-week EF-gain blocks vs other windows & current 8 weeks
 10. Garmin VO2max monthly trajectory (last value per month)
 11. Plain-English verdict + verifiable headline numbers
 12. Ranked top insights + coaching game plan (via lazy import of aura.trainplan)
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

from .. import config, ics
from ..findings import Finding, fmt_ci, fmt_q
from ..stats import bh_fdr, compare, confidence

DEFAULT_ZONE_LOW_BPM = [96, 115, 128, 149, 167]
OPTICAL_HR_CAVEAT = (
    "Caveat: wrist optical HR can misread in cold air or with loose watch fit; "
    "runs failing automated HR reliability checks are excluded from primary HR-based numbers."
)
CAUSE_TAG_SET = {"illness", "travel", "festival", "alcohol", "substance", "aftermath", "illness_like"}


# ------------------------------------------------------------------ generic helpers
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


def _clean_float(val: Any, nd: int = 2) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, nd)


def _pace_str(p: float | None) -> str:
    if p is None or (isinstance(p, float) and (math.isnan(p) or math.isinf(p))):
        return "n/a"
    total_sec = int(round(float(p) * 60.0))
    return f"{total_sec // 60}:{total_sec % 60:02d}/mi"


def _pace_range_str(val_min: float, lo_delta_s: float, hi_delta_s: float) -> str:
    s0 = max(240, int(round(val_min * 60.0 + lo_delta_s)))
    s1 = max(s0 + 5, int(round(val_min * 60.0 + hi_delta_s)))
    return f"{s0 // 60}:{s0 % 60:02d}-{s1 // 60}:{s1 % 60:02d}/mi"


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas/date objects to plain JSON-serializable Python types."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (pd.Timestamp, dt.datetime, dt.date)):
        return obj.date().isoformat() if isinstance(obj, (pd.Timestamp, dt.datetime)) else obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _find_finding(findings: list[Finding] | None, fid: str) -> Finding | None:
    if not findings:
        return None
    for f in findings:
        if getattr(f, "id", None) == fid:
            return f
    return None


def _load_runs(runs_json: Any, runs_analysed: pd.DataFrame | None, today: dt.date) -> pd.DataFrame:
    """Load runs from runs.json (or provided runs_json), filter <= today, join hr_ok/ef/pace150/decoupling."""
    if runs_json is None:
        raw_runs = json.loads((config.DATA / "runs.json").read_text(encoding="utf-8"))
    elif isinstance(runs_json, (str, Path)):
        raw_runs = json.loads(Path(runs_json).read_text(encoding="utf-8"))
    elif isinstance(runs_json, list):
        raw_runs = runs_json
    else:
        raw_runs = list(runs_json)

    if not raw_runs:
        return pd.DataFrame()

    rdf = pd.DataFrame(raw_runs)
    rdf["date_obj"] = rdf["date"].map(_as_date)
    rdf = rdf[rdf["date_obj"] <= today].copy()
    rdf["date"] = pd.to_datetime(rdf["date_obj"])
    for col in ("miles", "min", "avg_hr", "max_hr", "pace_min_mi", "load", "cadence", "vo2max", "elev_m"):
        if col in rdf.columns:
            rdf[col] = pd.to_numeric(rdf[col], errors="coerce")
        else:
            rdf[col] = np.nan
    rdf["miles"] = rdf["miles"].fillna(0.0)
    rdf["id_key"] = rdf["id"].astype(str)
    rdf["week_start"] = rdf["date_obj"].map(_monday_of)
    rdf["dow"] = rdf["date_obj"].map(lambda d: d.strftime("%a"))

    extra_cols = ("hr_ok", "ef", "pace150", "decoupling", "n_samples")
    for c in extra_cols:
        rdf[c] = np.nan
    rdf["hr_ok"] = None

    if runs_analysed is not None and isinstance(runs_analysed, pd.DataFrame) and not runs_analysed.empty:
        ra = runs_analysed.copy()
        if "id" in ra.columns:
            ra["id_key"] = ra["id"].astype(str)
            keep = ["id_key"] + [c for c in extra_cols if c in ra.columns]
            ra_sub = ra[keep].drop_duplicates(subset=["id_key"], keep="last")
            rdf = rdf.drop(columns=[c for c in extra_cols if c in ra_sub.columns]).merge(
                ra_sub, on="id_key", how="left"
            )

    rdf = rdf.sort_values(["date_obj", "start"] if "start" in rdf.columns else ["date_obj"]).reset_index(drop=True)
    return rdf


def _load_zone_floors() -> list[int]:
    p = config.DATA / "hr_zones.json"
    if p.exists():
        try:
            z = json.loads(p.read_text(encoding="utf-8")).get("zone_low_bpm")
            if isinstance(z, list) and len(z) == 5:
                return [int(v) for v in z]
        except Exception:  # noqa: BLE001
            pass
    return list(DEFAULT_ZONE_LOW_BPM)


def _load_activity_zones() -> dict[str, tuple[float, float, float, float, float]]:
    """Return map of str(activityId) -> (z1_s, z2_s, z3_s, z4_s, z5_s) from raw/activities/index.json.gz."""
    p = config.RAW / "activities" / "index.json.gz"
    if not p.exists():
        return {}
    try:
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        items = payload.get("data", []) if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, tuple[float, float, float, float, float]] = {}
    for a in items:
        if not isinstance(a, dict) or a.get("activityId") is None:
            continue
        vals = tuple(float(a.get(f"hrTimeInZone_{i}") or 0.0) for i in range(1, 6))
        if sum(vals) > 0.0:
            out[str(a["activityId"])] = vals
    return out


# ------------------------------------------------------------------ upcoming calendar (read-only)
def _parse_local_clock_hour(iso_str: str) -> float | None:
    if not isinstance(iso_str, str) or "T" not in iso_str:
        return None
    try:
        tpart = iso_str.split("T", 1)[1]
        hh = int(tpart[0:2])
        mm = int(tpart[3:5])
        ss = int(tpart[6:8]) if len(tpart) >= 8 and tpart[5] == ":" else 0
        return hh + mm / 60.0 + ss / 3600.0
    except Exception:  # noqa: BLE001
        return None


def _load_upcoming_late_events(
    today: dt.date,
    refresh_calendar: bool,
    warnings: list[str],
) -> tuple[set[dt.date], str]:
    """Load upcoming 21-day late-evening event dates (start >= 20:00 or end >= 21:30) from configured .ics files."""
    _ = refresh_calendar
    end_d = today + dt.timedelta(days=21)
    if not config.CALENDAR_ICS:
        return set(), "upcoming calendar not configured: set AURA_CALENDAR_ICS or check evening events yourself"

    try:
        events = ics.load_ics_events(home_tz=config.LOCAL_TZ, start=today, end=end_d)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"upcoming calendar read failed: {type(exc).__name__}")
        return set(), "upcoming calendar unavailable: check evening events yourself"

    late_dates: set[dt.date] = set()
    for e in events:
        if not isinstance(e, dict) or e.get("status") == "cancelled":
            continue
        st = str(e.get("start") or "").strip()
        en = str(e.get("end") or "").strip()
        if "T" not in st:
            continue  # timed events only
        try:
            d0 = dt.date.fromisoformat(st[:10])
        except ValueError:
            continue
        if not (today <= d0 <= end_d):
            continue
        sh = _parse_local_clock_hour(st)
        eh = _parse_local_clock_hour(en) if "T" in en else None
        if en and len(en) >= 10:
            try:
                d1 = dt.date.fromisoformat(en[:10])
                if d1 > d0 and eh is not None:
                    eh = 24.0 + eh
            except ValueError:
                pass
        if (sh is not None and sh >= 20.0) or (eh is not None and eh >= 21.5):
            late_dates.add(d0)

    if late_dates:
        note = (
            f"Upcoming calendar loaded ({today.isoformat()} to {end_d.isoformat()}): "
            f"{len(late_dates)} late-evening event date(s) flagged ({', '.join(d.isoformat() for d in sorted(late_dates))})."
        )
    else:
        note = f"Upcoming calendar loaded ({today.isoformat()} to {end_d.isoformat()}): no late-evening events found."
    return late_dates, note


# ------------------------------------------------------------------ sub-analyses
def _boom_bust(miles_seq: list[float], min_prev: float = 0.0) -> float | None:
    changes = []
    for i in range(1, len(miles_seq)):
        prev, cur = miles_seq[i - 1], miles_seq[i]
        if prev > min_prev:
            changes.append(abs(cur - prev) / prev * 100.0)
    return float(np.mean(changes)) if changes else None


def _analyse_volume(
    runs: pd.DataFrame,
    today: dt.date,
    lookback_weeks: int,
    zones_map: dict[str, tuple[float, float, float, float, float]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], Finding]:
    mon_this = _monday_of(today)
    win_start = mon_this - dt.timedelta(weeks=lookback_weeks)
    complete_week_starts = [win_start + dt.timedelta(weeks=i) for i in range(lookback_weeks)]

    # Build weekly aggregates across all history
    wk_miles: dict[dt.date, float] = {}
    wk_min: dict[dt.date, float] = {}
    wk_load: dict[dt.date, float] = {}
    wk_runs: dict[dt.date, int] = {}
    wk_long: dict[dt.date, float] = {}
    wk_z_hard_ok: dict[dt.date, float] = {}
    wk_z_tot_ok: dict[dt.date, float] = {}

    for row in runs.itertuples(index=False):
        ws = row.week_start
        mi = float(row.miles or 0.0)
        mn = float(row.min) if pd.notna(row.min) else 0.0
        ld = float(row.load) if pd.notna(row.load) else 0.0
        wk_miles[ws] = wk_miles.get(ws, 0.0) + mi
        wk_min[ws] = wk_min.get(ws, 0.0) + mn
        wk_load[ws] = wk_load.get(ws, 0.0) + ld
        wk_runs[ws] = wk_runs.get(ws, 0) + 1
        wk_long[ws] = max(wk_long.get(ws, 0.0), mi)
        zv = zones_map.get(row.id_key)
        if zv is not None and row.hr_ok is True:
            wk_z_hard_ok[ws] = wk_z_hard_ok.get(ws, 0.0) + zv[3] + zv[4]
            wk_z_tot_ok[ws] = wk_z_tot_ok.get(ws, 0.0) + sum(zv)

    weekly: list[dict[str, Any]] = []
    for ws in complete_week_starts + [mon_this]:
        ztot = wk_z_tot_ok.get(ws, 0.0)
        hshare = round(100.0 * wk_z_hard_ok.get(ws, 0.0) / ztot, 1) if ztot > 0 else None
        weekly.append(
            {
                "week_start": ws.isoformat(),
                "miles": round(wk_miles.get(ws, 0.0), 2),
                "minutes": round(wk_min.get(ws, 0.0), 1),
                "load": round(wk_load.get(ws, 0.0), 1),
                "runs": int(wk_runs.get(ws, 0)),
                "long_mi": round(wk_long[ws], 2) if ws in wk_long else None,
                "hard_share": hshare,
                "partial": ws == mon_this,
            }
        )

    weekly_context = [
        {
            "week_start": (win_start - dt.timedelta(weeks=52 - i)).isoformat(),
            "miles": round(wk_miles.get(win_start - dt.timedelta(weeks=52 - i), 0.0), 2),
        }
        for i in range(52)
    ]

    comp_miles = [wk_miles.get(ws, 0.0) for ws in complete_week_starts]
    comp_runs = [wk_runs.get(ws, 0) for ws in complete_week_starts]
    total_miles_comp = float(sum(comp_miles))
    mean_wk = float(np.mean(comp_miles)) if comp_miles else 0.0
    med_wk = float(np.median(comp_miles)) if comp_miles else 0.0
    last4_miles = comp_miles[-4:] if len(comp_miles) >= 4 else comp_miles
    last4_mean = float(np.mean(last4_miles)) if last4_miles else 0.0
    last8_miles = comp_miles[-8:] if len(comp_miles) >= 8 else comp_miles
    cur_wk_miles = float(wk_miles.get(mon_this, 0.0))

    weeks_zero = sum(1 for c in comp_runs if c == 0)
    weeks_below_half_med = sum(1 for m in comp_miles if med_wk > 0 and m < 0.5 * med_wk)
    consistency_ge3 = sum(1 for c in comp_runs if c >= 3) / len(comp_runs) if comp_runs else 0.0

    # Longest streak of consecutive complete weeks with >= 2 runs
    longest_streak = 0
    cur_streak = 0
    for c in comp_runs:
        if c >= 2:
            cur_streak += 1
            longest_streak = max(longest_streak, cur_streak)
        else:
            cur_streak = 0

    # Window runs [win_start, today]
    win_runs = runs[(runs["date_obj"] >= win_start) & (runs["date_obj"] <= today)]
    n_runs_win = int(len(win_runs))
    n_runs_comp = int(sum(comp_runs))
    runs_per_week = n_runs_comp / len(complete_week_starts) if complete_week_starts else 0.0

    win_dates = sorted(set(win_runs["date_obj"].tolist()))
    longest_gap_days = (
        max((win_dates[i] - win_dates[i - 1]).days for i in range(1, len(win_dates))) if len(win_dates) >= 2 else 0
    )

    # Peak week in window (complete weeks), 52w peak, all-time peak
    peak_idx = int(np.argmax(comp_miles)) if comp_miles else 0
    peak_win_mi = comp_miles[peak_idx] if comp_miles else 0.0
    peak_win_start = complete_week_starts[peak_idx].isoformat() if comp_miles else None

    last52_starts = [mon_this - dt.timedelta(weeks=52 - i) for i in range(52)]
    peak_52w = max((wk_miles.get(ws, 0.0) for ws in last52_starts), default=0.0)
    all_complete_wks = {ws: mi for ws, mi in wk_miles.items() if ws < mon_this}
    if all_complete_wks:
        at_ws = max(all_complete_wks, key=lambda k: all_complete_wks[k])
        all_time_peak_mi, all_time_peak_ws = all_complete_wks[at_ws], at_ws.isoformat()
    else:
        all_time_peak_mi, all_time_peak_ws = 0.0, None

    # Longest run in window
    if not win_runs.empty:
        lr_idx = win_runs["miles"].idxmax()
        longest_run_mi = float(win_runs.loc[lr_idx, "miles"])
        longest_run_date = win_runs.loc[lr_idx, "date_obj"].isoformat()
        runs_ge_8mi = int((win_runs["miles"] >= 8.0).sum())
    else:
        longest_run_mi, longest_run_date, runs_ge_8mi = 0.0, None, 0

    boom_bust_all = _boom_bust(comp_miles, min_prev=0.0)
    boom_bust_active = _boom_bust(comp_miles, min_prev=5.0)
    bb_flag = bool(boom_bust_all is not None and boom_bust_all > 35.0)

    consistency = {
        "complete_weeks": len(complete_week_starts),
        "total_miles_complete_weeks": round(total_miles_comp, 2),
        "mean_weekly_miles": round(mean_wk, 2),
        "median_weekly_miles": round(med_wk, 2),
        "last4_miles": [round(m, 2) for m in last4_miles],
        "last4_mean": round(last4_mean, 2),
        "last8_miles": [round(m, 2) for m in last8_miles],
        "current_week_miles_so_far": round(cur_wk_miles, 2),
        "runs_in_window": n_runs_win,
        "runs_complete_weeks": n_runs_comp,
        "runs_per_week": round(runs_per_week, 2),
        "weeks_zero_runs": int(weeks_zero),
        "weeks_below_half_median": int(weeks_below_half_med),
        "longest_streak_ge2_runs": int(longest_streak),
        "longest_gap_days": int(longest_gap_days),
        "consistency_score": round(consistency_ge3, 3),
        "consistency_score_pct": round(100.0 * consistency_ge3, 1),
        "boom_bust_pct": _clean_float(boom_bust_all, 1),
        "boom_bust_active_pct": _clean_float(boom_bust_active, 1),
        "boom_bust_flag": bb_flag,
        "peak_week_miles": round(peak_win_mi, 2),
        "peak_week_start": peak_win_start,
        "peak_52w": round(peak_52w, 2),
        "all_time_peak_week_miles": round(all_time_peak_mi, 2),
        "all_time_peak_week_start": all_time_peak_ws,
        "longest_run_mi": round(longest_run_mi, 2),
        "longest_run_date": longest_run_date,
        "runs_ge_8mi": int(runs_ge_8mi),
    }

    last4_str = ", ".join(f"{m:.1f}" for m in last4_miles)
    bb_txt = (
        f"Week-to-week volume swings average {boom_bust_all:.0f}% (flag >35%"
        + (f"; {boom_bust_active:.0f}% across active >=5 mi weeks" if boom_bust_active is not None else "")
        + "), showing a clear boom-bust sawtooth pattern."
        if bb_flag and boom_bust_all is not None
        else f"Week-to-week volume swings average {boom_bust_all:.0f}%."
        if boom_bust_all is not None
        else ""
    )
    txt = (
        f"Across the {len(complete_week_starts)} complete Mon-Sun weeks from {win_start.isoformat()} to "
        f"{(mon_this - dt.timedelta(days=1)).isoformat()}, you logged {total_miles_comp:.1f} mi "
        f"(mean {mean_wk:.1f} mi/wk, median {med_wk:.1f} mi/wk, {runs_per_week:.2f} runs/wk; n={n_runs_win} runs in window "
        f"including {cur_wk_miles:.1f} mi so far this week). "
        f"Your last 4 complete weeks ran {last4_str} mi (base {last4_mean:.1f} mi/wk; 52-week peak {peak_52w:.1f} mi, "
        f"all-time peak {all_time_peak_mi:.1f} mi in week of {all_time_peak_ws}). "
        f"You had {weeks_zero} missed (zero-run) weeks, {weeks_below_half_med} weeks below half the median, "
        f"a {longest_streak}-week longest streak with >=2 runs/wk, a {longest_gap_days}-day longest gap between runs, "
        f"and {100.0 * consistency_ge3:.0f}% of weeks with >=3 runs. {bb_txt}"
    )
    finding = Finding(
        id="train_volume",
        module="training",
        title=(
            f"Volume pattern: sawtooth swings around a {last4_mean:.0f} mi/wk base"
            if bb_flag
            else "Running volume and weekly consistency"
        ),
        text=txt.strip(),
        confidence="info",
        n_text=f"n={len(complete_week_starts)} complete weeks, {n_runs_win} runs",
        direction="bad" if bb_flag else "neutral",
        actionable=bb_flag or (consistency_ge3 < 0.5),
        details=[
            f"Last 4 complete weeks: {last4_str} mi -> base {last4_mean:.1f} mi/wk",
            f"Current partial week (from {mon_this.isoformat()}): {cur_wk_miles:.1f} mi",
            f"Consistency (>=3 runs/wk): {100.0 * consistency_ge3:.1f}% ({sum(1 for c in comp_runs if c >= 3)}/{len(comp_runs)} wks)",
            f"Boom-bust index: {boom_bust_all:.1f}% all non-zero transitions"
            + (f", {boom_bust_active:.1f}% active (>=5 mi) transitions" if boom_bust_active is not None else ""),
        ],
        extra={"no_headline": True},
    )
    return consistency, weekly, weekly_context, finding


def _analyse_long_runs(
    runs: pd.DataFrame,
    today: dt.date,
    lookback_weeks: int,
    weekly: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], Finding]:
    mon_this = _monday_of(today)
    win_start = mon_this - dt.timedelta(weeks=lookback_weeks)
    win_long = runs[(runs["date_obj"] >= win_start) & (runs["date_obj"] <= today) & (runs["miles"] >= 8.0)].copy()

    wk_miles_map = {w["week_start"]: w["miles"] for w in weekly}
    long_list: list[dict[str, Any]] = []
    wk_shares: list[float] = []
    for row in win_long.itertuples(index=False):
        ws_iso = row.week_start.isoformat()
        wm = wk_miles_map.get(ws_iso, 0.0)
        share = float(row.miles) / wm if wm > 0 else None
        if share is not None and row.week_start < mon_this:
            wk_shares.append(share)
        long_list.append(
            {
                "date": row.date_obj.isoformat(),
                "miles": round(float(row.miles), 2),
                "dow": row.dow,
                "min": _clean_float(row.min, 1),
                "avg_hr": _clean_float(row.avg_hr, 1),
                "hr_ok": bool(row.hr_ok) if row.hr_ok is not None else None,
                "week_share_pct": round(100.0 * share, 1) if share is not None else None,
            }
        )

    n = len(long_list)
    per_4wk = n / (lookback_weeks / 4.0) if lookback_weeks > 0 else 0.0
    sun_n = sum(1 for r in long_list if r["dow"] == "Sun")
    sat_n = sum(1 for r in long_list if r["dow"] == "Sat")
    sun_pct = 100.0 * sun_n / n if n else 0.0
    sat_pct = 100.0 * sat_n / n if n else 0.0

    dates = [dt.date.fromisoformat(r["date"]) for r in long_list]
    gaps = [(dates[i] - dates[i - 1]).days for i in range(1, len(dates))]
    med_gap = float(np.median(gaps)) if gaps else None
    mean_gap = float(np.mean(gaps)) if gaps else None
    avg_wk_share = 100.0 * float(np.mean(wk_shares)) if wk_shares else None
    longest = max(long_list, key=lambda r: (r["miles"], r["date"])) if long_list else None

    summary = {
        "n": n,
        "per_4_weeks": round(per_4wk, 2),
        "sun_n": sun_n,
        "sat_n": sat_n,
        "sun_share_pct": round(sun_pct, 1),
        "sat_share_pct": round(sat_pct, 1),
        "longest_mi": longest["miles"] if longest else None,
        "longest_date": longest["date"] if longest else None,
        "median_days_between": _clean_float(med_gap, 1),
        "mean_days_between": _clean_float(mean_gap, 1),
        "avg_week_share_pct": _clean_float(avg_wk_share, 1),
    }

    if n == 0:
        txt = f"No long runs (>= 8.0 mi) were logged in the {lookback_weeks}-week window (n=0)."
        conf = "info"
        direction = "neutral"
    else:
        gap_txt = f"median {med_gap:.0f} days between them (mean {mean_gap:.1f} d)" if med_gap is not None else "single long run in window"
        share_txt = f", averaging {avg_wk_share:.0f}% of weekly mileage when run" if avg_wk_share is not None else ""
        if sun_n == 0 and sat_n > 0:
            sat_warn = (
                f" No long run fell on Sunday while {sat_n} fell on Saturday, which stacks long-run recovery strain "
                f"onto your worst sleep night."
            )
        elif sat_n > sun_n:
            sat_warn = (
                f" More fell on Saturday than Sunday ({sat_n} vs {sun_n}), which stacks long-run recovery strain "
                f"onto your worst sleep night."
            )
        else:
            sat_warn = ""
        txt = (
            f"You completed {n} long runs (>= 8.0 mi) over the last {lookback_weeks} weeks "
            f"({per_4wk:.1f} per 4 weeks; {gap_txt}{share_txt}). "
            f"Longest was {longest['miles']:.1f} mi on {longest['date']} ({longest['dow']}). "
            f"Weekday split: {sun_n} on Sunday ({sun_pct:.0f}%) vs {sat_n} on Saturday ({sat_pct:.0f}%).{sat_warn}"
        )
        conf = "lead" if n < 5 else "info"
        direction = "bad" if (sat_n > sun_n and n >= 3) else "neutral"

    finding = Finding(
        id="train_long",
        module="training",
        title="Long runs: frequency and weekend placement",
        text=txt,
        confidence=conf,
        n_text=f"n={n} long runs (>= 8.0 mi)",
        direction=direction,
        actionable=bool(sat_n > sun_n and n >= 2),
        details=[
            f"{r['date']} ({r['dow']}): {r['miles']:.1f} mi"
            + (f", {r['week_share_pct']:.0f}% of week" if r["week_share_pct"] is not None else "")
            for r in long_list
        ],
        extra={"no_headline": True},
    )
    return long_list, summary, finding


def _zone_mix_from_rows(
    df_runs: pd.DataFrame,
    zones_map: dict[str, tuple[float, float, float, float, float]],
) -> dict[str, Any]:
    z_sums = [0.0, 0.0, 0.0, 0.0, 0.0]
    n_z = 0
    for row in df_runs.itertuples(index=False):
        zv = zones_map.get(row.id_key)
        if zv is None:
            continue
        n_z += 1
        for i in range(5):
            z_sums[i] += zv[i]
    tot_s = sum(z_sums)
    if tot_s <= 0.0 or n_z == 0:
        return {
            "n": 0,
            "total_min": 0.0,
            "easy_min": 0.0,
            "steady_min": 0.0,
            "hard_min": 0.0,
            "easy_share_pct": None,
            "steady_share_pct": None,
            "hard_share_pct": None,
            "pct_below_z4": None,
            "zone_mins": [0.0] * 5,
        }
    easy_s = z_sums[0] + z_sums[1]
    steady_s = z_sums[2]
    hard_s = z_sums[3] + z_sums[4]
    return {
        "n": int(n_z),
        "total_min": round(tot_s / 60.0, 1),
        "easy_min": round(easy_s / 60.0, 1),
        "steady_min": round(steady_s / 60.0, 1),
        "hard_min": round(hard_s / 60.0, 1),
        "easy_share_pct": round(100.0 * easy_s / tot_s, 1),
        "steady_share_pct": round(100.0 * steady_s / tot_s, 1),
        "hard_share_pct": round(100.0 * hard_s / tot_s, 1),
        "pct_below_z4": round(100.0 * (easy_s + steady_s) / tot_s, 1),
        "zone_mins": [round(v / 60.0, 1) for v in z_sums],
    }


def _analyse_intensity(
    runs: pd.DataFrame,
    today: dt.date,
    lookback_weeks: int,
    zones_map: dict[str, tuple[float, float, float, float, float]],
    zone_floors: list[int],
    weekly: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], Finding]:
    mon_this = _monday_of(today)
    win_start = mon_this - dt.timedelta(weeks=lookback_weeks)
    win_runs = runs[(runs["date_obj"] >= win_start) & (runs["date_obj"] <= today)].copy()
    ok_runs = win_runs[win_runs["hr_ok"] == True]  # noqa: E712

    primary = _zone_mix_from_rows(ok_runs, zones_map)
    sensitivity = _zone_mix_from_rows(win_runs, zones_map)
    n_win = int(len(win_runs))
    cov_pct = round(100.0 * sensitivity["n"] / n_win, 1) if n_win else 0.0

    # Pace-based cross-check on ALL window runs
    p150_ok = ok_runs["pace150"].dropna()
    if len(p150_ok) >= 1:
        p_ref = round(float(p150_ok.median()) * 20.0) / 20.0  # nearest 0.05 min
    else:
        p_ref = 8.6
    pace_runs = win_runs.dropna(subset=["pace_min_mi"]).copy()
    p_easy_min = p_steady_min = p_hard_min = 0.0
    p_counts = {"easy": 0, "steady": 0, "hard": 0}
    for row in pace_runs.itertuples(index=False):
        dur = float(row.min) if pd.notna(row.min) and row.min > 0 else float(row.miles * row.pace_min_mi)
        if row.pace_min_mi >= p_ref:
            p_easy_min += dur
            p_counts["easy"] += 1
        elif row.pace_min_mi < p_ref - 0.75:
            p_hard_min += dur
            p_counts["hard"] += 1
        else:
            p_steady_min += dur
            p_counts["steady"] += 1
    p_tot = p_easy_min + p_steady_min + p_hard_min
    pace_xcheck = {
        "n": int(len(pace_runs)),
        "p_ref_min_mi": round(p_ref, 2),
        "hard_cutoff_min_mi": round(p_ref - 0.75, 2),
        "easy_pct": round(100.0 * p_easy_min / p_tot, 1) if p_tot > 0 else None,
        "steady_pct": round(100.0 * p_steady_min / p_tot, 1) if p_tot > 0 else None,
        "hard_pct": round(100.0 * p_hard_min / p_tot, 1) if p_tot > 0 else None,
        "run_counts": p_counts,
    }

    # Average per-run HR zone mix of the last 5 runs (with zone data)
    recent_z_rows = []
    for row in win_runs.iloc[::-1].itertuples(index=False):
        zv = zones_map.get(row.id_key)
        if zv is not None:
            tot = sum(zv)
            recent_z_rows.append(
                {
                    "date": row.date_obj.isoformat(),
                    "miles": round(float(row.miles), 2),
                    "hr_ok": bool(row.hr_ok) if row.hr_ok is not None else None,
                    "easy_pct": round(100.0 * (zv[0] + zv[1]) / tot, 1),
                    "steady_pct": round(100.0 * zv[2] / tot, 1),
                    "hard_pct": round(100.0 * (zv[3] + zv[4]) / tot, 1),
                }
            )
        if len(recent_z_rows) >= 5:
            break
    last5_avg = None
    if recent_z_rows:
        last5_avg = {
            "n": len(recent_z_rows),
            "n_hr_ok": sum(1 for r in recent_z_rows if r["hr_ok"] is True),
            "easy_pct": round(float(np.mean([r["easy_pct"] for r in recent_z_rows])), 1),
            "steady_pct": round(float(np.mean([r["steady_pct"] for r in recent_z_rows])), 1),
            "hard_pct": round(float(np.mean([r["hard_pct"] for r in recent_z_rows])), 1),
            "runs": list(reversed(recent_z_rows)),
        }

    weekly_hard_series = [
        {"week_start": w["week_start"], "hard_share": w["hard_share"], "partial": w["partial"]} for w in weekly
    ]

    intensity_ctx = {
        "zone_low_bpm": zone_floors,
        "primary_hr_ok": primary,
        "sensitivity_all_runs": sensitivity,
        "coverage_runs": sensitivity["n"],
        "window_runs": n_win,
        "coverage_pct": cov_pct,
        "pace_crosscheck": pace_xcheck,
        "last5_runs_mix": last5_avg,
        "weekly_hard_share": weekly_hard_series,
    }

    all_runs_headline = {
        "easy_share_pct": sensitivity["easy_share_pct"],
        "steady_share_pct": sensitivity["steady_share_pct"],
        "hard_share_pct": sensitivity["hard_share_pct"],
        "pct_below_z4": sensitivity["pct_below_z4"],
        "zone_runs_n": sensitivity["n"],
    }

    # Build plain-English guidance sentence
    p_below = primary["pct_below_z4"]
    p_easy = primary["easy_share_pct"]
    p_steady = primary["steady_share_pct"]
    p_hard = primary["hard_share_pct"]

    if primary["n"] > 0 and p_below is not None:
        if p_steady is not None and p_steady >= 45.0 and (p_easy is not None and p_easy < 20.0):
            meaning = (
                "Most of your miles sit in the steady Z3 zone with very little truly easy Z1-Z2 running; "
                "slow at least one day down below 128-140 bpm and keep hard Z4+ work to one session per week."
            )
        elif p_hard is not None and p_hard > 25.0:
            meaning = (
                "You spend more than 25% of running time at or above Z4 (>=149 bpm), which pushes recovery cost up; "
                "pull easy days under 145 bpm and cap quality to one session a week."
            )
        else:
            meaning = (
                "Most of your minutes stay below the Z4 floor, meeting the 80/20 aerobic floor; "
                "keep easy days relaxed and cap hard work to one structured session per week."
            )
        sens_txt = (
            f"Sensitivity (all {sensitivity['n']}/{n_win} window runs with zone data, {cov_pct:.0f}% coverage): "
            f"easy {sensitivity['easy_share_pct']:.1f}%, steady {sensitivity['steady_share_pct']:.1f}%, "
            f"hard {sensitivity['hard_share_pct']:.1f}% ({sensitivity['pct_below_z4']:.1f}% below Z4)."
            if sensitivity["n"] > 0
            else ""
        )
        px_txt = (
            f" Pace cross-check on all {pace_xcheck['n']} window runs (reference pace {_pace_str(p_ref)}): "
            f"{pace_xcheck['easy_pct']:.0f}% easy (>={_pace_str(p_ref)}), "
            f"{pace_xcheck['steady_pct']:.0f}% steady, "
            f"{pace_xcheck['hard_pct']:.0f}% hard (<{_pace_str(p_ref - 0.75)})."
            if pace_xcheck["easy_pct"] is not None
            else ""
        )
        l5_txt = (
            f" Last {last5_avg['n']} runs average {last5_avg['easy_pct']:.0f}% easy / "
            f"{last5_avg['steady_pct']:.0f}% steady / {last5_avg['hard_pct']:.0f}% hard."
            if last5_avg
            else ""
        )
        txt = (
            f"On reliable-HR runs in the {lookback_weeks}-week window (n={primary['n']}, {primary['total_min']:.0f} min), "
            f"your HR time-in-zone splits {p_easy:.1f}% truly easy (Z1-Z2 <{zone_floors[2]} bpm), "
            f"{p_steady:.1f}% steady (Z3 {zone_floors[2]}-{zone_floors[3] - 1} bpm), and "
            f"{p_hard:.1f}% hard (Z4-Z5 >={zone_floors[3]} bpm) — {p_below:.1f}% below the Z4 floor vs an 80% 80/20 target. "
            f"{meaning} {sens_txt}{px_txt}{l5_txt} {OPTICAL_HR_CAVEAT}"
        )
        conf = "lead" if primary["n"] < 10 else "info"
        direction = "bad" if (p_hard is not None and p_hard > 25.0) else "good" if p_below >= 80.0 else "neutral"
        actionable = bool((p_hard is not None and p_hard > 22.0) or (p_easy is not None and p_easy < 15.0))
    else:
        txt = f"No reliable-HR runs with zone seconds in the {lookback_weeks}-week window (n=0). {OPTICAL_HR_CAVEAT}"
        conf = "info"
        direction = "neutral"
        actionable = False

    finding = Finding(
        id="train_intensity",
        module="training",
        title="Intensity mix: mostly steady Z3 vs 80/20 target"
        if (p_steady is not None and p_steady >= 45.0)
        else "Intensity distribution (HR zones & pace cross-check)",
        text=txt.strip(),
        confidence=conf,
        n_text=f"n={primary['n']} hr_ok runs ({sensitivity['n']} all-runs with zones)",
        direction=direction,
        actionable=actionable,
        details=[
            f"Primary (hr_ok, n={primary['n']}): easy {p_easy}%, steady {p_steady}%, hard {p_hard}%, below Z4 {p_below}%",
            f"Sensitivity (all, n={sensitivity['n']}): easy {sensitivity['easy_share_pct']}%, steady {sensitivity['steady_share_pct']}%, hard {sensitivity['hard_share_pct']}%, below Z4 {sensitivity['pct_below_z4']}%",
            f"Pace cross-check (n={pace_xcheck['n']}, ref {_pace_str(p_ref)}): easy {pace_xcheck['easy_pct']}%, steady {pace_xcheck['steady_pct']}%, hard {pace_xcheck['hard_pct']}%",
        ],
        extra={"no_headline": True},
    )
    return intensity_ctx, all_runs_headline, finding


def _analyse_economy(
    runs: pd.DataFrame,
    today: dt.date,
    lookback_weeks: int,
    full_ctx: dict[str, Any] | None,
) -> tuple[dict[str, Any], Finding]:
    mon_this = _monday_of(today)
    win_start = mon_this - dt.timedelta(weeks=lookback_weeks)
    ok_all = runs[runs["hr_ok"] == True].copy()  # noqa: E712

    # Weather dew_f slope on ef_dev_pct (dew_f >= 50)
    dew_slope = None
    dew_ci = (None, None)
    dew_n = 0
    wx_dew_by_date: dict[str, float] = {}
    wx_runs_list = ((full_ctx or {}).get("weather") or {}).get("runs") or []
    if wx_runs_list:
        wx_df = pd.DataFrame(wx_runs_list)
        if {"date", "dew_f", "ef_dev_pct"}.issubset(wx_df.columns):
            wx_df["dew_f"] = pd.to_numeric(wx_df["dew_f"], errors="coerce")
            wx_df["ef_dev_pct"] = pd.to_numeric(wx_df["ef_dev_pct"], errors="coerce")
            wx_dew_by_date = wx_df.dropna(subset=["dew_f"]).groupby("date")["dew_f"].mean().to_dict()
            wx50 = wx_df[(wx_df["dew_f"] >= 50.0)].dropna(subset=["dew_f", "ef_dev_pct"])
            dew_n = int(len(wx50))
            if dew_n >= 10:
                ts = sps.theilslopes(wx50["ef_dev_pct"].to_numpy(dtype=float), wx50["dew_f"].to_numpy(dtype=float))
                dew_slope = float(ts.slope)
                dew_ci = (float(ts.low_slope), float(ts.high_slope))

    def _adj_pace150(p150: float, date_iso: str) -> float | None:
        if p150 is None or math.isnan(p150):
            return None
        if dew_slope is None or date_iso not in wx_dew_by_date:
            return p150
        df_val = wx_dew_by_date[date_iso]
        if df_val <= 50.0:
            return p150
        # EF drops in humid heat (dew_slope < 0), so observed pace150 is slower (higher);
        # multiply by (1 + adj) to normalize to cool-day (50F dew) pace.
        adj = max(-0.08, min(0.08, dew_slope * (df_val - 50.0) / 100.0))
        return p150 * (1.0 + adj)

    win_ok = ok_all[(ok_all["date_obj"] >= win_start) & (ok_all["date_obj"] <= today)].copy()
    if not win_ok.empty:
        win_ok["month"] = win_ok["date"].dt.strftime("%Y-%m")
        win_ok["pace150_adj"] = [
            _adj_pace150(float(p) if pd.notna(p) else float("nan"), d.isoformat())
            for p, d in zip(win_ok["pace150"], win_ok["date_obj"])
        ]

    monthly: list[dict[str, Any]] = []
    if not win_ok.empty:
        for m, grp in win_ok.groupby("month", sort=True):
            p150 = grp["pace150"].dropna()
            p150a = grp["pace150_adj"].dropna()
            efv = grp["ef"].dropna()
            monthly.append(
                {
                    "month": str(m),
                    "pace150": _clean_float(float(p150.median()), 3) if len(p150) else None,
                    "pace150_adj": _clean_float(float(p150a.median()), 3) if len(p150a) else None,
                    "ef": _clean_float(float(efv.median()), 5) if len(efv) else None,
                    "n": int(len(grp)),
                    "n_pace150": int(len(p150)),
                }
            )

    # Theil-Sen slope over window (sec/mi per month)
    p150_win = win_ok.dropna(subset=["pace150"]).sort_values("date_obj") if not win_ok.empty else pd.DataFrame()
    slope_sec_mo = None
    ci_sec_mo = [None, None]
    slope_adj_sec_mo = None
    ci_adj_sec_mo = [None, None]
    if len(p150_win) >= 4:
        x_days = np.array([(d - win_start).days for d in p150_win["date_obj"]], dtype=float)
        if np.ptp(x_days) > 0:
            res_raw = sps.theilslopes(p150_win["pace150"].to_numpy(dtype=float), x_days)
            factor = 30.4375 * 60.0
            slope_sec_mo = _clean_float(res_raw.slope * factor, 1)
            ci_sec_mo = [_clean_float(res_raw.low_slope * factor, 1), _clean_float(res_raw.high_slope * factor, 1)]

            p150a_win = p150_win.dropna(subset=["pace150_adj"])
            if len(p150a_win) >= 4:
                xa = np.array([(d - win_start).days for d in p150a_win["date_obj"]], dtype=float)
                if np.ptp(xa) > 0:
                    res_adj = sps.theilslopes(p150a_win["pace150_adj"].to_numpy(dtype=float), xa)
                    slope_adj_sec_mo = _clean_float(res_adj.slope * factor, 1)
                    ci_adj_sec_mo = [_clean_float(res_adj.low_slope * factor, 1), _clean_float(res_adj.high_slope * factor, 1)]

    # Season-matched: last 8 weeks vs same calendar weeks 1-3 years ago
    p150_all = ok_all.dropna(subset=["pace150"]).copy()
    cut_8w = today - dt.timedelta(days=56)
    cur_8w = p150_all[(p150_all["date_obj"] > cut_8w) & (p150_all["date_obj"] <= today)]
    cur_med = float(cur_8w["pace150"].median()) if len(cur_8w) else None
    season_years: list[dict[str, Any]] = []
    for yr_back in (1, 2, 3):
        try:
            ref_end = dt.date(today.year - yr_back, today.month, today.day)
        except ValueError:
            ref_end = dt.date(today.year - yr_back, today.month, 28)
        ref_start = ref_end - dt.timedelta(days=56)
        sub = p150_all[(p150_all["date_obj"] > ref_start) & (p150_all["date_obj"] <= ref_end)]
        if len(sub):
            season_years.append(
                {
                    "year": today.year - yr_back,
                    "start": ref_start.isoformat(),
                    "end": ref_end.isoformat(),
                    "pace150": _clean_float(float(sub["pace150"].median()), 3),
                    "n": int(len(sub)),
                }
            )
    season_match = {
        "current_8w_pace150": _clean_float(cur_med, 3),
        "current_8w_n": int(len(cur_8w)),
        "prior_years": season_years,
    }

    # Best 12-week window in all history (min median pace150, >= 6 runs)
    best12: dict[str, Any] | None = None
    if len(p150_all) >= 6:
        first_mon = _monday_of(p150_all["date_obj"].min())
        w = first_mon
        best_val = float("inf")
        best_rec = None
        while w + dt.timedelta(weeks=12) <= mon_this + dt.timedelta(weeks=1):
            w_end = w + dt.timedelta(weeks=12) - dt.timedelta(days=1)
            sub = p150_all[(p150_all["date_obj"] >= w) & (p150_all["date_obj"] <= w_end)]
            if len(sub) >= 6:
                med = float(sub["pace150"].median())
                if med < best_val:
                    best_val = med
                    best_rec = {
                        "start": w.isoformat(),
                        "end": w_end.isoformat(),
                        "pace150": _clean_float(med, 3),
                        "ef": _clean_float(float(sub["ef"].dropna().median()), 5) if sub["ef"].notna().any() else None,
                        "n": int(len(sub)),
                    }
            w += dt.timedelta(weeks=1)
        if best_rec is not None:
            best_rec["diff_vs_current_sec"] = (
                _clean_float((cur_med - best_rec["pace150"]) * 60.0, 1) if cur_med is not None else None
            )
            best12 = best_rec

    economy_ctx = {
        "monthly": monthly,
        "slope_sec_per_month": slope_sec_mo,
        "ci": ci_sec_mo,
        "slope_adj_sec_per_month": slope_adj_sec_mo,
        "ci_adj": ci_adj_sec_mo,
        "dew_ef_slope_pct_per_f": _clean_float(dew_slope, 4),
        "dew_fit_n": dew_n,
        "n_window_pace150": int(len(p150_win)),
        "best12": best12,
        "season_match": season_match,
    }

    # Text & confidence
    slope_ci_excludes_zero = (
        ci_sec_mo[0] is not None and ci_sec_mo[1] is not None and (ci_sec_mo[0] > 0 or ci_sec_mo[1] < 0)
    )
    n_p = int(len(p150_win))
    if n_p >= 4 and slope_sec_mo is not None:
        trend_note = "" if slope_ci_excludes_zero else " (wide CI crosses zero: no reliable trend over this short sample)"
        slope_txt = (
            f"Over the {lookback_weeks}-week window (n={n_p} hr_ok runs with steady HR 145-155 data), "
            f"pace at HR 150 moved {slope_sec_mo:+.1f} sec/mi per month "
            f"(95% CI {ci_sec_mo[0]:+.1f} to {ci_sec_mo[1]:+.1f}){trend_note}"
        )
        if slope_adj_sec_mo is not None:
            slope_txt += (
                f"; heat-adjusted to 50°F dew point (fit n={dew_n}, {dew_slope:+.2f}% EF/°F): "
                f"{slope_adj_sec_mo:+.1f} sec/mi per month (CI {ci_adj_sec_mo[0]:+.1f} to {ci_adj_sec_mo[1]:+.1f})"
            )
        slope_txt += "."
    else:
        slope_txt = (
            f"Only {n_p} hr_ok runs in the {lookback_weeks}-week window had enough HR 145-155 samples for a trend slope."
        )

    sm_bits = [f"{r['year']}: {_pace_str(r['pace150'])} (n={r['n']})" for r in season_years]
    sm_txt = (
        f" Season-matched last 8 weeks: {_pace_str(cur_med)} (n={len(cur_8w)})"
        + (f" vs same calendar weeks in {', '.join(sm_bits)}." if sm_bits else ".")
        if cur_med is not None
        else ""
    )
    b12_txt = ""
    if best12 is not None:
        dsec = best12.get("diff_vs_current_sec")
        cmp_b = f" ({dsec:+.0f} sec/mi slower now)" if (dsec is not None and dsec > 0) else (
            f" ({abs(dsec):.0f} sec/mi faster now)" if (dsec is not None and dsec < 0) else ""
        )
        b12_txt = (
            f" All-time best 12-week economy: {_pace_str(best12['pace150'])} "
            f"({best12['start']} to {best12['end']}, n={best12['n']}){cmp_b}."
        )

    conf = "lead" if (n_p < 15 or not slope_ci_excludes_zero) else "medium"
    if n_p < 15 and not slope_ci_excludes_zero:
        conf = "info"
    direction = (
        "good" if (slope_ci_excludes_zero and slope_sec_mo is not None and slope_sec_mo < 0)
        else "bad" if (slope_ci_excludes_zero and slope_sec_mo is not None and slope_sec_mo > 0)
        else "neutral"
    )
    finding = Finding(
        id="train_economy",
        module="training",
        title="Running economy (pace at HR 145-155 bpm)",
        text=f"{slope_txt}{sm_txt}{b12_txt} {OPTICAL_HR_CAVEAT}".strip(),
        confidence=conf,
        n_text=f"n={n_p} window hr_ok runs ({len(p150_all)} all-history)",
        direction=direction,
        actionable=False,
        details=[
            f"{r['month']} (n={r['n_pace150']}): pace@150 {_pace_str(r['pace150'])}, heat-adj {_pace_str(r['pace150_adj'])}"
            for r in monthly
            if r["pace150"] is not None
        ],
        extra={"no_headline": True},
    )
    return economy_ctx, finding


def _analyse_drift(
    runs: pd.DataFrame,
    today: dt.date,
    lookback_weeks: int,
    full_ctx: dict[str, Any] | None,
    findings: list[Finding] | None,
) -> tuple[dict[str, Any], Finding]:
    mon_this = _monday_of(today)
    win_start = mon_this - dt.timedelta(weeks=lookback_weeks)
    cut_8w = today - dt.timedelta(days=56)

    dc_all = runs[(runs["hr_ok"] == True) & runs["decoupling"].notna() & (runs["min"] >= 40.0)].copy()  # noqa: E712
    wx_runs_list = ((full_ctx or {}).get("weather") or {}).get("runs") or []
    wx_dew_by_date: dict[str, float] = {}
    if wx_runs_list:
        wx_df = pd.DataFrame(wx_runs_list)
        if {"date", "dew_f"}.issubset(wx_df.columns):
            wx_df["dew_f"] = pd.to_numeric(wx_df["dew_f"], errors="coerce")
            wx_dew_by_date = wx_df.dropna(subset=["dew_f"]).groupby("date")["dew_f"].mean().to_dict()

    # All-history fit: longest run per day joined to weather
    fit_slope = fit_intercept = None
    fit_ci = [None, None]
    fit_n = 0
    if not dc_all.empty and wx_dew_by_date:
        dc_all["date_iso"] = dc_all["date_obj"].map(lambda d: d.isoformat())
        dc_all["dew_f"] = dc_all["date_iso"].map(wx_dew_by_date)
        dc_day = (
            dc_all.dropna(subset=["dew_f"])
            .sort_values("miles", ascending=False)
            .drop_duplicates(subset=["date_iso"], keep="first")
        )
        fit_n = int(len(dc_day))
        if fit_n >= 10:
            ts = sps.theilslopes(dc_day["decoupling"].to_numpy(dtype=float), dc_day["dew_f"].to_numpy(dtype=float))
            fit_slope = float(ts.slope)
            fit_intercept = float(ts.intercept)
            fit_ci = [_clean_float(ts.low_slope, 4), _clean_float(ts.high_slope, 4)]

    win_dc = dc_all[(dc_all["date_obj"] >= win_start) & (dc_all["date_obj"] <= today)].copy()
    if not win_dc.empty:
        if "dew_f" not in win_dc.columns:
            win_dc["date_iso"] = win_dc["date_obj"].map(lambda d: d.isoformat())
            win_dc["dew_f"] = win_dc["date_iso"].map(wx_dew_by_date)
        if fit_slope is not None and fit_intercept is not None:
            win_dc["drift_resid"] = win_dc["decoupling"] - (fit_intercept + fit_slope * win_dc["dew_f"])
            win_dc["drift_adj_50f"] = win_dc["decoupling"] - fit_slope * (win_dc["dew_f"] - 50.0)
        else:
            win_dc["drift_resid"] = np.nan
            win_dc["drift_adj_50f"] = np.nan

    rec8 = win_dc[win_dc["date_obj"] > cut_8w] if not win_dc.empty else pd.DataFrame()
    prior18 = win_dc[win_dc["date_obj"] <= cut_8w] if not win_dc.empty else pd.DataFrame()

    def _summ(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"n": 0, "median_raw": None, "median_resid": None, "median_adj_50f": None, "share_gt5_pct": None}
        r = sub["drift_resid"].dropna()
        a = sub["drift_adj_50f"].dropna()
        return {
            "n": int(len(sub)),
            "median_raw": _clean_float(float(sub["decoupling"].median()), 2),
            "median_resid": _clean_float(float(r.median()), 2) if len(r) else None,
            "median_adj_50f": _clean_float(float(a.median()), 2) if len(a) else None,
            "share_gt5_pct": round(100.0 * float((sub["decoupling"] > 5.0).mean()), 1),
        }

    s_win = _summ(win_dc)
    s_rec = _summ(rec8)
    s_pri = _summ(prior18)

    wx_dec_f = _find_finding(findings, "wx_run_decoupling")
    wx_note = (
        f"Context from weather module ({wx_dec_f.id}): dew point >=60°F shifts HR drift by {wx_dec_f.effect.diff:+.1f} pp on 40+ min runs."
        if (wx_dec_f is not None and wx_dec_f.effect is not None and wx_dec_f.confidence != "null")
        else None
    )

    drift_ctx = {
        "window": s_win,
        "last_8w": s_rec,
        "prior_18w": s_pri,
        "dew_fit": {"n": fit_n, "slope_pp_per_f": _clean_float(fit_slope, 4), "intercept": _clean_float(fit_intercept, 2), "ci": fit_ci},
        "wx_decoupling_note": wx_note,
    }

    if s_win["n"] > 0:
        cmp_txt = ""
        if s_rec["n"] > 0 and s_pri["n"] > 0:
            cmp_txt = (
                f" Last 8 weeks (n={s_rec['n']}): median {s_rec['median_raw']:+.1f}% raw"
                + (f" ({s_rec['median_resid']:+.1f} pp humidity-adjusted residual)" if s_rec["median_resid"] is not None else "")
                + f" vs prior 18 weeks (n={s_pri['n']}): {s_pri['median_raw']:+.1f}% raw"
                + (f" ({s_pri['median_resid']:+.1f} pp residual)." if s_pri["median_resid"] is not None else ".")
            )
        elif s_rec["n"] > 0:
            cmp_txt = (
                f" Last 8 weeks (n={s_rec['n']}): median {s_rec['median_raw']:+.1f}% raw"
                + (f" ({s_rec['median_resid']:+.1f} pp residual)." if s_rec["median_resid"] is not None else ".")
                + " No qualifying hr_ok >=40 min runs in the prior 18 weeks."
            )
        txt = (
            f"On reliable-HR runs >= 40 min in the {lookback_weeks}-week window (n={s_win['n']}), "
            f"median aerobic decoupling (second-half HR drift) is {s_win['median_raw']:+.1f}% "
            f"({s_win['share_gt5_pct']:.0f}% above the 5% durability threshold).{cmp_txt} "
            + (f"All-history humidity adjustment (n={fit_n}): +{fit_slope:.2f} pp drift per °F dew point. " if fit_slope is not None else "")
            + (f"{wx_note} " if wx_note else "")
            + OPTICAL_HR_CAVEAT
        )
        conf = "lead" if (s_win["n"] < 12 or min(s_rec["n"], s_pri["n"]) < 5) else "info"
        direction = "good" if (s_win["median_raw"] is not None and s_win["median_raw"] < 5.0) else "bad"
    else:
        txt = f"No reliable-HR runs >= 40 min with decoupling in the {lookback_weeks}-week window (n=0). {OPTICAL_HR_CAVEAT}"
        conf = "info"
        direction = "neutral"

    finding = Finding(
        id="train_drift",
        module="training",
        title="Aerobic durability (HR drift on 40+ min runs)",
        text=txt.strip(),
        confidence=conf,
        n_text=f"n={s_win['n']} window hr_ok >=40 min runs (fit n={fit_n})",
        direction=direction,
        actionable=bool(s_win["median_raw"] is not None and s_win["median_raw"] > 5.0),
        extra={"no_headline": True},
    )
    return drift_ctx, finding


def _analyse_cadence(
    runs: pd.DataFrame,
    today: dt.date,
    lookback_weeks: int,
) -> tuple[dict[str, Any], Finding]:
    mon_this = _monday_of(today)
    win_start = mon_this - dt.timedelta(weeks=lookback_weeks)

    all_c = runs[(runs["miles"] >= 2.0) & runs["cadence"].notna() & runs["pace_min_mi"].notna()].copy()
    # Filter plausible cadence (130-220 spm) and pace (5-15 min/mi)
    all_c = all_c[(all_c["cadence"] >= 130) & (all_c["cadence"] <= 220) & (all_c["pace_min_mi"] >= 5.0) & (all_c["pace_min_mi"] <= 15.0)]

    pace_slope = pace_intercept = None
    if len(all_c) >= 15:
        ts = sps.theilslopes(all_c["cadence"].to_numpy(dtype=float), all_c["pace_min_mi"].to_numpy(dtype=float))
        pace_slope, pace_intercept = float(ts.slope), float(ts.intercept)
        all_c["cad_resid"] = all_c["cadence"] - (pace_intercept + pace_slope * all_c["pace_min_mi"])
    else:
        all_c["cad_resid"] = np.nan

    win_c = all_c[(all_c["date_obj"] >= win_start) & (all_c["date_obj"] <= today)].copy()
    monthly: list[dict[str, Any]] = []
    if not win_c.empty:
        win_c["month"] = win_c["date"].dt.strftime("%Y-%m")
        for m, grp in win_c.groupby("month", sort=True):
            monthly.append(
                {
                    "month": str(m),
                    "cadence": _clean_float(float(grp["cadence"].median()), 1),
                    "resid": _clean_float(float(grp["cad_resid"].dropna().median()), 2) if grp["cad_resid"].notna().any() else None,
                    "n": int(len(grp)),
                }
            )

    resid_slope_mo = None
    resid_ci_mo = [None, None]
    if len(win_c) >= 6 and win_c["cad_resid"].notna().sum() >= 6:
        sub = win_c.dropna(subset=["cad_resid"]).sort_values("date_obj")
        x_mo = np.array([(d - win_start).days / 30.4375 for d in sub["date_obj"]], dtype=float)
        if np.ptp(x_mo) > 0:
            res = sps.theilslopes(sub["cad_resid"].to_numpy(dtype=float), x_mo)
            resid_slope_mo = _clean_float(res.slope, 2)
            resid_ci_mo = [_clean_float(res.low_slope, 2), _clean_float(res.high_slope, 2)]

    recent_c = win_c[win_c["date_obj"] > today - dt.timedelta(days=56)]
    current_cad = _clean_float(float(recent_c["cadence"].median()), 1) if len(recent_c) else (
        _clean_float(float(win_c["cadence"].median()), 1) if len(win_c) else None
    )
    all_med_cad = _clean_float(float(all_c["cadence"].median()), 1) if len(all_c) else None

    cadence_ctx = {
        "monthly": monthly,
        "current_spm": current_cad,
        "all_history_median_spm": all_med_cad,
        "pace_regression_slope_spm_per_min": _clean_float(pace_slope, 2),
        "residual_slope_spm_per_month": resid_slope_mo,
        "residual_ci": resid_ci_mo,
        "n_window": int(len(win_c)),
        "n_all": int(len(all_c)),
    }

    ci_excl = resid_ci_mo[0] is not None and resid_ci_mo[1] is not None and (resid_ci_mo[0] > 0 or resid_ci_mo[1] < 0)
    if current_cad is not None:
        trend_txt = (
            f"Pace-adjusted cadence trend over the window: {resid_slope_mo:+.2f} spm/month "
            f"(95% CI {resid_ci_mo[0]:+.2f} to {resid_ci_mo[1]:+.2f}) — "
            + ("drifting upward." if (ci_excl and resid_slope_mo > 0) else "drifting downward." if (ci_excl and resid_slope_mo < 0) else "essentially steady.")
            if resid_slope_mo is not None
            else "Too few runs for a cadence trend."
        )
        txt = (
            f"Current running cadence on >= 2 mi runs is {current_cad:.1f} spm "
            f"(all-history median {all_med_cad:.1f} spm; n={len(win_c)} window runs, {len(all_c)} all-history). "
            f"{trend_txt}"
        )
    else:
        txt = "No cadence records on >= 2 mi runs in the window (n=0)."

    finding = Finding(
        id="train_cadence",
        module="training",
        title="Running cadence (pace-adjusted)",
        text=txt,
        confidence="info",
        n_text=f"n={len(win_c)} window runs >= 2 mi",
        direction="neutral",
        actionable=False,
        details=[f"{r['month']} (n={r['n']}): {r['cadence']:.1f} spm (pace-adj resid {r['resid']:+.1f})" for r in monthly if r["resid"] is not None],
        extra={"no_headline": True},
    )
    return cadence_ctx, finding


def _analyse_recovery(
    df: pd.DataFrame,
    today: dt.date,
    lookback_weeks: int,
    findings: list[Finding] | None,
) -> tuple[dict[str, Any], Finding]:
    mon_this = _monday_of(today)
    win_start = mon_this - dt.timedelta(weeks=lookback_weeks)

    w = df.sort_values("date").reset_index(drop=True).copy()
    w["date"] = pd.to_datetime(w["date"])
    w = w[w["date"].dt.date <= today].copy()
    clean = w["clean_home"].fillna(False).astype(bool)
    ok_pair = clean & clean.shift(1, fill_value=False)

    # Day D run miles evaluated at next-night row D+1
    prev_miles = w["run_miles"].fillna(0.0).shift(1)
    prev_date = w["date"].shift(1)
    in_win = prev_date.dt.date >= win_start

    bucket_defs = [
        ("no_run", "No run (0 mi)", lambda s: s <= 0.0),
        ("short", "Short (< 5 mi)", lambda s: (s > 0.0) & (s < 5.0)),
        ("medium", "Medium (5-8.4 mi)", lambda s: (s >= 5.0) & (s < 8.4)),
        ("long", "Long (>= 8.4 mi)", lambda s: s >= 8.4),
    ]
    metrics = ("hrv_dev", "rhr_dev", "sleep_stress_dev", "score_dev")

    # Run block-bootstrap compare(bucket vs no_run) on all clean-home history + BH FDR
    no_run_mask = ok_pair & (prev_miles <= 0.0)
    tests: list[tuple[str, str, Any]] = []
    for bkey, _, bfn in bucket_defs[1:]:
        bmask = ok_pair & bfn(prev_miles)
        sel = bmask | no_run_mask
        exp_arr = np.where(bmask, 1.0, np.where(no_run_mask, 0.0, np.nan))
        for mcol in metrics:
            if mcol not in w.columns:
                continue
            y = w[mcol].where(sel).to_numpy(dtype=float)
            eff = compare(y, exp_arr)
            if eff is not None:
                tests.append((bkey, mcol, eff))

    # Also test lag-2 HRV rebound for long runs (>= 8.4 mi)
    ok_pair2 = clean & clean.shift(2, fill_value=False)
    prev2_miles = w["run_miles"].fillna(0.0).shift(2)
    b_long2 = ok_pair2 & (prev2_miles >= 8.4)
    b_no2 = ok_pair2 & (prev2_miles <= 0.0)
    eff_long_lag2 = None
    if "hrv_dev" in w.columns:
        exp2 = np.where(b_long2, 1.0, np.where(b_no2, 0.0, np.nan))
        eff_long_lag2 = compare(w["hrv_dev"].where(b_long2 | b_no2).to_numpy(dtype=float), exp2)
        if eff_long_lag2 is not None:
            tests.append(("long_lag2", "hrv_dev", eff_long_lag2))

    qs = bh_fdr([t[2].p for t in tests])
    eff_map: dict[tuple[str, str], Any] = {}
    for (bkey, mcol, eff), q in zip(tests, qs):
        eff.q = q
        eff_map[(bkey, mcol)] = eff

    buckets_out: list[dict[str, Any]] = []
    for bkey, blabel, bfn in bucket_defs:
        m_all = ok_pair & bfn(prev_miles)
        m_win = m_all & in_win
        row_all: dict[str, Any] = {"n": int(m_all.sum())}
        row_win: dict[str, Any] = {"n": int(m_win.sum())}
        effects_out: dict[str, Any] = {}
        for mcol in metrics:
            if mcol in w.columns:
                va = w.loc[m_all, mcol].dropna()
                vw = w.loc[m_win, mcol].dropna()
                row_all[mcol] = _clean_float(float(va.median()), 2) if len(va) else None
                row_all[f"{mcol}_n"] = int(len(va))
                row_win[mcol] = _clean_float(float(vw.median()), 2) if len(vw) else None
                row_win[f"{mcol}_n"] = int(len(vw))
            eff = eff_map.get((bkey, mcol))
            if eff is not None:
                effects_out[mcol] = {
                    "diff": _clean_float(eff.diff, 2),
                    "ci": [_clean_float(eff.ci[0], 2), _clean_float(eff.ci[1], 2)],
                    "q": _clean_float(eff.q, 4),
                    "n_exp": eff.n_exp,
                    "n_ctl": eff.n_ctl,
                    "confidence": confidence(eff),
                }
        buckets_out.append(
            {
                "bucket": bkey,
                "label": blabel,
                "all_history": row_all,
                "window": row_win,
                "effects_vs_no_run": effects_out,
            }
        )

    # Pull existing lagged findings
    findings_used: list[dict[str, Any]] = []
    for fid in ("lag_long_run", "lag_hard_run", "lag_evening_run", "lag_run"):
        fobj = _find_finding(findings, fid)
        if fobj is not None:
            findings_used.append({"id": fobj.id, "confidence": fobj.confidence, "title": fobj.title, "text": fobj.text})

    # Rebound nights estimate for long runs
    rebound_nights = 2
    lag2_hrv_txt = ""
    if eff_long_lag2 is not None:
        lag2_hrv_txt = (
            f" Two nights after a >=8.4 mi run, overnight HRV shifts {eff_long_lag2.diff:+.1f} ms vs no-run nights "
            f"({fmt_ci(eff_long_lag2.ci, 1, ' ms')}, n={eff_long_lag2.n_exp}/{eff_long_lag2.n_ctl}, {fmt_q(eff_long_lag2.q)}), "
            f"indicating recovery rebounds by night +2."
        )

    long_hrv = eff_map.get(("long", "hrv_dev"))
    long_rhr = eff_map.get(("long", "rhr_dev"))
    med_hrv = eff_map.get(("medium", "hrv_dev"))
    short_hrv = eff_map.get(("short", "hrv_dev"))

    best_eff = long_hrv or med_hrv or short_hrv
    conf = confidence(best_eff) if best_eff is not None else "info"

    parts = []
    for b in buckets_out[1:]:
        ah = b["all_history"]
        eh = b["effects_vs_no_run"].get("hrv_dev")
        er = b["effects_vs_no_run"].get("rhr_dev")
        if eh:
            rhr_bit = f", RHR {er['diff']:+.1f} bpm" if er else ""
            parts.append(
                f"{b['label']} (n={eh['n_exp']} HRV nights): HRV {eh['diff']:+.1f} ms "
                f"({fmt_ci(eh['ci'], 1, ' ms')}, {fmt_q(eh['q'])}{rhr_bit})"
            )
        elif ah["n"] > 0:
            parts.append(f"{b['label']} (n={ah['n']}): median HRV dev {ah.get('hrv_dev')}")

    txt = (
        "Next-night recovery cost by run size on clean home nights (all history vs no-run nights): "
        + "; ".join(parts)
        + "."
        + lag2_hrv_txt
    )
    hard_f = _find_finding(findings, "lag_hard_run")
    if hard_f is not None and hard_f.confidence != "null" and hard_f.effect is not None:
        txt += f" Hard runs show a similar next-night recovery cost ({hard_f.title}: {hard_f.effect.diff:+.1f}, {fmt_q(hard_f.q)})."

    rec_ctx = {
        "buckets": buckets_out,
        "long_run_rebound_nights": rebound_nights,
        "long_lag2_hrv": (
            {
                "diff": _clean_float(eff_long_lag2.diff, 2),
                "ci": [_clean_float(eff_long_lag2.ci[0], 2), _clean_float(eff_long_lag2.ci[1], 2)],
                "q": _clean_float(eff_long_lag2.q, 4),
                "n_exp": eff_long_lag2.n_exp,
                "n_ctl": eff_long_lag2.n_ctl,
            }
            if eff_long_lag2 is not None
            else None
        ),
        "findings_used": findings_used,
    }

    details = []
    for b in buckets_out:
        ah, wn = b["all_history"], b["window"]
        details.append(
            f"{b['label']}: all-hist (n={ah['n']}) med HRV {ah.get('hrv_dev')} ms, RHR {ah.get('rhr_dev')} bpm, "
            f"stress {ah.get('sleep_stress_dev')}; window (n={wn['n']}) med HRV {wn.get('hrv_dev')} ms"
        )

    finding = Finding(
        id="train_recovery",
        module="training",
        title="Recovery cost scales with run distance (rebounds by night +2)",
        text=txt.strip(),
        confidence=conf,
        effect=best_eff,
        n_text=(f"n={best_eff.n_exp} vs {best_eff.n_ctl} clean home nights" if best_eff else "clean home nights"),
        q=best_eff.q if best_eff else None,
        direction="bad" if (best_eff is not None and best_eff.diff < 0 and conf in ("high", "medium")) else "neutral",
        actionable=True,
        details=details,
        extra={"no_headline": True},
    )
    return rec_ctx, finding


def _analyse_spikes_and_gaps(
    df: pd.DataFrame,
    runs: pd.DataFrame,
    today: dt.date,
    lookback_weeks: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], float | None, int, Finding]:
    mon_this = _monday_of(today)
    win_start = mon_this - dt.timedelta(weeks=lookback_weeks)

    # Weekly miles across all history
    wk_miles: dict[dt.date, float] = {}
    for row in runs.itertuples(index=False):
        wk_miles[row.week_start] = wk_miles.get(row.week_start, 0.0) + float(row.miles or 0.0)

    # Current ACWR of miles: last 7d (today incl) / (prior 28d / 4)
    d_7_lo = today - dt.timedelta(days=6)
    d_28_hi = today - dt.timedelta(days=7)
    d_28_lo = today - dt.timedelta(days=34)
    last7_mi = float(runs.loc[(runs["date_obj"] >= d_7_lo) & (runs["date_obj"] <= today), "miles"].sum())
    prev28_mi = float(runs.loc[(runs["date_obj"] >= d_28_lo) & (runs["date_obj"] <= d_28_hi), "miles"].sum())
    acwr_now = round(last7_mi / (prev28_mi / 4.0), 3) if prev28_mi > 0 else None

    # Weekly ACWR series over last 104 complete weeks
    starts_104 = [mon_this - dt.timedelta(weeks=104 - i) for i in range(104)]
    spike_week_set: set[dt.date] = set()
    weekly_acwr_104: list[dict[str, Any]] = []
    for ws in starts_104:
        mi = wk_miles.get(ws, 0.0)
        p4 = [wk_miles.get(ws - dt.timedelta(weeks=k), 0.0) for k in range(1, 5)]
        p4m = sum(p4) / 4.0
        ratio = (mi / p4m) if p4m > 0 else None
        is_spike = bool(ratio is not None and ratio > 1.3)
        if is_spike:
            spike_week_set.add(ws)
        weekly_acwr_104.append(
            {
                "week_start": ws.isoformat(),
                "miles": round(mi, 2),
                "prev4_mean": round(p4m, 2),
                "acwr": _clean_float(ratio, 2),
                "spike": is_spike,
            }
        )

    # Compute spike weeks across available run history for gap precursor checks
    hist_start = _monday_of(runs["date_obj"].min()) if not runs.empty else (mon_this - dt.timedelta(weeks=104))
    all_ws_hist = set(spike_week_set)
    w_scan = hist_start
    while w_scan < mon_this:
        mi = wk_miles.get(w_scan, 0.0)
        p4m = sum(wk_miles.get(w_scan - dt.timedelta(weeks=k), 0.0) for k in range(1, 5)) / 4.0
        if p4m > 0 and (mi / p4m) > 1.3:
            all_ws_hist.add(w_scan)
        w_scan += dt.timedelta(weeks=1)

    # Index df by date for tag & aftermath lookups
    df_d = df.copy()
    df_d["date_obj"] = pd.to_datetime(df_d["date"]).dt.date
    df_by_d = df_d.set_index("date_obj")

    def _followup_hit(ws: dt.date) -> bool | None:
        """Illness tag or an HRV night <= -8 ms within 10 days after the week ends (None when the 10 days are incomplete)."""
        w_end = ws + dt.timedelta(days=6)
        f_lo = w_end + dt.timedelta(days=1)
        f_hi = w_end + dt.timedelta(days=10)
        if f_hi > today:
            return None
        sub = df_by_d.loc[(df_by_d.index >= f_lo) & (df_by_d.index <= f_hi)]
        if sub.empty:
            return None
        ill = False
        if "ev_tags" in sub.columns:
            for t in sub["ev_tags"].dropna():
                if any(k in ("illness", "illness_like") for k in str(t).split(";")):
                    ill = True
        low_hrv = bool((sub["hrv_dev"] <= -8.0).any()) if "hrv_dev" in sub.columns else False
        return bool(ill or low_hrv)

    # base rate: same follow-up flag after NON-spike weeks that had running, last 104 weeks (control for the spike claim)
    ctl_hits = [_followup_hit(dt.date.fromisoformat(r["week_start"])) for r in weekly_acwr_104 if not r["spike"] and r["miles"] > 0]
    ctl_hits = [h for h in ctl_hits if h is not None]
    followup_base_pct = round(100.0 * sum(ctl_hits) / len(ctl_hits), 1) if ctl_hits else None
    followup_base_n = len(ctl_hits)

    # base rate for the gap-precursor claim: share of Mondays in history with a spike in that week or the 2 before
    n_mon = 0
    n_mon_spike = 0
    w_b = hist_start
    while w_b < mon_this:
        n_mon += 1
        if any((w_b - dt.timedelta(weeks=k)) in all_ws_hist for k in range(0, 3)):
            n_mon_spike += 1
        w_b += dt.timedelta(weeks=1)
    spike3w_base_pct = round(100.0 * n_mon_spike / n_mon, 1) if n_mon else None

    # zero-run weeks inside the window: how many overlap a travel / illness / festival / recovery tag
    zero_weeks_win = [mon_this - dt.timedelta(weeks=lookback_weeks - i) for i in range(lookback_weeks)
                      if wk_miles.get(mon_this - dt.timedelta(weeks=lookback_weeks - i), 0.0) <= 0.0]
    zero_explained = 0
    zero_causes: dict[str, int] = {}
    for zw in zero_weeks_win:
        sub = df_by_d.loc[(df_by_d.index >= zw) & (df_by_d.index <= zw + dt.timedelta(days=6))]
        tg: set[str] = set()
        if "ev_tags" in sub.columns:
            for t in sub["ev_tags"].dropna():
                for k in str(t).split(";"):
                    if k in CAUSE_TAG_SET:
                        tg.add(k)
        if "away" in sub.columns and (sub["away"] == 1).any():
            tg.add("travel")
        if tg:
            zero_explained += 1
            for k in tg:
                zero_causes[k] = zero_causes.get(k, 0) + 1

    # Window spike weeks and what followed within 10 days
    window_spikes: list[dict[str, Any]] = []
    for rec in weekly_acwr_104:
        ws = dt.date.fromisoformat(rec["week_start"])
        if ws >= win_start and rec["spike"]:
            w_end = ws + dt.timedelta(days=6)
            f_lo = w_end + dt.timedelta(days=1)
            f_hi = min(today, w_end + dt.timedelta(days=10))
            sub = df_by_d.loc[(df_by_d.index >= f_lo) & (df_by_d.index <= f_hi)]
            ill_tags = False
            for t in sub["ev_tags"].dropna() if "ev_tags" in sub.columns else []:
                if any(k in ("illness", "illness_like") for k in str(t).split(";")):
                    ill_tags = True
            low_ready = int((sub["readiness"] < 20).sum()) if "readiness" in sub.columns else 0
            low_hrv = int((sub["hrv_dev"] <= -8.0).sum()) if "hrv_dev" in sub.columns else 0
            window_spikes.append(
                {
                    "week_start": rec["week_start"],
                    "miles": rec["miles"],
                    "prev4_mean": rec["prev4_mean"],
                    "acwr": rec["acwr"],
                    "followup_illness_tag": ill_tags,
                    "followup_readiness_lt20_days": low_ready,
                    "followup_hrv_le_neg8_nights": low_hrv,
                    "followup_hit": _followup_hit(ws),
                }
            )
    spike_weeks_window_n = len(window_spikes)

    # Run-free gaps >= 7 run-free days across history
    dates_hist = sorted(set(runs["date_obj"].tolist()))
    gaps_out: list[dict[str, Any]] = []
    for i in range(1, len(dates_hist)):
        d0, d1 = dates_hist[i - 1], dates_hist[i]
        span = (d1 - d0).days
        run_free_days = span - 1
        if run_free_days < 7:
            continue
        sub = df_by_d.loc[(df_by_d.index > d0) & (df_by_d.index < d1)]
        tags: set[str] = set()
        if "ev_tags" in sub.columns:
            for t in sub["ev_tags"].dropna():
                for k in str(t).split(";"):
                    if k in CAUSE_TAG_SET:
                        tags.add(k)
        if "away" in sub.columns and (sub["away"] == 1).any():
            tags.add("travel")
        if "cal_travel" in sub.columns and (sub["cal_travel"] == 1).any():
            tags.add("travel")
        causes = sorted(tags) if tags else ["none"]
        explained = causes != ["none"]

        # Check if a spike week occurred in the 3 weeks before gap started
        m_d0 = _monday_of(d0)
        pre_weeks = [m_d0 - dt.timedelta(weeks=k) for k in range(0, 3)]
        preceded_by_spike = any(pw in all_ws_hist for pw in pre_weeks)
        gaps_out.append(
            {
                "last_run": d0.isoformat(),
                "next_run": d1.isoformat(),
                "days_between_runs": int(span),
                "run_free_days": int(run_free_days),
                "causes": causes,
                "explained": explained,
                "preceded_by_spike_3w": preceded_by_spike,
            }
        )

    n_gaps = len(gaps_out)
    n_explained = sum(1 for g in gaps_out if g["explained"])
    n_travel_ill = sum(1 for g in gaps_out if any(c in ("travel", "illness", "illness_like") for c in g["causes"]))
    unexplained = [g for g in gaps_out if not g["explained"]]
    n_unexp = len(unexplained)
    n_unexp_spike = sum(1 for g in unexplained if g["preceded_by_spike_3w"])
    unexp_spike_pct = round(100.0 * n_unexp_spike / n_unexp, 1) if n_unexp else None

    spikes_ctx = {
        "acwr_miles_now": acwr_now,
        "last_7d_miles": round(last7_mi, 2),
        "prev_28d_miles": round(prev28_mi, 2),
        "window_spike_weeks_n": spike_weeks_window_n,
        "window_spikes": window_spikes,
        "spikes_104w_n": len(spike_week_set),
        "gaps_summary": {
            "n_gaps_ge7_free_days": n_gaps,
            "n_explained": n_explained,
            "n_travel_or_illness": n_travel_ill,
            "n_unexplained": n_unexp,
            "n_unexplained_after_spike": n_unexp_spike,
            "share_unexplained_after_spike_pct": unexp_spike_pct,
        },
    }

    n_win_followup_hit = sum(
        1
        for s in window_spikes
        if s["followup_illness_tag"] or s["followup_readiness_lt20_days"] > 0 or s["followup_hrv_le_neg8_nights"] > 0
    )
    n_win_known = sum(1 for s in window_spikes if s.get("followup_hit") is not None)
    n_win_followup_hit = sum(1 for s in window_spikes if s.get("followup_hit"))
    spikes_ctx["followup_base_pct"] = followup_base_pct
    spikes_ctx["followup_base_n"] = followup_base_n
    spikes_ctx["spike3w_base_pct"] = spike3w_base_pct
    spikes_ctx["window_zero_weeks_n"] = len(zero_weeks_win)
    spikes_ctx["window_zero_weeks_explained"] = zero_explained
    spikes_ctx["window_zero_weeks_causes"] = zero_causes
    acwr_txt = f"{acwr_now:.2f}" if acwr_now is not None else "n/a"
    if n_unexp > 0 and unexp_spike_pct is not None and spike3w_base_pct is not None:
        cmp_word = ("more often than" if unexp_spike_pct >= spike3w_base_pct + 15 else
                    "less often than" if unexp_spike_pct <= spike3w_base_pct - 15 else "about as often as")
        unexp_txt = (
            f"Of {n_unexp} unexplained gaps, {n_unexp_spike} ({unexp_spike_pct:.0f}%) followed a weekly mileage spike (>1.3x prior 4-week mean) within 3 weeks; "
            f"a random 3-week stretch in your history contains a spike {spike3w_base_pct:.0f}% of the time, so gaps follow spikes {cmp_word} chance (no clear 'spike then gap' pattern)."
        )
    else:
        unexp_txt = "No unexplained >=7-day gaps in your history."
    if n_win_known and followup_base_pct is not None:
        fu_txt = (f"{n_win_followup_hit} of {n_win_known} window spike weeks were followed within 10 days by an illness-like tag or an HRV night <=-8 ms, "
                  f"versus {followup_base_pct:.0f}% after non-spike running weeks (n={followup_base_n}).")
    else:
        fu_txt = f"{spike_weeks_window_n} spike weeks in the window (follow-up not yet measurable)."
    zero_txt = (f"{zero_explained} of the {len(zero_weeks_win)} zero-run weeks in the window overlapped travel, festival, illness or recovery windows"
                + (f" ({', '.join(f'{k} {v}' for k, v in sorted(zero_causes.items()))})" if zero_causes else "") + ".") if zero_weeks_win else ""
    txt = (
        f"Current mileage acute:chronic ratio is {acwr_txt} ({last7_mi:.1f} mi in last 7 days vs {prev28_mi / 4.0:.1f} mi/wk prior 28d). "
        f"In the {lookback_weeks}-week window you had {spike_weeks_window_n} spike weeks (>1.3x prior 4-week average); {fu_txt} "
        f"{zero_txt} "
        f"Across your run history, you logged {n_gaps} run-free gaps >= 7 days: "
        f"{n_explained} overlapped travel/illness/event tags ({n_travel_ill} travel or illness/illness_like) and {n_unexp} had no tag. "
        f"{unexp_txt} Small-n descriptive pattern (lead)."
    )
    finding = Finding(
        id="train_spikes",
        module="training",
        title="Load spikes (>1.3x) and what precedes training gaps",
        text=txt,
        confidence="lead",
        n_text=f"n={spike_weeks_window_n} window spike weeks; {n_gaps} gaps in history",
        direction="bad" if (acwr_now is not None and acwr_now > 1.3) or spike_weeks_window_n >= 4 else "neutral",
        actionable=True,
        details=[
            f"{s['week_start']}: {s['miles']:.1f} mi (ACWR {s['acwr']:.2f}) -> 10d followup: "
            f"illness_tag={s['followup_illness_tag']}, ready<20={s['followup_readiness_lt20_days']}d, hrv<=-8={s['followup_hrv_le_neg8_nights']}n"
            for s in window_spikes
        ],
        extra={"no_headline": True},
    )
    return spikes_ctx, gaps_out, acwr_now, spike_weeks_window_n, finding


def _analyse_blocks(
    runs: pd.DataFrame,
    today: dt.date,
) -> tuple[dict[str, Any], Finding]:
    mon_this = _monday_of(today)
    wk_miles: dict[dt.date, float] = {}
    wk_runs: dict[dt.date, int] = {}
    for row in runs.itertuples(index=False):
        wk_miles[row.week_start] = wk_miles.get(row.week_start, 0.0) + float(row.miles or 0.0)
        wk_runs[row.week_start] = wk_runs.get(row.week_start, 0) + 1

    ok_ef = runs[(runs["hr_ok"] == True) & runs["ef"].notna()].copy()  # noqa: E712

    def _block_stats(w0: dt.date) -> dict[str, Any]:
        w_end = w0 + dt.timedelta(weeks=8) - dt.timedelta(days=1)
        wks = [w0 + dt.timedelta(weeks=i) for i in range(8)]
        ms = [wk_miles.get(w, 0.0) for w in wks]
        rs = [wk_runs.get(w, 0) for w in wks]
        sub_all = runs[(runs["date_obj"] >= w0) & (runs["date_obj"] <= w_end)]
        long_n = int((sub_all["miles"] >= 8.0).sum())
        bb = _boom_bust(ms, min_prev=0.0)
        acwrs = []
        for w in wks:
            p4m = sum(wk_miles.get(w - dt.timedelta(weeks=k), 0.0) for k in range(1, 5)) / 4.0
            if p4m > 0:
                acwrs.append(wk_miles.get(w, 0.0) / p4m)
        sub_ok = ok_ef[(ok_ef["date_obj"] >= w0) & (ok_ef["date_obj"] <= w_end)]
        f2 = sub_ok[sub_ok["date_obj"] < w0 + dt.timedelta(weeks=2)]["ef"]
        l2 = sub_ok[sub_ok["date_obj"] >= w0 + dt.timedelta(weeks=6)]["ef"]
        ef_start = float(f2.median()) if len(f2) else None
        ef_end = float(l2.median()) if len(l2) else None
        ef_diff = (ef_end - ef_start) if (ef_start is not None and ef_end is not None) else None
        ef_pct = (100.0 * ef_diff / ef_start) if (ef_diff is not None and ef_start) else None
        return {
            "start": w0.isoformat(),
            "end": w_end.isoformat(),
            "n_hr_ok": int(len(sub_ok)),
            "n_first2": int(len(f2)),
            "n_last2": int(len(l2)),
            "ef_start": _clean_float(ef_start, 5),
            "ef_end": _clean_float(ef_end, 5),
            "ef_change": _clean_float(ef_diff, 5),
            "ef_change_pct": _clean_float(ef_pct, 1),
            "mean_miles_wk": round(float(np.mean(ms)), 1),
            "runs_per_wk": round(float(np.mean(rs)), 2),
            "long_runs": long_n,
            "boom_bust_pct": _clean_float(bb, 1),
            "max_acwr_wk": _clean_float(max(acwrs), 2) if acwrs else None,
        }

    cands: list[dict[str, Any]] = []
    w = _monday_of(ok_ef["date_obj"].min()) if not ok_ef.empty else mon_this
    while w + dt.timedelta(weeks=8) <= mon_this:
        st = _block_stats(w)
        if st["n_hr_ok"] >= 8 and st["n_first2"] >= 2 and st["n_last2"] >= 2 and st["ef_change"] is not None:
            cands.append(st)
        w += dt.timedelta(weeks=1)

    pos = sorted([c for c in cands if c["ef_change"] > 0], key=lambda x: x["ef_change"], reverse=True)
    best2: list[dict[str, Any]] = []
    for c in pos:
        c0 = dt.date.fromisoformat(c["start"])
        c1 = dt.date.fromisoformat(c["end"])
        overlap = False
        for b in best2:
            b0 = dt.date.fromisoformat(b["start"])
            b1 = dt.date.fromisoformat(b["end"])
            if not (c1 < b0 or c0 > b1):
                overlap = True
                break
        if not overlap:
            best2.append(c)
        if len(best2) >= 2:
            break

    best_starts = {b["start"] for b in best2}
    others = [c for c in cands if c["start"] not in best_starts]

    def _med_key(lst: list[dict[str, Any]], key: str, nd: int = 1) -> float | None:
        vals = [x[key] for x in lst if x.get(key) is not None]
        return _clean_float(float(np.median(vals)), nd) if vals else None

    other_med = {
        "n_windows": len(others),
        "mean_miles_wk": _med_key(others, "mean_miles_wk", 1),
        "runs_per_wk": _med_key(others, "runs_per_wk", 2),
        "long_runs": _med_key(others, "long_runs", 1),
        "boom_bust_pct": _med_key(others, "boom_bust_pct", 1),
        "max_acwr_wk": _med_key(others, "max_acwr_wk", 2),
        "ef_change_pct": _med_key(others, "ef_change_pct", 1),
    }

    current_8w = _block_stats(mon_this - dt.timedelta(weeks=8))

    blocks_ctx = {
        "qualifying_windows_n": len(cands),
        "best_blocks": best2,
        "other_windows_median": other_med,
        "current_8w": current_8w,
    }

    if best2:
        b_strs = [
            f"{b['start']}..{b['end']} (EF {b['ef_change_pct']:+.1f}%, {b['mean_miles_wk']:.1f} mi/wk, "
            f"{b['runs_per_wk']:.1f} runs/wk, {b['long_runs']} long runs, boom-bust {b['boom_bust_pct']}%)"
            for b in best2
        ]
        txt = (
            f"Across {len(cands)} qualifying 8-week training blocks (>=8 hr_ok runs), your top {len(best2)} "
            f"non-overlapping aerobic-gain blocks were: " + "; ".join(b_strs) + ". "
            f"Compared to the median of other qualifying blocks ({other_med['mean_miles_wk']} mi/wk, "
            f"{other_med['runs_per_wk']} runs/wk, {other_med['long_runs']} long runs, boom-bust {other_med['boom_bust_pct']}%, "
            f"max ACWR {other_med['max_acwr_wk']}), your current 8 complete weeks ({current_8w['start']}..{current_8w['end']}) "
            f"sit at {current_8w['mean_miles_wk']:.1f} mi/wk, {current_8w['runs_per_wk']:.1f} runs/wk, "
            f"{current_8w['long_runs']} long runs, boom-bust {current_8w['boom_bust_pct']}%, max ACWR {current_8w['max_acwr_wk']}. "
            f"Descriptive lead (n={len(best2)} blocks)."
        )
    else:
        txt = f"Too few qualifying 8-week blocks with >=8 hr_ok runs (n={len(cands)})."

    finding = Finding(
        id="train_blocks",
        module="training",
        title="Your best historical 8-week training blocks",
        text=txt,
        confidence="lead",
        n_text=f"n={len(best2)} top blocks out of {len(cands)} qualifying 8-week windows",
        direction="neutral",
        actionable=False,
        extra={"no_headline": True},
    )
    return blocks_ctx, finding


def _analyse_vo2(
    runs: pd.DataFrame,
    today: dt.date,
) -> tuple[list[dict[str, Any]], dict[str, Any], Finding]:
    vdf = runs.dropna(subset=["vo2max"]).sort_values(["date_obj", "start"] if "start" in runs.columns else ["date_obj"]).copy()
    if vdf.empty:
        return (
            [],
            {"current": None, "peak": None, "peak_month": None},
            Finding(
                id="train_vo2",
                module="training",
                title="Estimated VO2max",
                text="No Garmin VO2max values present in runs data (n=0).",
                confidence="info",
                n_text="n=0",
                extra={"no_headline": True},
            ),
        )

    vdf["month"] = vdf["date"].dt.strftime("%Y-%m")
    # Last value of each month
    by_m = vdf.groupby("month", sort=True)["vo2max"].last()
    cut_12m = (today - dt.timedelta(days=365)).strftime("%Y-%m")
    recent_m = by_m[by_m.index >= cut_12m].tail(12)
    vo2_list = [{"month": str(m), "vo2": round(float(v), 1)} for m, v in recent_m.items()]

    peak_idx = vdf["vo2max"].idxmax()
    peak_val = round(float(vdf.loc[peak_idx, "vo2max"]), 1)
    peak_date = vdf.loc[peak_idx, "date_obj"].isoformat()
    curr_val = round(float(vdf["vo2max"].iloc[-1]), 1)
    curr_date = vdf["date_obj"].iloc[-1].isoformat()

    first_12 = vo2_list[0] if vo2_list else None
    delta_txt = (
        f" ({curr_val - first_12['vo2']:+.1f} since {first_12['month']})"
        if first_12 and len(vo2_list) >= 2
        else ""
    )
    txt = (
        f"Garmin estimated VO2max is {curr_val:.1f} as of {curr_date}{delta_txt}, "
        f"versus an all-time peak of {peak_val:.1f} on {peak_date} (n={len(vdf)} runs with VO2max across {len(by_m)} months). "
        f"Watch-model estimate, not a lab test."
    )
    finding = Finding(
        id="train_vo2",
        module="training",
        title="Estimated VO2max trajectory",
        text=txt,
        confidence="info",
        n_text=f"n={len(vdf)} runs ({len(vo2_list)} recent months)",
        direction="neutral",
        actionable=False,
        details=[f"{r['month']}: {r['vo2']:.1f}" for r in vo2_list],
        extra={"no_headline": True},
    )
    return vo2_list, {"current": curr_val, "current_date": curr_date, "peak": peak_val, "peak_date": peak_date}, finding


# ------------------------------------------------------------------ plan builder & coaching context
def _parse_sick_status(sick_text: str | None) -> str:
    if not sick_text:
        return "clear"
    first = str(sick_text).strip().splitlines()[0].upper()
    if "LIKELY" in first:
        return "likely"
    if "WATCH" in first:
        return "watch"
    return "clear"


def _build_plan_ctx(
    today: dt.date,
    plan_weeks: int,
    goal_text: str | None,
    runs: pd.DataFrame,
    consistency: dict[str, Any],
    spikes_ctx: dict[str, Any],
    recovery_ctx: dict[str, Any],
    zone_floors: list[int],
    full_ctx: dict[str, Any] | None,
    findings: list[Finding] | None,
    refresh_calendar: bool,
    warnings: list[str],
) -> dict[str, Any]:
    from .. import trainplan  # lazy import by contract

    mon_this = _monday_of(today)
    goal = trainplan.parse_goal(goal_text, today)

    # Done this week (Mon..today inclusive)
    this_wk_runs = runs[(runs["date_obj"] >= mon_this) & (runs["date_obj"] <= today)]
    done_this_week: dict[dt.date, float] = {}
    for row in this_wk_runs.itertuples(index=False):
        done_this_week[row.date_obj] = round(done_this_week.get(row.date_obj, 0.0) + float(row.miles or 0.0), 2)

    prev_weeks = [float(m) for m in consistency.get("last8_miles", [])]
    while len(prev_weeks) < 8:
        prev_weeks.insert(0, 0.0)

    # Longest run in last 8 weeks & latest long run >= 8.0 mi
    rec_8w = runs[(runs["date_obj"] >= today - dt.timedelta(days=56)) & (runs["date_obj"] <= today)]
    longest_recent = float(rec_8w["miles"].max()) if not rec_8w.empty else 0.0
    long_all = runs[runs["miles"] >= 8.0]
    last_long = float(long_all["miles"].iloc[-1]) if not long_all.empty else None

    # Recovery status & debt
    rec_today = ((full_ctx or {}).get("recovery") or {}).get("today") or {}
    sick_txt = rec_today.get("sick") or ""
    status = _parse_sick_status(sick_txt)
    band = str(rec_today.get("band") or "unknown")
    debt_raw = rec_today.get("debt")
    debt = float(debt_raw) if debt_raw is not None and not (isinstance(debt_raw, float) and math.isnan(debt_raw)) else None

    # Cutback frequency: 3 if debt >= 50 or prev_weeks shows ACWR > 1.3
    recent_acwr_hi = False
    if len(prev_weeks) >= 5:
        p4_last = sum(prev_weeks[-5:-1]) / 4.0
        if p4_last > 0 and (prev_weeks[-1] / p4_last) > 1.3:
            recent_acwr_hi = True
    cutback_every = 3 if ((debt is not None and debt >= 50.0) or recent_acwr_hi) else 4

    # Easy / quality pace text from ctx["fitness"]["economy"]
    econ_list = ((full_ctx or {}).get("fitness") or {}).get("economy") or []
    p_easy_val = None
    p_qual_val = None
    for row in reversed(econ_list):
        if p_easy_val is None and row.get("pace_135_145") is not None:
            p_easy_val = float(row["pace_135_145"])
        if p_qual_val is None and row.get("pace_155_165") is not None:
            p_qual_val = float(row["pace_155_165"])
    ok_p150 = runs.loc[runs["hr_ok"] == True, "pace150"].dropna()  # noqa: E712
    med_p150 = float(ok_p150.tail(20).median()) if len(ok_p150) else 8.6
    if p_easy_val is None:
        p_easy_val = med_p150 + 0.2
    if p_qual_val is None:
        p_qual_val = med_p150 - 0.35

    easy_hr_cap = int(zone_floors[3]) - 4  # 149 - 4 = 145
    easy_pace_txt = _pace_range_str(p_easy_val, -10.0, 45.0)
    quality_pace_txt = f"{_pace_range_str(p_qual_val, -10.0, 10.0)}, HR 150-162"

    late_event_dates, cal_note = _load_upcoming_late_events(today, refresh_calendar, warnings)

    inp = trainplan.PlanInputs(
        today=today,
        plan_weeks=int(plan_weeks),
        base_miles=float(consistency["last4_mean"]),
        done_this_week=done_this_week,
        prev_weeks=prev_weeks,
        peak_52w=float(consistency["peak_52w"]),
        longest_recent_run=round(longest_recent, 2),
        last_long_run=round(last_long, 2) if last_long is not None else None,
        goal=goal,
        status=status,
        debt=debt,
        late_event_dates=late_event_dates,
        cutback_every=cutback_every,
        easy_hr_cap=easy_hr_cap,
        easy_pace_txt=easy_pace_txt,
        quality_pace_txt=quality_pace_txt,
    )
    plan = trainplan.generate_plan(inp)

    # Dynamic today guidance (rule-based, no hardcoded dates)
    ran_today_mi = done_this_week.get(today, 0.0)
    debt_str = f"{debt:.0f}/100" if debt is not None else "n/a"
    if status == "likely":
        headline = f"Sick check LIKELY ({band}, debt {debt_str}): protect recovery"
        if ran_today_mi > 0:
            do_txt = (
                f"You already logged {ran_today_mi:.1f} mi today; shut it down for the rest of the day, "
                f"hydrate, and aim for early lights-out. Take tomorrow off unless tomorrow's sick check reads CLEAR "
                f"(if CLEAR, at most 30-40 min easy under HR {easy_hr_cap}); hold Sunday's long run only if CLEAR by Saturday night, "
                f"otherwise cap it at 5-6 mi easy."
            )
        else:
            do_txt = (
                f"Rest day (or <=30 min easy walk/jog only). Skip hard or long runs until two CLEAR mornings; "
                f"Sunday long run only if CLEAR by Saturday night, else 5-6 mi easy."
            )
        why_today = f"Today's sick check reads LIKELY with recovery band '{band}' and debt {debt_str}."
    elif status == "watch" or (debt is not None and debt >= 50.0):
        headline = f"Caution ({status.upper()}, {band}, debt {debt_str}): easy only"
        if ran_today_mi > 0:
            do_txt = (
                f"You already ran {ran_today_mi:.1f} mi today; keep the rest of the day easy and prioritize sleep. "
                f"Keep upcoming days easy under HR {easy_hr_cap} until status clears and debt drops under 50."
            )
        else:
            do_txt = f"Easy running only (under HR {easy_hr_cap}) or rest; skip quality work and cap long runs at <=8 mi."
        why_today = f"Sick check is {status.upper()} with recovery band '{band}' (debt {debt_str})."
    else:
        headline = f"Clear ({band}, debt {debt_str}): follow the schedule"
        if ran_today_mi > 0:
            do_txt = f"Today's {ran_today_mi:.1f} mi run is in the books; recover well and stay on the weekly plan."
        else:
            do_txt = f"Green light for today's prescribed session; keep easy runs under HR {easy_hr_cap}."
        why_today = f"Sick check is CLEAR and recovery debt is {debt_str}."

    this_week_lines: list[str] = []
    if plan.get("weeks"):
        w1 = plan["weeks"][0]
        this_week_lines.append(trainplan.week_row_text(w1))
        for d in w1.get("days", []):
            mi_s = f"{d['miles']:.1f} mi" if d.get("miles") else "0 mi"
            note_s = f" — {d['note']}" if d.get("note") else ""
            this_week_lines.append(f"{d['dow']} {d['date']}: {d['type']} ({mi_s}) {d.get('label', '')}{note_s}".strip())

    adapt_rules = [
        "Sick check WATCH -> easy running only that day (no quality, no long > 8 mi).",
        "Sick check LIKELY -> rest or <= 30 min easy walk/jog; no hard or long runs until two CLEAR mornings.",
        "Recovery debt >= 50 (strained) -> swap quality for easy and cut the long run by 25%.",
        "Recovery debt >= 75 (depleted) -> take a full rest day.",
        "Overnight HRV 10+ ms below usual two mornings in a row -> swap quality for easy or rest.",
        "Time in bed < 7.0 h -> skip quality work that day.",
        "Day after a late calendar event (starts >= 20:00 or ends >= 21:30) -> keep run short (<= 4-5 mi) and easy, or rest; do not make the miles up.",
        "After any long run >= 8.4 mi -> next day is rest or <= 3.5 mi easy (never quality).",
        "Missed 3+ days for illness -> restart at 50% weekly miles for one week, then resume <= 10%/wk ramp.",
        "Missed a full week -> repeat the prior week's mileage before ramping.",
        "Weekly mileage ACWR > 1.3 -> hold weekly miles flat until the 4-week base catches up.",
        "Pain that alters your gait -> stop running and evaluate (injury triage is yours, not Aura's).",
    ]

    # Heat rule grounded in local weather findings when available
    wx_dec = _find_finding(findings, "wx_run_decoupling")
    wx_dew = _find_finding(findings, "wx_run_dew")
    wx_bits: list[str] = []
    if wx_dec is not None and wx_dec.effect is not None and wx_dec.confidence != "null":
        wx_bits.append(
            f"dew point >= 60°F shifts second-half HR drift by {wx_dec.effect.diff:+.1f} pp on 40+ min runs "
            f"({wx_dec.n_text}, {fmt_q(wx_dec.q)})"
        )
    if wx_dew is not None and wx_dew.effect is not None and wx_dew.confidence != "null":
        sec_s = (wx_dew.extra or {}).get("pace_shift_sec_per_mi")
        sec_bit = f" (~{abs(sec_s):.0f} sec/mi slower at the same HR)" if sec_s is not None else ""
        wx_bits.append(f"slows running economy by {wx_dew.effect.diff:+.1f}%{sec_bit} ({wx_dew.n_text})")
    wx_lead = (f"In your local weather data, {' and '.join(wx_bits)}. ") if wx_bits else ""
    heat_rule = (
        f"{wx_lead}"
        f"Rule: in warm or humid conditions (dew point >= 60°F), pace easy runs by HR (<= {easy_hr_cap} bpm) rather than watch pace; "
        f"at dew >= 65°F trim the long run 10-15% or split into run/walk, start early, and hydrate; "
        f"during hot summer stretches run quality sessions by effort or on a treadmill."
    )

    # Why bullets computed from findings/ctx when available, otherwise phrased generically
    n_sp = spikes_ctx.get("window_spike_weeks_n", 0)
    gs = spikes_ctx.get("gaps_summary", {})
    rhy_f = _find_finding(findings, "rhythm_dow_effects")
    rhy_rows = ((full_ctx or {}).get("rhythm") or {}).get("dow") or []
    scored_rhy = [r for r in rhy_rows if r.get("score") is not None]
    if len(scored_rhy) >= 2:
        worst_d = min(scored_rhy, key=lambda r: r["score"])
        best_d = max(scored_rhy, key=lambda r: r["score"])
        rhy_detail = (
            f"your weekly rhythm shows the night after {worst_d['dow']} as weakest (score {worst_d['score']:.0f}) "
            f"and the night after {best_d['dow']} as strongest (score {best_d['score']:.0f}"
            + (f", {rhy_f.n_text}" if rhy_f and rhy_f.n_text else "")
            + ")"
        )
    else:
        rhy_detail = "Sunday morning separates the long run from Saturday night and aligns recovery with the start of the week"

    long_bkt = next((b for b in (recovery_ctx.get("buckets") or []) if b.get("bucket") == "long"), None)
    long_hrv_e = ((long_bkt or {}).get("effects_vs_no_run") or {}).get("hrv_dev")
    long_str_e = ((long_bkt or {}).get("effects_vs_no_run") or {}).get("sleep_stress_dev")
    if long_hrv_e and long_hrv_e.get("confidence") not in (None, "null"):
        str_part = f" and shifts sleep stress {long_str_e['diff']:+.1f}" if (long_str_e and long_str_e.get("confidence") not in (None, "null")) else ""
        long_why = (
            f"Easy/rest Monday after long runs >= 8.4 mi: in your clean-home data, runs >= 8.4 mi shift next-night HRV "
            f"by {long_hrv_e['diff']:+.1f} ms{str_part} (n={long_hrv_e['n_exp']} vs {long_hrv_e['n_ctl']}, "
            f"{fmt_q(long_hrv_e.get('q'))}, {long_hrv_e['confidence']} confidence), rebounding by night +2."
        )
    else:
        long_why = (
            "Easy/rest Monday after long runs >= 8.4 mi: longer runs carry higher next-night recovery cost and typically rebound by night +2."
        )

    hard_f = _find_finding(findings, "lag_hard_run")
    if hard_f and hard_f.effect and hard_f.confidence != "null":
        hard_why = (
            f"At most 1 quality session/wk (Wednesday, only in non-cutback weeks from week 3): keeps hard time near the 80/20 limit "
            f"and avoids stacking hard-run recovery cost ({hard_f.title}: {hard_f.effect.diff:+.1f}, {fmt_q(hard_f.q)}, {hard_f.confidence} confidence) next to the long run."
        )
    else:
        hard_why = (
            "At most 1 quality session/wk (Wednesday, only in non-cutback weeks from week 3): keeps hard time near the 80/20 limit "
            "and avoids stacking hard-session recovery cost next to the long run."
        )

    cal_f = _find_finding(findings, "cal_late")
    if cal_f and cal_f.effect and cal_f.confidence != "null":
        if (cal_f.extra or {}).get("outcome") == "bed_shift_min":
            cal_detail = f"shift your bedtime ~{abs(cal_f.effect.diff):.0f} min later ({cal_f.n_text}, {fmt_q(cal_f.q)}, {cal_f.confidence} confidence)"
        else:
            cal_detail = f"affect next-night recovery ({cal_f.title}: {cal_f.effect.diff:+.1f}, {cal_f.n_text}, {fmt_q(cal_f.q)}, {cal_f.confidence} confidence)"
        cal_why = f"Late-event cap (<= 4-5 mi easy next day): calendar events starting >= 20:00 {cal_detail}."
    else:
        cal_why = "Late-event cap (<= 4-5 mi easy next day): late evening events cut into sleep and recovery, so next-day training stays short and easy."

    why_bullets = [
        f"<= 10%/wk ramp cap + cutback every {cutback_every} weeks: your last {consistency['complete_weeks']} weeks showed "
        f"{consistency.get('boom_bust_pct')}% average week-to-week swings ({consistency.get('boom_bust_active_pct')}% across weeks you trained) and {n_sp} jumps above 1.3x the prior 4 weeks. "
        f"Honest caveat: your own history does not show those jumps leading to run gaps or illness more than chance "
        f"({gs.get('n_unexplained_after_spike', 0)}/{gs.get('n_unexplained', 0)} unexplained >=7d gaps followed a spike vs {spikes_ctx.get('spike3w_base_pct')}% base rate; lead), "
        f"so the cap is the standard safe default and a way to end the stop-start pattern, not a proven personal injury trigger.",
        f"Long run on Sunday: {rhy_detail}, so Sunday morning protects recovery.",
        long_why,
        hard_why,
        cal_why,
    ]

    targets = {
        "easy_hr_cap": easy_hr_cap,
        "easy_pace": easy_pace_txt,
        "quality": quality_pace_txt,
        "long_run": f"Sunday morning, <= {easy_hr_cap} bpm (aim 135-{easy_hr_cap} bpm, ease off in humidity)",
    }

    return {
        "goal": goal.label,
        "plan": plan,
        "start": plan.get("start_monday"),
        "weeks": len(plan.get("weeks", [])),
        "base_miles": round(float(consistency["last4_mean"]), 2),
        "today": {
            "date": today.isoformat(),
            "headline": headline,
            "do": do_txt,
            "why": why_today,
        },
        "this_week": this_week_lines,
        "adapt_rules": adapt_rules,
        "heat_rule": heat_rule,
        "targets": targets,
        "why": why_bullets,
        "calendar_note": cal_note,
        "violations": list(plan.get("violations", [])),
        "disclaimer": "Coaching suggestion from your own data, not medical advice.",
    }


def export_plan(
    ctx_training: dict[str, Any],
    out_dir: str | Path,
    include_ics: bool = False,
) -> dict[str, str]:
    """Export training plan markdown (and optional .ics) with 0600 permissions.

    Does not run automatically inside run().
    """
    from .. import trainplan  # lazy import

    plan_ctx = ctx_training.get("plan") or {}
    plan = plan_ctx.get("plan")
    if not isinstance(plan, dict) or not plan.get("weeks"):
        raise ValueError("ctx_training['plan']['plan'] is missing or empty")

    asof = (ctx_training.get("params") or {}).get("asof") or dt.date.today().isoformat()
    today = _as_date(asof)
    goal = trainplan.parse_goal(plan_ctx.get("goal"), today)
    inp_stub = trainplan.PlanInputs(
        today=today,
        plan_weeks=int(plan_ctx.get("weeks") or len(plan["weeks"])),
        base_miles=float(plan_ctx.get("base_miles") or 0.0),
        done_this_week={},
        prev_weeks=[],
        peak_52w=float((ctx_training.get("consistency") or {}).get("peak_52w") or 0.0),
        longest_recent_run=float((ctx_training.get("consistency") or {}).get("longest_run_mi") or 0.0),
        last_long_run=None,
        goal=goal,
        easy_hr_cap=int((plan_ctx.get("targets") or {}).get("easy_hr_cap") or 145),
        easy_pace_txt=str((plan_ctx.get("targets") or {}).get("easy_pace") or "8:45-9:30/mi"),
        quality_pace_txt=str((plan_ctx.get("targets") or {}).get("quality") or ""),
    )
    extra = {
        "today": plan_ctx.get("today"),
        "this_week": plan_ctx.get("this_week"),
        "adapt_rules": plan_ctx.get("adapt_rules"),
        "heat_rule": plan_ctx.get("heat_rule"),
        "targets": plan_ctx.get("targets"),
        "why": plan_ctx.get("why"),
    }
    out_p = Path(out_dir)
    out_p.mkdir(mode=0o700, parents=True, exist_ok=True)
    md_path = out_p / f"training-plan-{asof}.md"
    md_text = trainplan.plan_to_markdown(plan, inp_stub, extra=extra)
    md_path.write_text(md_text, encoding="utf-8")
    os.chmod(md_path, 0o600)
    written = {"markdown": str(md_path)}

    if include_ics:
        ics_path = out_p / f"training-plan-{asof}.ics"
        ics_text = trainplan.plan_to_ics(plan)
        ics_path.write_text(ics_text, encoding="utf-8", newline="")
        os.chmod(ics_path, 0o600)
        written["ics"] = str(ics_path)
    return written


# ------------------------------------------------------------------ main entry point
def run(
    df: pd.DataFrame,
    runs_analysed: pd.DataFrame | None = None,
    wx_daily: pd.DataFrame | None = None,
    findings: list[Finding] | None = None,
    ctx: dict[str, Any] | None = None,
    lookback_weeks: int = 26,
    plan_weeks: int = 12,
    goal_text: str | None = None,
    today: dt.date | dt.datetime | str | None = None,
    refresh_calendar: bool = False,
    runs_json: Any = None,
) -> tuple[list[Finding], dict[str, Any]]:
    """Run full training analysis and coaching plan generation. Never raises."""
    _ = wx_daily  # weather runs come from ctx["weather"]["runs"]; parameter retained for contract compatibility
    warnings: list[str] = []
    notes: list[str] = ["Garmin race predictor estimates are not present in the local data export."]
    out_findings: list[Finding] = []

    if today is not None:
        asof = _as_date(today)
    elif df is not None and not df.empty and "date" in df.columns:
        asof = _as_date(pd.to_datetime(df["date"]).max())
    else:
        asof = dt.date.today()

    mon_this = _monday_of(asof)
    win_start = mon_this - dt.timedelta(weeks=int(lookback_weeks))

    try:
        runs = _load_runs(runs_json, runs_analysed, asof)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"failed to load runs: {type(exc).__name__}: {exc}")
        runs = pd.DataFrame()

    zone_floors = _load_zone_floors()
    zones_map = _load_activity_zones()

    # 1. Volume & consistency
    consistency: dict[str, Any] = {}
    weekly: list[dict[str, Any]] = []
    weekly_context: list[dict[str, Any]] = []
    try:
        if not runs.empty:
            consistency, weekly, weekly_context, f_vol = _analyse_volume(runs, asof, int(lookback_weeks), zones_map)
            out_findings.append(f_vol)
        else:
            warnings.append("no runs available for volume analysis")
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"volume analysis failed: {type(exc).__name__}: {exc}")

    # 2. Long runs
    long_runs: list[dict[str, Any]] = []
    long_summary: dict[str, Any] = {}
    try:
        if not runs.empty:
            long_runs, long_summary, f_long = _analyse_long_runs(runs, asof, int(lookback_weeks), weekly)
            out_findings.append(f_long)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"long-run analysis failed: {type(exc).__name__}: {exc}")

    # 3. Intensity
    intensity_ctx: dict[str, Any] = {}
    all_runs_intensity: dict[str, Any] = {}
    try:
        if not runs.empty:
            intensity_ctx, all_runs_intensity, f_int = _analyse_intensity(
                runs, asof, int(lookback_weeks), zones_map, zone_floors, weekly
            )
            out_findings.append(f_int)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"intensity analysis failed: {type(exc).__name__}: {exc}")

    # 4. Economy
    economy_ctx: dict[str, Any] = {"monthly": [], "slope_sec_per_month": None, "ci": [None, None], "best12": None, "season_match": {}}
    try:
        if not runs.empty:
            economy_ctx, f_econ = _analyse_economy(runs, asof, int(lookback_weeks), ctx)
            out_findings.append(f_econ)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"economy analysis failed: {type(exc).__name__}: {exc}")

    # 5. HR drift / decoupling
    drift_ctx: dict[str, Any] = {}
    try:
        if not runs.empty:
            drift_ctx, f_drift = _analyse_drift(runs, asof, int(lookback_weeks), ctx, findings)
            out_findings.append(f_drift)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"drift analysis failed: {type(exc).__name__}: {exc}")

    # 6. Cadence
    cadence_ctx: dict[str, Any] = {}
    try:
        if not runs.empty:
            cadence_ctx, f_cad = _analyse_cadence(runs, asof, int(lookback_weeks))
            out_findings.append(f_cad)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"cadence analysis failed: {type(exc).__name__}: {exc}")

    # 7. Recovery response
    recovery_ctx: dict[str, Any] = {"buckets": [], "findings_used": []}
    try:
        if df is not None and not df.empty:
            recovery_ctx, f_rec = _analyse_recovery(df, asof, int(lookback_weeks), findings)
            out_findings.append(f_rec)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"recovery analysis failed: {type(exc).__name__}: {exc}")

    # 8. Load spikes & gaps
    spikes_ctx: dict[str, Any] = {}
    gaps_list: list[dict[str, Any]] = []
    acwr_now: float | None = None
    spike_weeks_n: int = 0
    try:
        if not runs.empty and df is not None and not df.empty:
            spikes_ctx, gaps_list, acwr_now, spike_weeks_n, f_spk = _analyse_spikes_and_gaps(
                df, runs, asof, int(lookback_weeks)
            )
            out_findings.append(f_spk)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"spikes/gaps analysis failed: {type(exc).__name__}: {exc}")

    # 9. Best blocks
    blocks_ctx: dict[str, Any] = {}
    try:
        if not runs.empty:
            blocks_ctx, f_blk = _analyse_blocks(runs, asof)
            out_findings.append(f_blk)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"best-blocks analysis failed: {type(exc).__name__}: {exc}")

    # 10. VO2max
    vo2_list: list[dict[str, Any]] = []
    vo2_meta: dict[str, Any] = {}
    try:
        if not runs.empty:
            vo2_list, vo2_meta, f_vo2 = _analyse_vo2(runs, asof)
            out_findings.append(f_vo2)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"vo2max analysis failed: {type(exc).__name__}: {exc}")

    # 11. Headline & Verdict
    prim_int = intensity_ctx.get("primary_hr_ok") or {}
    headline = {
        "asof": asof.isoformat(),
        "window_start": win_start.isoformat(),
        "window_end": asof.isoformat(),
        "complete_weeks": int(consistency.get("complete_weeks", lookback_weeks)),
        "total_miles_complete_weeks": consistency.get("total_miles_complete_weeks", 0.0),
        "mean_weekly_miles": consistency.get("mean_weekly_miles", 0.0),
        "median_weekly_miles": consistency.get("median_weekly_miles", 0.0),
        "last4_mean": consistency.get("last4_mean", 0.0),
        "current_week_miles_so_far": consistency.get("current_week_miles_so_far", 0.0),
        "runs_in_window": int(consistency.get("runs_in_window", 0)),
        "runs_per_week": consistency.get("runs_per_week", 0.0),
        "weeks_zero_runs": int(consistency.get("weeks_zero_runs", 0)),
        "longest_run_mi": consistency.get("longest_run_mi", 0.0),
        "longest_run_date": consistency.get("longest_run_date"),
        "runs_ge_8mi": int(consistency.get("runs_ge_8mi", 0)),
        "peak_week_miles": consistency.get("peak_week_miles", 0.0),
        "peak_week_start": consistency.get("peak_week_start"),
        "longest_gap_days": int(consistency.get("longest_gap_days", 0)),
        "acwr_miles_now": acwr_now,
        "spike_weeks": int(spike_weeks_n),
        "easy_share_pct": prim_int.get("easy_share_pct"),
        "steady_share_pct": prim_int.get("steady_share_pct"),
        "hard_share_pct": prim_int.get("hard_share_pct"),
        "pct_below_z4": prim_int.get("pct_below_z4"),
        "zone_runs_n": int(prim_int.get("n", 0)),
    }

    # Compose 4-6 sentence plain-English verdict
    v_sentences: list[str] = []
    if consistency:
        l4_str = ", ".join(f"{m:.1f}" for m in consistency.get("last4_miles", []))
        v_sentences.append(
            f"Over the last {headline['complete_weeks']} complete weeks you averaged {headline['mean_weekly_miles']:.1f} mi/wk "
            f"(median {headline['median_weekly_miles']:.1f} mi/wk, {headline['runs_per_week']:.2f} runs/wk), "
            f"with your last 4 complete weeks swinging {l4_str} mi around a {headline['last4_mean']:.1f} mi/wk base."
        )
        _zw = spikes_ctx.get("window_zero_weeks_n")
        _ze = spikes_ctx.get("window_zero_weeks_explained")
        _zc = spikes_ctx.get("window_zero_weeks_causes") or {}
        _ztxt = (f" ({_ze} of them overlapping {', '.join(sorted(_zc))} windows)" if _ze else "") if _zw else ""
        _bba = consistency.get("boom_bust_active_pct")
        v_sentences.append(
            f"Stop-start, not fitness, is the pattern: {headline['weeks_zero_runs']} zero-run weeks{_ztxt}, a {headline['longest_gap_days']}-day longest break, "
            f"and weekly miles that swing {consistency.get('boom_bust_pct')}% week to week on average"
            + (f" ({_bba}% across weeks you actually trained)" if _bba is not None else "")
            + f" with {headline['spike_weeks']} jumps above 1.3x the prior 4-week average."
        )
    if prim_int.get("n", 0) > 0:
        if (prim_int.get("hard_share_pct") or 0) > 25.0:
            int_tail = "nearly all minutes sit in steady Z3 and hard Z4-Z5 rather than truly easy Z1-Z2, leaving you short of the 80% aerobic floor."
        elif (prim_int.get("steady_share_pct") or 0) >= 45.0:
            int_tail = "most miles sit in the middle steady zone rather than truly easy."
        else:
            int_tail = "meeting the 80/20 aerobic target."
        v_sentences.append(
            f"On reliable-HR runs (n={prim_int['n']}), {prim_int['pct_below_z4']:.1f}% of your minutes stay below Z4 "
            f"({prim_int['easy_share_pct']:.1f}% truly easy Z1-Z2, {prim_int['steady_share_pct']:.1f}% steady Z3, {prim_int['hard_share_pct']:.1f}% hard Z4-Z5) — "
            + int_tail
        )
    sm = economy_ctx.get("season_match") or {}
    if sm.get("current_8w_pace150") is not None:
        v_sentences.append(
            f"Aerobic economy over the last 8 weeks sits at {_pace_str(sm['current_8w_pace150'])} at HR 145-155 (n={sm['current_8w_n']})"
            + (
                f", with estimated VO2max at {vo2_meta['current']:.1f} (peak {vo2_meta['peak']:.1f})."
                if vo2_meta.get("current") is not None
                else "."
            )
        )
    rec_today = ((ctx or {}).get("recovery") or {}).get("today") or {}
    risk_bits = []
    if acwr_now is not None and acwr_now > 1.3:
        risk_bits.append(f"current mileage ACWR is elevated at {acwr_now:.2f}")
    sick_st = _parse_sick_status(rec_today.get("sick"))
    if sick_st != "clear":
        risk_bits.append(f"today's sick check reads {sick_st.upper()} (band {rec_today.get('band', 'n/a')}, debt {rec_today.get('debt', 'n/a')})")
    if risk_bits:
        v_sentences.append(
            "Near-term risk: " + " and ".join(risk_bits) + "; smooth the weekly sawtooth to <=10%/wk and protect recovery after long runs (>=8.4 mi)."
        )
    else:
        v_sentences.append(
            "The highest-leverage upgrade is smoothing weekly mileage to <=10%/wk ramps, placing long runs on Sunday, and keeping easy days truly easy."
        )

    verdict = " ".join(v_sentences)
    out_findings.append(
        Finding(
            id="train_verdict",
            module="training",
            title="Training verdict",
            text=verdict,
            confidence="info",
            n_text=f"{headline['complete_weeks']} complete weeks, {headline['runs_in_window']} runs",
            direction="neutral",
            actionable=True,
            extra={"no_headline": True},
        )
    )

    # 12. Ranked insights (3-5 items covering volume, intensity/economy, recovery/risk)
    so_what_map = {
        "train_volume": "Stabilize at 3-4 runs/wk with <=10% weekly ramps and scheduled cutback weeks to end the boom-bust cycle.",
        "train_long": "Move long runs to Sunday morning so next-night recovery lands on your best sleep night instead of Saturday.",
        "train_intensity": "Slow easy days below 145 bpm (ideally 128-140 bpm) and concentrate hard running into one midweek session.",
        "train_economy": "Track pace at HR 145-155 on cool days with snug watch fit; steady aerobic volume builds economy faster than gray-zone miles.",
        "train_drift": "Keep long runs easy and adjust pace for dew point >= 60°F to keep second-half HR drift below 5%.",
        "train_cadence": "Cadence is stable; no form overhaul needed.",
        "train_recovery": "Always schedule rest or <=3.5 mi easy the day after any run >= 8.4 mi and expect HRV rebound by night +2.",
        "train_spikes": "Hold weekly mileage flat whenever ACWR exceeds 1.3 to reduce post-spike crashes and unexplained breaks.",
        "train_blocks": "Replicate the steady volume and lower week-to-week volatility of your best historical EF-gain blocks.",
        "train_vo2": "Use VO2max as a coarse multi-month check alongside HR-band running economy.",
    }
    eligible = [f for f in out_findings if f.id != "train_verdict"]
    groups = [
        {"train_volume", "train_long"},
        {"train_intensity", "train_economy", "train_drift"},
        {"train_recovery", "train_spikes", "train_blocks"},
    ]
    picked: list[Finding] = []
    picked_ids: set[str] = set()
    for grp in groups:
        cands = [f for f in eligible if f.id in grp and f.id not in picked_ids]
        if cands:
            top = max(cands, key=lambda x: x.rank)
            picked.append(top)
            picked_ids.add(top.id)
    rest = sorted([f for f in eligible if f.id not in picked_ids], key=lambda x: x.rank, reverse=True)
    for f in rest:
        if len(picked) >= 5:
            break
        picked.append(f)
        picked_ids.add(f.id)
    picked.sort(key=lambda x: x.rank, reverse=True)
    insights = [
        {
            "rank": idx + 1,
            "id": f.id,
            "title": f.title,
            "text": f.text,
            "n": f.n_text,
            "confidence": f.confidence,
            "so_what": so_what_map.get(f.id, "Use this signal to guide weekly load and recovery."),
        }
        for idx, f in enumerate(picked[:5])
    ]

    # Coaching plan (lazy import of aura.trainplan)
    plan_ctx: dict[str, Any]
    try:
        plan_ctx = _build_plan_ctx(
            today=asof,
            plan_weeks=int(plan_weeks),
            goal_text=goal_text,
            runs=runs,
            consistency=consistency,
            spikes_ctx=spikes_ctx,
            recovery_ctx=recovery_ctx,
            zone_floors=zone_floors,
            full_ctx=ctx,
            findings=findings,
            refresh_calendar=bool(refresh_calendar),
            warnings=warnings,
        )
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"plan generation unavailable: {type(exc).__name__}: {exc}")
        plan_ctx = {
            "goal": goal_text or "build durable aerobic base and stay healthy",
            "plan": None,
            "start": mon_this.isoformat(),
            "weeks": int(plan_weeks),
            "base_miles": consistency.get("last4_mean"),
            "today": {"date": asof.isoformat(), "headline": "Plan module unavailable", "do": "", "why": str(exc)},
            "this_week": [],
            "adapt_rules": [],
            "heat_rule": "",
            "targets": {},
            "why": [],
            "calendar_note": "upcoming calendar not loaded: check evening events yourself",
            "violations": [],
            "disclaimer": "Coaching suggestion from your own data, not medical advice.",
        }

    out_ctx = {
        "params": {
            "lookback_weeks": int(lookback_weeks),
            "plan_weeks": int(plan_weeks),
            "goal": plan_ctx.get("goal"),
            "asof": asof.isoformat(),
        },
        "window": {"start": win_start.isoformat(), "end": asof.isoformat()},
        "verdict": verdict,
        "headline": headline,
        "headline_all_runs_intensity": all_runs_intensity,
        "weekly": weekly,
        "weekly_context": weekly_context,
        "consistency": consistency,
        "long_runs": long_runs,
        "long_run_summary": long_summary,
        "intensity": intensity_ctx,
        "economy": economy_ctx,
        "drift": drift_ctx,
        "cadence": cadence_ctx,
        "recovery": recovery_ctx,
        "spikes": spikes_ctx,
        "gaps": gaps_list,
        "blocks": blocks_ctx,
        "vo2": vo2_list,
        "insights": insights,
        "plan": plan_ctx,
        "notes": notes,
        "warnings": warnings,
    }
    return out_findings, _json_safe(out_ctx)

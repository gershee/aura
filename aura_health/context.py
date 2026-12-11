"""Aura context loaders: keyless Open-Meteo weather cache, astronomical daylight, and .ics schedules.

Works fully offline from cached raw/weather/*.json.gz and local .ics files.
Open-Meteo network fetch only runs when refresh=True, lat/lon are explicitly supplied,
and AURA_OFFLINE is not set.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import ics
from .config import ensure_private_dir, raw_dir

WX_DAILY_FIELDS = (
    "temperature_2m_max,temperature_2m_min,temperature_2m_mean,"
    "daylight_duration,sunrise,sunset,precipitation_sum,"
    "relative_humidity_2m_mean,dew_point_2m_mean"
)
WX_HOURLY_FIELDS = (
    "temperature_2m,relative_humidity_2m,dew_point_2m,"
    "apparent_temperature,precipitation"
)
WX_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
WX_RECENT_URL = "https://api.open-meteo.com/v1/forecast"

DAILY_COLS = [
    "date",
    "wx_tmax_f",
    "wx_tmin_f",
    "wx_tmean_f",
    "wx_rh_mean",
    "wx_dew_mean_f",
    "wx_precip_mm",
    "wx_daylight_h",
    "wx_sunrise_h",
    "wx_sunset_h",
    "wx_night_temp_f",
    "wx_day_precip_mm",
]
HOURLY_COLS = ["time", "temp_f", "rh", "dew_f", "app_temp_f", "precip_mm"]

ROUTINE_RE = re.compile(
    r"birthday$|'s birthday|rent\b|insurance \$|"
    r"garbage|recycling|trash|bill due|payment|taxes due|office closed",
    re.I,
)

DEFAULT_CLASS_PATTERNS: dict[str, str] = {
    "social": r"\b(party|concert|show|gig|club|dj|dinner|date|drinks|hangout|celebration|festival|bar|karaoke|wedding)\b",
    "work": r"\b(meeting|sync|standup|1:1|interview|review|sprint|planning|offsite|presentation|workshop|client|retro)\b",
    "build": r"\b(co-?working|conference|meetup|side[- ]?project|build session|maker|coding|prototype|demo)\b",
    "travel": r"\b(flight|fly|airport|trip|hotel|airbnb|vacation|train|depart|arrive|check[- ]?in|check[- ]?out)\b",
    "exercise": r"\b(run|running|race|5k|10k|marathon|gym|workout|lift|strength|yoga|pilates|swim|bike|cycling|hike|climb|tennis|soccer|training)\b",
}
RECURRING_EXEMPT_CLASSES = {"work", "exercise"}
ALLDAY_TRAVEL_RE = re.compile(r"flight|trip|travel|\u2708|vacation", re.I)

BASE_CAL_COLS = [
    "date",
    "cal_n",
    "cal_busy_h",
    "cal_first_h",
    "cal_last_end_h",
    "cal_early",
    "cal_evening",
    "cal_late",
    "cal_social",
    "cal_work",
    "cal_build",
    "cal_travel",
    "cal_exercise",
    "cal_allday_travel",
    "cal_titles",
]


def approx_daylight_hours(dates: pd.Series | Any, lat_deg: float) -> np.ndarray:
    """Compute approximate solar daylight duration (hours) offline from date and latitude."""
    d_ser = pd.to_datetime(dates, errors="coerce")
    doy = d_ser.dt.day_of_year.to_numpy(dtype=float)
    lat_rad = math.radians(max(-66.0, min(66.0, float(lat_deg))))
    out = np.full(len(doy), np.nan, dtype=float)
    for i, n in enumerate(doy):
        if math.isnan(n):
            continue
        # Cooper / Spencer solar declination approximation
        decl = math.radians(23.44) * math.sin(2.0 * math.pi * (n - 81.0) / 365.2422)
        cos_ha = -math.tan(lat_rad) * math.tan(decl)
        cos_ha = max(-1.0, min(1.0, cos_ha))
        ha = math.acos(cos_ha)
        out[i] = 24.0 * ha / math.pi
    return out


def _as_date(d: dt.date | dt.datetime | pd.Timestamp | str) -> dt.date:
    if isinstance(d, pd.Timestamp):
        return d.date()
    if isinstance(d, dt.datetime):
        return d.date()
    if isinstance(d, dt.date):
        return d
    return dt.date.fromisoformat(str(d)[:10])


def _is_offline() -> bool:
    return os.environ.get("AURA_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")


def _is_stale(path: Path, max_age_s: float) -> bool:
    if not path.exists():
        return True
    try:
        return (time.time() - path.stat().st_mtime) > max_age_s
    except OSError:
        return True


def _write_gz_json(path: Path, payload: Any) -> None:
    ensure_private_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def _read_gz_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _iso_clock_hour(s: Any) -> float:
    if not isinstance(s, str) or "T" not in s:
        return float("nan")
    try:
        tpart = s.split("T", 1)[1]
        hh = int(tpart[0:2])
        mm = int(tpart[3:5])
        ss = int(tpart[6:8]) if len(tpart) >= 8 and tpart[5] == ":" else 0
        return hh + mm / 60.0 + ss / 3600.0
    except Exception:
        return float("nan")


def _fetch_weather_json(url: str, params: dict[str, Any], dest: Path) -> None:
    if _is_offline():
        return
    try:
        qs = urllib.parse.urlencode(params)
        req = urllib.request.Request(f"{url}?{qs}", headers={"User-Agent": "aura-health/2.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict) and ("daily" in data or "hourly" in data):
            _write_gz_json(dest, data)
    except Exception:
        pass


def _parse_wx_payload(data: dict[str, Any] | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not isinstance(data, dict):
        return pd.DataFrame(), pd.DataFrame()

    ddf = pd.DataFrame()
    daily = data.get("daily")
    if isinstance(daily, dict) and daily.get("time"):
        n = len(daily["time"])

        def _dcol(key: str) -> list[Any]:
            vals = daily.get(key)
            return vals if isinstance(vals, list) and len(vals) == n else [None] * n

        daylight_s = pd.to_numeric(pd.Series(_dcol("daylight_duration")), errors="coerce")
        ddf = pd.DataFrame(
            {
                "date": pd.to_datetime(daily["time"], errors="coerce"),
                "wx_tmax_f": pd.to_numeric(_dcol("temperature_2m_max"), errors="coerce"),
                "wx_tmin_f": pd.to_numeric(_dcol("temperature_2m_min"), errors="coerce"),
                "wx_tmean_f": pd.to_numeric(_dcol("temperature_2m_mean"), errors="coerce"),
                "wx_rh_mean": pd.to_numeric(_dcol("relative_humidity_2m_mean"), errors="coerce"),
                "wx_dew_mean_f": pd.to_numeric(_dcol("dew_point_2m_mean"), errors="coerce"),
                "wx_precip_mm": pd.to_numeric(_dcol("precipitation_sum"), errors="coerce"),
                "wx_daylight_h": daylight_s / 3600.0,
                "wx_sunrise_h": [_iso_clock_hour(x) for x in _dcol("sunrise")],
                "wx_sunset_h": [_iso_clock_hour(x) for x in _dcol("sunset")],
            }
        ).dropna(subset=["date"])

    hdf = pd.DataFrame()
    hourly = data.get("hourly")
    if isinstance(hourly, dict) and hourly.get("time"):
        n = len(hourly["time"])

        def _hcol(key: str) -> list[Any]:
            vals = hourly.get(key)
            return vals if isinstance(vals, list) and len(vals) == n else [None] * n

        hdf = pd.DataFrame(
            {
                "time": pd.to_datetime(hourly["time"], errors="coerce"),
                "temp_f": pd.to_numeric(_hcol("temperature_2m"), errors="coerce"),
                "rh": pd.to_numeric(_hcol("relative_humidity_2m"), errors="coerce"),
                "dew_f": pd.to_numeric(_hcol("dew_point_2m"), errors="coerce"),
                "app_temp_f": pd.to_numeric(_hcol("apparent_temperature"), errors="coerce"),
                "precip_mm": pd.to_numeric(_hcol("precipitation"), errors="coerce"),
            }
        ).dropna(subset=["time"])

    return ddf, hdf


def load_weather(
    start: dt.date | pd.Timestamp | str,
    end: dt.date | pd.Timestamp | str,
    lat: float | None = None,
    lon: float | None = None,
    tz_name: str = "UTC",
    refresh: bool = False,
    base_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load daily & hourly weather from Open-Meteo caches (offline unless refresh=True & coords provided)."""
    d0, d1 = _as_date(start), _as_date(end)
    wx_dir = raw_dir(base_dir) / "weather"
    today = dt.date.today()
    has_coords = lat is not None and lon is not None
    if _is_offline():
        refresh = False

    if refresh and has_coords:
        for y in range(d0.year, min(d1.year, today.year) + 1):
            arch_path = wx_dir / f"archive-{y}.json.gz"
            if y < today.year:
                if not arch_path.exists():
                    _fetch_weather_json(
                        WX_ARCHIVE_URL,
                        {
                            "latitude": lat,
                            "longitude": lon,
                            "start_date": f"{y}-01-01",
                            "end_date": f"{y}-12-31",
                            "daily": WX_DAILY_FIELDS,
                            "hourly": WX_HOURLY_FIELDS,
                            "timezone": tz_name or "UTC",
                            "temperature_unit": "fahrenheit",
                        },
                        arch_path,
                    )
            elif _is_stale(arch_path, 24 * 3600):
                arch_end = max(dt.date(today.year, 1, 1), today - dt.timedelta(days=1))
                _fetch_weather_json(
                    WX_ARCHIVE_URL,
                    {
                        "latitude": lat,
                        "longitude": lon,
                        "start_date": f"{today.year}-01-01",
                        "end_date": arch_end.isoformat(),
                        "daily": WX_DAILY_FIELDS,
                        "hourly": WX_HOURLY_FIELDS,
                        "timezone": tz_name or "UTC",
                        "temperature_unit": "fahrenheit",
                    },
                    arch_path,
                )
        rec_path = wx_dir / "recent.json.gz"
        if _is_stale(rec_path, 6 * 3600):
            _fetch_weather_json(
                WX_RECENT_URL,
                {
                    "latitude": lat,
                    "longitude": lon,
                    "past_days": 14,
                    "forecast_days": 2,
                    "daily": WX_DAILY_FIELDS,
                    "hourly": WX_HOURLY_FIELDS,
                    "timezone": tz_name or "UTC",
                    "temperature_unit": "fahrenheit",
                },
                rec_path,
            )

    if not wx_dir.is_dir():
        return pd.DataFrame(columns=DAILY_COLS), pd.DataFrame(columns=HOURLY_COLS)

    year_start = (d0 - dt.timedelta(days=1)).year
    year_end = d1.year
    arch_daily_parts: list[pd.DataFrame] = []
    arch_hourly_parts: list[pd.DataFrame] = []
    for y in range(year_start, year_end + 1):
        ddf, hdf = _parse_wx_payload(_read_gz_json(wx_dir / f"archive-{y}.json.gz"))
        if not ddf.empty:
            arch_daily_parts.append(ddf)
        if not hdf.empty:
            arch_hourly_parts.append(hdf)

    rec_d, rec_h = _parse_wx_payload(_read_gz_json(wx_dir / "recent.json.gz"))
    arch_d = pd.concat(arch_daily_parts, ignore_index=True).drop_duplicates(subset=["date"], keep="last").set_index("date") if arch_daily_parts else pd.DataFrame()
    if not rec_d.empty:
        rec_di = rec_d.drop_duplicates(subset=["date"], keep="last").set_index("date")
        daily_df = arch_d.combine_first(rec_di) if not arch_d.empty else rec_di
    else:
        daily_df = arch_d

    arch_h = pd.concat(arch_hourly_parts, ignore_index=True).drop_duplicates(subset=["time"], keep="last").set_index("time") if arch_hourly_parts else pd.DataFrame()
    if not rec_h.empty:
        rec_hi = rec_h.drop_duplicates(subset=["time"], keep="last").set_index("time")
        hourly_df = arch_h.combine_first(rec_hi) if not arch_h.empty else rec_hi
    else:
        hourly_df = arch_h

    if daily_df.empty:
        return pd.DataFrame(columns=DAILY_COLS), pd.DataFrame(columns=HOURLY_COLS)

    daily_df = daily_df.sort_index().reset_index()
    if not hourly_df.empty:
        hourly_df = hourly_df.sort_index().reset_index()
        h = hourly_df["time"].dt.hour
        norm_d = hourly_df["time"].dt.normalize()
        night_mask = (h >= 22) | (h <= 6)
        night_dates = norm_d.where(h <= 6, norm_d + pd.Timedelta(days=1))
        night_temp = hourly_df.loc[night_mask, "temp_f"].groupby(night_dates.loc[night_mask]).mean().rename("wx_night_temp_f")
        day_mask = (h >= 7) & (h <= 21)
        day_precip = hourly_df.loc[day_mask, "precip_mm"].groupby(norm_d.loc[day_mask]).sum(min_count=1).rename("wx_day_precip_mm")
        daily_df = daily_df.merge(night_temp, left_on="date", right_index=True, how="left")
        daily_df = daily_df.merge(day_precip, left_on="date", right_index=True, how="left")
    else:
        hourly_df = pd.DataFrame(columns=HOURLY_COLS)
        daily_df["wx_night_temp_f"] = np.nan
        daily_df["wx_day_precip_mm"] = np.nan

    ts0 = pd.Timestamp(d0)
    ts1 = pd.Timestamp(d1)
    daily_df = daily_df.loc[(daily_df["date"] >= ts0) & (daily_df["date"] <= ts1), DAILY_COLS].reset_index(drop=True)
    if not hourly_df.empty:
        ts1_end = ts1 + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        hourly_df = hourly_df.loc[(hourly_df["time"] >= ts0) & (hourly_df["time"] <= ts1_end), HOURLY_COLS].reset_index(drop=True)
    return daily_df, hourly_df


def _parse_event_times(e: dict[str, Any], home_tz: ZoneInfo) -> tuple[bool, dt.date | None, dt.date | None, float | None, float | None, float]:
    start = e.get("start") or ""
    end = e.get("end") or ""
    if len(start) == 10:
        try:
            d0 = dt.date.fromisoformat(start)
        except ValueError:
            return True, None, None, None, None, 0.0
        d1 = d0
        if len(end) >= 10:
            try:
                d1 = max(d0, dt.date.fromisoformat(end[:10]) - dt.timedelta(days=1))
            except ValueError:
                d1 = d0
        return True, d0, d1, None, None, 0.0

    try:
        sdt = dt.datetime.fromisoformat(start)
        if sdt.tzinfo is not None:
            sdt = sdt.astimezone(home_tz)
    except ValueError:
        return False, None, None, None, None, 0.0

    edt: dt.datetime | None = None
    if end:
        try:
            edt = dt.datetime.fromisoformat(end)
            if edt.tzinfo is not None:
                edt = edt.astimezone(home_tz)
        except ValueError:
            edt = None

    if edt is None or edt < sdt:
        dur_h = 0.0
    else:
        dur_h = (edt - sdt).total_seconds() / 3600.0

    start_h = sdt.hour + sdt.minute / 60.0 + sdt.second / 3600.0
    end_h = start_h + dur_h
    return False, sdt.date(), sdt.date(), start_h, end_h, dur_h


def _union_hours(intervals: list[tuple[float, float]], clip_lo: float = 7.0, clip_hi: float = 24.0) -> float:
    clipped = [(max(a, clip_lo), min(b, clip_hi)) for a, b in intervals if min(b, clip_hi) > max(a, clip_lo)]
    if not clipped:
        return 0.0
    clipped.sort()
    total = 0.0
    cur_lo, cur_hi = clipped[0]
    for lo, hi in clipped[1:]:
        if lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            total += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    return float(total + cur_hi - cur_lo)


def load_calendar_days(
    start: dt.date | pd.Timestamp | str,
    end: dt.date | pd.Timestamp | str,
    ics_paths: list[Path] | None = None,
    tz_name: str = "UTC",
) -> pd.DataFrame:
    """Build daily generic calendar-load features from local .ics files over [start, end]."""
    d0, d1 = _as_date(start), _as_date(end)
    paths = list(ics_paths or [])
    if not paths:
        return pd.DataFrame(columns=BASE_CAL_COLS)

    try:
        home_tz = ZoneInfo(tz_name or "UTC")
    except Exception:
        home_tz = ZoneInfo("UTC")

    events = ics.load_ics_events(paths=paths, home_tz=home_tz)
    if not events:
        return pd.DataFrame(columns=BASE_CAL_COLS)

    class_res = {k: re.compile(v, re.I) for k, v in DEFAULT_CLASS_PATTERNS.items()}
    class_names = list(class_res.keys())

    counts: Counter[tuple[int, str]] = Counter()
    for e in events:
        s = e.get("start") or ""
        summ = (e.get("summary") or "").lower().strip()
        if len(s) >= 4 and summ:
            try:
                counts[(int(s[:4]), summ)] += 1
            except ValueError:
                pass

    day_intervals: dict[dt.date, list[tuple[float, float]]] = {}
    day_counted_n: dict[dt.date, int] = {}
    day_first_h: dict[dt.date, float] = {}
    day_last_end_h: dict[dt.date, float] = {}
    day_flags: dict[dt.date, dict[str, int]] = {}
    day_titles: dict[dt.date, list[str]] = {}

    def _flags(day: dt.date) -> dict[str, int]:
        if day not in day_flags:
            base = {"cal_early": 0, "cal_evening": 0, "cal_late": 0, "cal_allday_travel": 0}
            for cname in class_names:
                base[f"cal_{cname}"] = 0
            day_flags[day] = base
        return day_flags[day]

    for e in events:
        is_allday, ed0, ed1, start_h, end_h, dur_h = _parse_event_times(e, home_tz)
        if ed0 is None:
            continue
        summary = str(e.get("summary") or "").strip()
        location = str(e.get("location") or "").strip()

        if is_allday:
            if ALLDAY_TRAVEL_RE.search(summary) or (location and ALLDAY_TRAVEL_RE.search(location)):
                if ed1 is not None and (ed1 - ed0).days <= 35:
                    cur = max(ed0, d0)
                    stop = min(ed1, d1)
                    while cur <= stop:
                        _flags(cur)["cal_allday_travel"] = 1
                        cur += dt.timedelta(days=1)
            continue

        if not (d0 <= ed0 <= d1) or start_h is None or end_h is None:
            continue

        is_recurring = bool(summary) and counts[(ed0.year, summary.lower())] >= 20
        classes = [cname for cname, pat in class_res.items() if pat.search(summary) or (location and pat.search(location))]
        routine_match = bool(ROUTINE_RE.search(summary) or (location and ROUTINE_RE.search(location)))
        is_routine_for_load = routine_match or is_recurring
        fl = _flags(ed0)

        flagged_semantic = False
        for c in class_names:
            if c in classes:
                fl[f"cal_{c}"] = 1
                flagged_semantic = True

        counted = (not is_routine_for_load) and (0.0 <= dur_h <= 10.0)
        if counted:
            day_counted_n[ed0] = day_counted_n.get(ed0, 0) + 1
            day_intervals.setdefault(ed0, []).append((start_h, end_h))
            prev_first = day_first_h.get(ed0)
            day_first_h[ed0] = start_h if prev_first is None else min(prev_first, start_h)
            clipped_end = min(24.0, end_h)
            prev_last = day_last_end_h.get(ed0)
            day_last_end_h[ed0] = clipped_end if prev_last is None else max(prev_last, clipped_end)
            if start_h < 9.5:
                fl["cal_early"] = 1

        if (counted or ("social" in classes)) and (18.0 <= start_h < 24.0):
            fl["cal_evening"] = 1
            if start_h >= 20.0:
                fl["cal_late"] = 1

        if (counted or flagged_semantic) and summary:
            day_titles.setdefault(ed0, []).append(summary)

    cols = [
        "date", "cal_n", "cal_busy_h", "cal_first_h", "cal_last_end_h",
        "cal_early", "cal_evening", "cal_late",
        *[f"cal_{c}" for c in class_names],
        "cal_allday_travel", "cal_titles",
    ]
    all_dates = pd.date_range(pd.Timestamp(d0), pd.Timestamp(d1), freq="D")
    rows: list[dict[str, Any]] = []
    for ts in all_dates:
        day = ts.date()
        fl = day_flags.get(day)
        titles = " | ".join(dict.fromkeys(day_titles.get(day, [])))[:200]
        rec: dict[str, Any] = {
            "date": ts,
            "cal_n": int(day_counted_n.get(day, 0)),
            "cal_busy_h": round(_union_hours(day_intervals.get(day, [])), 3),
            "cal_first_h": round(day_first_h[day], 3) if day in day_first_h else np.nan,
            "cal_last_end_h": round(day_last_end_h[day], 3) if day in day_last_end_h else np.nan,
            "cal_early": int(fl["cal_early"]) if fl else 0,
            "cal_evening": int(fl["cal_evening"]) if fl else 0,
            "cal_late": int(fl["cal_late"]) if fl else 0,
            "cal_allday_travel": int(fl["cal_allday_travel"]) if fl else 0,
            "cal_titles": titles,
        }
        for c in class_names:
            rec[f"cal_{c}"] = int(fl[f"cal_{c}"]) if fl else 0
        rows.append(rec)

    return pd.DataFrame(rows, columns=cols)

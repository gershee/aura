"""Aura context loaders: local weather (Open-Meteo) and iCalendar (.ics) schedules.

Works fully offline from cached raw/weather/*.json.gz and local .ics files configured via
AURA_CALENDAR_ICS. Optional refresh=True performs best-effort Open-Meteo archive updates
when AURA_LAT and AURA_LON are configured, and swallows network errors gracefully.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import os
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config, ics

# ------------------------------------------------------------------ weather config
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

# ------------------------------------------------------------------ calendar config
ROUTINE_RE = re.compile(
    r"birthday$|'s birthday|rent\b|insurance \$|"
    r"garbage|recycling|trash|bill due|payment|taxes due|office closed",
    re.I,
)

# Generic calendar classes; overridable via AURA_CALENDAR_RULES JSON {class: regex}
DEFAULT_CLASS_PATTERNS: dict[str, str] = {
    "social": r"\b(party|concert|show|gig|club|dj|dinner|date|drinks|hangout|celebration|festival|bar|karaoke|wedding)\b",
    "work": r"\b(meeting|sync|standup|1:1|interview|review|sprint|planning|offsite|presentation|workshop|client|retro)\b",
    "build": r"\b(co-?working|conference|meetup|side[- ]?project|build session|maker|coding|prototype|demo)\b",
    "travel": r"\b(flight|fly|airport|trip|hotel|airbnb|vacation|train|depart|arrive|check[- ]?in|check[- ]?out)\b",
    "exercise": r"\b(run|running|race|5k|10k|marathon|gym|workout|lift|strength|yoga|pilates|swim|bike|cycling|hike|climb|tennis|soccer|training)\b",
}

RECURRING_EXEMPT_CLASSES = {"work", "exercise"}
ALLDAY_TRAVEL_RE = re.compile(r"flight|trip|travel|✈|vacation", re.I)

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
CAL_COLS = list(BASE_CAL_COLS)


def get_class_rules(rules_path: Path | None = None) -> dict[str, re.Pattern[str]]:
    """Return compiled calendar classification regexes, merged with optional AURA_CALENDAR_RULES JSON."""
    patterns = dict(DEFAULT_CLASS_PATTERNS)
    p = Path(rules_path) if rules_path is not None else config.CALENDAR_RULES
    if p is not None and p.is_file():
        try:
            custom = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(custom, dict):
                for cname, pat_str in custom.items():
                    if isinstance(cname, str) and cname.strip() and isinstance(pat_str, str) and pat_str.strip():
                        patterns[cname.strip().lower()] = pat_str
        except Exception:  # noqa: BLE001
            pass
    compiled: dict[str, re.Pattern[str]] = {}
    for cname, pat_str in patterns.items():
        try:
            compiled[cname] = re.compile(pat_str, re.I)
        except re.error:
            pass
    return compiled


# ------------------------------------------------------------------ shared helpers
def _as_date(d: dt.date | dt.datetime | pd.Timestamp | str) -> dt.date:
    if isinstance(d, pd.Timestamp):
        return d.date()
    if isinstance(d, dt.datetime):
        return d.date()
    if isinstance(d, dt.date):
        return d
    return dt.date.fromisoformat(str(d)[:10])


def _is_stale(path: Path, max_age_s: float) -> bool:
    if not path.exists():
        return True
    try:
        return (time.time() - path.stat().st_mtime) > max_age_s
    except OSError:
        return True


def _write_gz_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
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
    except Exception:  # noqa: BLE001
        return None


def _iso_clock_hour(s: Any) -> float:
    """Parse 'YYYY-MM-DDTHH:MM...' into decimal local clock hour."""
    if not isinstance(s, str) or "T" not in s:
        return float("nan")
    try:
        tpart = s.split("T", 1)[1]
        hh = int(tpart[0:2])
        mm = int(tpart[3:5])
        ss = int(tpart[6:8]) if len(tpart) >= 8 and tpart[5] == ":" else 0
        return hh + mm / 60.0 + ss / 3600.0
    except Exception:  # noqa: BLE001
        return float("nan")


# ------------------------------------------------------------------ weather loader
def _fetch_weather_json(url: str, params: dict[str, Any], dest: Path) -> None:
    if config.is_offline():
        raise RuntimeError("Weather network fetch blocked: AURA_OFFLINE is set")
    try:
        qs = urllib.parse.urlencode(params)
        req = urllib.request.Request(f"{url}?{qs}", headers={"User-Agent": "aura/0.1"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict) and ("daily" in data or "hourly" in data):
            _write_gz_json(dest, data)
    except Exception:  # noqa: BLE001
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
    refresh: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load daily and hourly weather from Open-Meteo caches (with optional best-effort refresh).

    Uses AURA_LAT / AURA_LON and AURA_TZ from config. If lat/lon are unset and refresh=True,
    weather is skipped gracefully (returns empty DataFrames). When refresh=False, reads any
    existing cache files without making network calls.
    """
    d0, d1 = _as_date(start), _as_date(end)
    wx_dir = config.RAW / "weather"
    today = dt.date.today()
    has_coords = config.LAT is not None and config.LON is not None
    if config.is_offline():
        refresh = False

    if refresh and not has_coords:
        return pd.DataFrame(columns=DAILY_COLS), pd.DataFrame(columns=HOURLY_COLS)

    if refresh and has_coords:
        for y in range(d0.year, min(d1.year, today.year) + 1):
            arch_path = wx_dir / f"archive-{y}.json.gz"
            if y < today.year:
                if not arch_path.exists():
                    _fetch_weather_json(
                        WX_ARCHIVE_URL,
                        {
                            "latitude": config.LAT,
                            "longitude": config.LON,
                            "start_date": f"{y}-01-01",
                            "end_date": f"{y}-12-31",
                            "daily": WX_DAILY_FIELDS,
                            "hourly": WX_HOURLY_FIELDS,
                            "timezone": config.TZ_NAME,
                            "temperature_unit": "fahrenheit",
                        },
                        arch_path,
                    )
            else:
                if _is_stale(arch_path, 24 * 3600):
                    arch_end = max(dt.date(today.year, 1, 1), today - dt.timedelta(days=1))
                    _fetch_weather_json(
                        WX_ARCHIVE_URL,
                        {
                            "latitude": config.LAT,
                            "longitude": config.LON,
                            "start_date": f"{today.year}-01-01",
                            "end_date": arch_end.isoformat(),
                            "daily": WX_DAILY_FIELDS,
                            "hourly": WX_HOURLY_FIELDS,
                            "timezone": config.TZ_NAME,
                            "temperature_unit": "fahrenheit",
                        },
                        arch_path,
                    )
        rec_path = wx_dir / "recent.json.gz"
        if _is_stale(rec_path, 6 * 3600):
            _fetch_weather_json(
                WX_RECENT_URL,
                {
                    "latitude": config.LAT,
                    "longitude": config.LON,
                    "past_days": 14,
                    "forecast_days": 2,
                    "daily": WX_DAILY_FIELDS,
                    "hourly": WX_HOURLY_FIELDS,
                    "timezone": config.TZ_NAME,
                    "temperature_unit": "fahrenheit",
                },
                rec_path,
            )

    # Load one day before start so wx_night_temp_f has 22:00-23:00 on start - 1 day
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

    # Combine archive + recent: archive non-nulls take precedence; recent fills nulls & extra dates
    if arch_daily_parts:
        arch_d = (
            pd.concat(arch_daily_parts, ignore_index=True)
            .drop_duplicates(subset=["date"], keep="last")
            .set_index("date")
        )
    else:
        arch_d = pd.DataFrame()
    if not rec_d.empty:
        rec_di = rec_d.drop_duplicates(subset=["date"], keep="last").set_index("date")
        daily_df = arch_d.combine_first(rec_di) if not arch_d.empty else rec_di
    else:
        daily_df = arch_d

    if arch_hourly_parts:
        arch_h = (
            pd.concat(arch_hourly_parts, ignore_index=True)
            .drop_duplicates(subset=["time"], keep="last")
            .set_index("time")
        )
    else:
        arch_h = pd.DataFrame()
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

        # Night ending on `date`: 22:00..23:00 of (date - 1) and 00:00..06:00 of date
        night_mask = (h >= 22) | (h <= 6)
        night_dates = norm_d.where(h <= 6, norm_d + pd.Timedelta(days=1))
        night_temp = (
            hourly_df.loc[night_mask, "temp_f"]
            .groupby(night_dates.loc[night_mask])
            .mean()
            .rename("wx_night_temp_f")
        )

        # Daytime precip: 07:00..21:00 of date
        day_mask = (h >= 7) & (h <= 21)
        day_precip = (
            hourly_df.loc[day_mask, "precip_mm"]
            .groupby(norm_d.loc[day_mask])
            .sum(min_count=1)
            .rename("wx_day_precip_mm")
        )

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


# ------------------------------------------------------------------ calendar loader (.ics)
def _parse_event_times(e: dict[str, Any]) -> tuple[bool, dt.date | None, dt.date | None, float | None, float | None, float]:
    """Return (is_allday, start_date, end_date_inclusive, start_h, end_h_same_day, dur_h)."""
    start = e.get("start") or ""
    end = e.get("end") or ""
    if len(start) == 10:
        try:
            d0 = dt.date.fromisoformat(start)
        except ValueError:
            return True, None, None, None, None, 0.0
        if len(end) >= 10:
            try:
                d1 = dt.date.fromisoformat(end[:10]) - dt.timedelta(days=1)
                d1 = max(d0, d1)
            except ValueError:
                d1 = d0
        else:
            d1 = d0
        return True, d0, d1, None, None, 0.0

    try:
        sdt = dt.datetime.fromisoformat(start)
        if sdt.tzinfo is not None:
            sdt = sdt.astimezone(config.LOCAL_TZ)
    except ValueError:
        return False, None, None, None, None, 0.0

    edt: dt.datetime | None = None
    if end:
        try:
            edt = dt.datetime.fromisoformat(end)
            if edt.tzinfo is not None:
                edt = edt.astimezone(config.LOCAL_TZ)
        except ValueError:
            edt = None

    if edt is None or edt < sdt:
        dur_h = 0.0
        edt = sdt
    else:
        dur_h = (edt - sdt).total_seconds() / 3600.0

    start_h = sdt.hour + sdt.minute / 60.0 + sdt.second / 3600.0
    end_h = start_h + dur_h
    return False, sdt.date(), sdt.date(), start_h, end_h, dur_h


def _classify_event(
    summary: str,
    location: str,
    is_recurring: bool,
    class_res: dict[str, re.Pattern[str]],
) -> tuple[list[str], bool]:
    """Return (cls_list, is_routine_for_load).

    `is_routine_for_load` is True when ROUTINE_RE matches OR the summary occurs >= 20 times
    in that calendar year (recurring blocks do not add to load hours even if exempt from the
    routine_listing tag).
    """
    classes: list[str] = []
    for cname, pat in class_res.items():
        if pat.search(summary) or (location and pat.search(location)):
            classes.append(cname)

    routine_match = bool(ROUTINE_RE.search(summary) or (location and ROUTINE_RE.search(location)))
    has_exempt = any(c in RECURRING_EXEMPT_CLASSES for c in classes)

    if routine_match or (is_recurring and not has_exempt):
        classes.append("routine_listing")

    is_routine_for_load = routine_match or is_recurring
    return classes, is_routine_for_load


def _union_hours(intervals: list[tuple[float, float]], clip_lo: float = 7.0, clip_hi: float = 24.0) -> float:
    """Total union duration of intervals clipped to [clip_lo, clip_hi]."""
    clipped: list[tuple[float, float]] = []
    for a, b in intervals:
        lo = max(a, clip_lo)
        hi = min(b, clip_hi)
        if hi > lo:
            clipped.append((lo, hi))
    if not clipped:
        return 0.0
    clipped.sort()
    total = 0.0
    cur_lo, cur_hi = clipped[0]
    for lo, hi in clipped[1:]:
        if lo <= cur_hi:
            if hi > cur_hi:
                cur_hi = hi
        else:
            total += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    total += cur_hi - cur_lo
    return float(total)


def _yearly_summary_counts(events: list[dict[str, Any]]) -> Counter[tuple[int, str]]:
    counts: Counter[tuple[int, str]] = Counter()
    for e in events:
        s = e.get("start") or ""
        summ = (e.get("summary") or "").lower().strip()
        if len(s) >= 4 and summ:
            try:
                y = int(s[:4])
                counts[(y, summ)] += 1
            except ValueError:
                pass
    return counts


def load_calendar_days(
    start: dt.date | pd.Timestamp | str,
    end: dt.date | pd.Timestamp | str,
    refresh: bool = False,
    ics_paths: list[Path] | None = None,
) -> pd.DataFrame:
    """Build daily calendar-load features from configured .ics files over [start, end].

    Returns an empty DataFrame if no .ics files are configured or no events exist.
    """
    _ = refresh
    d0, d1 = _as_date(start), _as_date(end)
    paths = list(ics_paths) if ics_paths is not None else list(config.CALENDAR_ICS)
    if not paths:
        return pd.DataFrame(columns=BASE_CAL_COLS)

    events = ics.load_ics_events(paths=paths, home_tz=config.LOCAL_TZ)
    if not events:
        return pd.DataFrame(columns=BASE_CAL_COLS)

    class_res = get_class_rules()
    class_names = list(class_res.keys())
    counts = _yearly_summary_counts(events)

    day_intervals: dict[dt.date, list[tuple[float, float]]] = {}
    day_counted_n: dict[dt.date, int] = {}
    day_first_h: dict[dt.date, float] = {}
    day_last_end_h: dict[dt.date, float] = {}
    day_flags: dict[dt.date, dict[str, int]] = {}
    day_titles: dict[dt.date, list[str]] = {}

    def _flags(day: dt.date) -> dict[str, int]:
        if day not in day_flags:
            base = {
                "cal_early": 0,
                "cal_evening": 0,
                "cal_late": 0,
                "cal_allday_travel": 0,
            }
            for cname in class_names:
                base[f"cal_{cname}"] = 0
            day_flags[day] = base
        return day_flags[day]

    for e in events:
        is_allday, ed0, ed1, start_h, end_h, dur_h = _parse_event_times(e)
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
        classes, is_routine_for_load = _classify_event(summary, location, is_recurring, class_res)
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
        "date",
        "cal_n",
        "cal_busy_h",
        "cal_first_h",
        "cal_last_end_h",
        "cal_early",
        "cal_evening",
        "cal_late",
        *[f"cal_{c}" for c in class_names],
        "cal_allday_travel",
        "cal_titles",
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


def events_on(d: dt.date | dt.datetime | pd.Timestamp | str) -> list[dict[str, Any]]:
    """Return configured .ics events falling on date `d` (offline only)."""
    if not config.CALENDAR_ICS:
        return []
    target = _as_date(d)
    events = ics.load_ics_events(home_tz=config.LOCAL_TZ)
    counts = _yearly_summary_counts(events)
    class_res = get_class_rules()

    out: list[dict[str, Any]] = []
    for e in events:
        is_allday, ed0, ed1, start_h, end_h, _ = _parse_event_times(e)
        if ed0 is None:
            continue
        if is_allday:
            if ed1 is None or not (ed0 <= target <= ed1):
                continue
        else:
            if ed0 != target:
                continue

        summary = str(e.get("summary") or "").strip()
        location = str(e.get("location") or "").strip()
        is_recurring = bool(summary) and counts[(ed0.year, summary.lower())] >= 20
        classes, _ = _classify_event(summary, location, is_recurring, class_res)
        if is_allday and (ALLDAY_TRAVEL_RE.search(summary) or (location and ALLDAY_TRAVEL_RE.search(location))):
            classes.append("allday_travel")

        out.append(
            {
                "start_h": round(start_h, 3) if start_h is not None else None,
                "end_h": round(min(24.0, end_h), 3) if end_h is not None else None,
                "summary": summary,
                "cls": classes,
                "source": e.get("_source", "ics"),
            }
        )

    out.sort(key=lambda r: (-1.0 if r["start_h"] is None else r["start_h"], r["summary"].lower()))
    return out

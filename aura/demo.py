"""Aura — deterministic synthetic demo dataset generator (`aura run --demo`).

Writes a complete offline AURA_HOME using the exact raw cache format `aura pull` produces:
  - raw/sleep/<date>.json.gz         (with minute-level timelines for the last ~125 nights)
  - raw/stats/<date>.json.gz
  - raw/hrv/<date>.json.gz
  - raw/readiness/<date>.json.gz
  - raw/activities/index.json.gz
  - raw/activity_details/<id>.json.gz
  - raw/weather/archive-<year>.json.gz
  - demo-calendar.ics
  - events.json
  - sick_labels.json
  - .env
  - .demo-stamp

Persona: "Demo Runner" based in Chicago (America/Chicago, 41.88, -87.63) with one
international trip to Lisbon (Europe/Lisbon, 38.72, -9.14). Zero real user data;
zero network calls.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import math
import os
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from . import config

GENERATOR_VERSION = 2

HOME_TZ_NAME = "America/Chicago"
HOME_TZ = ZoneInfo(HOME_TZ_NAME)
HOME_LAT = 41.88
HOME_LON = -87.63

TRIP_TZ_NAME = "Europe/Lisbon"
TRIP_TZ = ZoneInfo(TRIP_TZ_NAME)
TRIP_LAT = 38.72
TRIP_LON = -9.14

MI_M = 1609.344
ZONE_FLOORS = (96, 115, 128, 149, 167)


def _write_gz_json(path: Path, payload: Any) -> None:
    """Write deterministic gzipped JSON (mtime=0, compact separators, mode 0600)."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    raw_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    with open(path, "wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=1, fileobj=raw_fh, mtime=0) as gz:
            gz.write(raw_bytes)
    os.chmod(path, 0o600)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.chmod(path, 0o600)


def demo_env(home: Path) -> dict[str, str]:
    """Return the environment variables used when running Aura against a demo home."""
    h = Path(home).expanduser().resolve()
    return {
        "AURA_HOME": str(h),
        "AURA_TZ": HOME_TZ_NAME,
        "AURA_LAT": f"{HOME_LAT:.2f}",
        "AURA_LON": f"{HOME_LON:.2f}",
        "AURA_CALENDAR_ICS": str(h / "demo-calendar.ics"),
        "AURA_EVENTS": str(h / "events.json"),
        "AURA_SICK_LABELS": str(h / "sick_labels.json"),
        "AURA_OFFLINE": "1",
    }


def apply_env(home: Path) -> None:
    """Apply demo environment variables to ``os.environ`` and reload ``aura.config``."""
    for k, v in demo_env(home).items():
        os.environ[k] = v
    config.reload()


def _nearest_weekday(d: dt.date, target_wd: int) -> dt.date:
    """Shift date by at most 3 days to land on target weekday (0=Mon .. 6=Sun)."""
    diff = (target_wd - d.weekday() + 3) % 7 - 3
    return d + dt.timedelta(days=diff)


def landmarks(end: dt.date, days: int = 730) -> dict[str, dt.date]:
    """Deterministic key dates relative to ``end``."""
    start = end - dt.timedelta(days=days - 1)
    ill1_start = end - dt.timedelta(days=120)
    ill1_end = ill1_start + dt.timedelta(days=3)          # 4 nights
    aft1_start = ill1_end + dt.timedelta(days=1)
    aft1_end = aft1_start + dt.timedelta(days=3)          # 4 nights

    ill2_start = end - dt.timedelta(days=300)
    ill2_end = ill2_start + dt.timedelta(days=2)          # 3 nights (unlabelled)

    trip_start = end - dt.timedelta(days=200)
    trip_end = trip_start + dt.timedelta(days=8)          # 9 nights in Lisbon

    bad_hr_start = end - dt.timedelta(days=165)
    bad_hr_end = bad_hr_start + dt.timedelta(days=27)     # 4 weeks unreliable optical HR

    gap_start = end - dt.timedelta(days=255)
    gap_end = gap_start + dt.timedelta(days=13)           # 2-week injury/cutback gap

    conf_start = _nearest_weekday(end - dt.timedelta(days=88), 0)  # Monday
    conf_end = conf_start + dt.timedelta(days=4)                   # Friday

    race_10k = _nearest_weekday(end - dt.timedelta(days=360), 6)   # Sunday
    race_hm = _nearest_weekday(end - dt.timedelta(days=48), 6)     # Sunday

    quiet_date = end - dt.timedelta(days=25)
    return {
        "start": start,
        "end": end,
        "illness1_start": ill1_start,
        "illness1_end": ill1_end,
        "aftermath1_start": aft1_start,
        "aftermath1_end": aft1_end,
        "illness2_start": ill2_start,
        "illness2_end": ill2_end,
        "trip_start": trip_start,
        "trip_end": trip_end,
        "bad_hr_start": bad_hr_start,
        "bad_hr_end": bad_hr_end,
        "gap_start": gap_start,
        "gap_end": gap_end,
        "conf_start": conf_start,
        "conf_end": conf_end,
        "race_10k": race_10k,
        "race_hm": race_hm,
        "quiet_date": quiet_date,
    }


def _tz_offset_hours(d: dt.date, tz: ZoneInfo, hour: int = 3) -> float:
    sample = dt.datetime(d.year, d.month, d.day, hour, 0, tzinfo=tz)
    off = sample.utcoffset()
    return round(off.total_seconds() / 3600.0, 2) if off is not None else 0.0


def _fmt_ics_local(d: dt.date, hour: int, minute: int) -> str:
    return f"{d:%Y%m%d}T{hour:02d}{minute:02d}00"


# ------------------------------------------------------------------ weather generator
def _generate_weather(
    start: dt.date,
    end: dt.date,
    rng: np.random.Generator,
) -> tuple[dict[dt.date, dict[str, Any]], dict[int, dict[str, Any]]]:
    """Generate realistic Chicago daily + hourly weather (archive-<year> payloads)."""
    w_start = start - dt.timedelta(days=2)
    w_end = end + dt.timedelta(days=1)
    n_days = (w_end - w_start).days + 1
    dates = [w_start + dt.timedelta(days=i) for i in range(n_days)]

    # AR(1) synoptic anomalies for temperature and humidity
    temp_anom = np.zeros(n_days)
    dew_anom = np.zeros(n_days)
    for i in range(1, n_days):
        temp_anom[i] = 0.72 * temp_anom[i - 1] + rng.normal(0.0, 6.2)
        dew_anom[i] = 0.65 * dew_anom[i - 1] + rng.normal(0.0, 4.8)

    daily_info: dict[dt.date, dict[str, Any]] = {}
    by_year: dict[int, dict[str, Any]] = {}

    def _yr_bucket(y: int) -> dict[str, Any]:
        if y not in by_year:
            by_year[y] = {
                "latitude": HOME_LAT,
                "longitude": HOME_LON,
                "timezone": HOME_TZ_NAME,
                "daily": {
                    "time": [],
                    "temperature_2m_max": [],
                    "temperature_2m_min": [],
                    "temperature_2m_mean": [],
                    "daylight_duration": [],
                    "sunrise": [],
                    "sunset": [],
                    "precipitation_sum": [],
                    "relative_humidity_2m_mean": [],
                    "dew_point_2m_mean": [],
                },
                "hourly": {
                    "time": [],
                    "temperature_2m": [],
                    "relative_humidity_2m": [],
                    "dew_point_2m": [],
                    "apparent_temperature": [],
                    "precipitation": [],
                },
            }
        return by_year[y]

    diurnal = np.array([
        -0.55, -0.68, -0.78, -0.88, -0.95, -1.00,
        -0.90, -0.65, -0.35, -0.05, 0.25, 0.52,
        0.75, 0.90, 0.98, 1.00, 0.92, 0.76,
        0.52, 0.25, 0.00, -0.18, -0.32, -0.45,
    ])

    for i, d in enumerate(dates):
        doy = d.timetuple().tm_yday
        # Chicago seasonal curve: ~25 F in mid-Jan, ~77 F in mid-Jul
        seasonal_mean = 51.0 - 26.5 * math.cos(2.0 * math.pi * (doy - 18) / 365.25)
        tmean = float(np.clip(seasonal_mean + temp_anom[i], -2.0, 93.0))
        amp = float(np.clip(rng.normal(9.5, 2.2), 5.0, 15.0))
        tmax = round(tmean + amp, 1)
        tmin = round(tmean - amp, 1)

        # Dew point: higher and muggier in summer (often 62-73 F in Jul/Aug)
        summer_hum = max(0.0, math.sin(math.pi * (doy - 95) / 180.0)) if 95 <= doy <= 275 else 0.0
        base_spread = 11.0 - 5.2 * summer_hum
        dew_mean = float(np.clip(tmean - base_spread + 0.55 * dew_anom[i], -8.0, tmean - 1.5))
        # Approximate RH from temp and dew point (F -> C -> Magnus)
        tc = (tmean - 32.0) * 5.0 / 9.0
        dc = (dew_mean - 32.0) * 5.0 / 9.0
        rh_mean = float(np.clip(100.0 * math.exp((17.625 * dc) / (243.04 + dc) - (17.625 * tc) / (243.04 + tc)), 28.0, 98.0))

        # Rain probability (~22% of days)
        rainy = rng.random() < (0.24 + 0.05 * summer_hum)
        precip_total = round(float(rng.gamma(2.0, 4.2)), 1) if rainy else 0.0
        if rainy and precip_total < 2.2:
            precip_total = round(float(rng.uniform(2.5, 9.0)), 1)

        # Daylight for ~41.88 N (9.1h winter solstice to 15.2h summer solstice)
        daylight_h = 12.15 + 3.05 * math.sin(2.0 * math.pi * (doy - 80) / 365.25)
        off_h = _tz_offset_hours(d, HOME_TZ, hour=12)
        solar_noon = 12.0 + (off_h + 6.0) * 1.0 - 0.12  # ~11:53 CST, ~12:53 CDT
        sr_h = solar_noon - daylight_h / 2.0
        ss_h = solar_noon + daylight_h / 2.0
        sr_str = f"{d:%Y-%m-%d}T{int(sr_h):02d}:{int((sr_h % 1) * 60):02d}"
        ss_str = f"{d:%Y-%m-%d}T{int(ss_h):02d}:{int((ss_h % 1) * 60):02d}"

        # Hourly arrays
        h_times = [f"{d:%Y-%m-%d}T{hr:02d}:00" for hr in range(24)]
        h_temps = [round(float(tmean + amp * diurnal[hr] + rng.normal(0.0, 0.6)), 1) for hr in range(24)]
        h_dews = [round(float(min(h_temps[hr] - 1.0, dew_mean + rng.normal(0.0, 0.8))), 1) for hr in range(24)]
        h_rhs = []
        h_app = []
        for hr in range(24):
            t_c = (h_temps[hr] - 32.0) * 5.0 / 9.0
            d_c = (h_dews[hr] - 32.0) * 5.0 / 9.0
            rh_h = float(np.clip(100.0 * math.exp((17.625 * d_c) / (243.04 + d_c) - (17.625 * t_c) / (243.04 + t_c)), 25.0, 99.0))
            h_rhs.append(round(rh_h, 0))
            app = h_temps[hr] + (0.22 * max(0.0, h_dews[hr] - 58.0)) - (0.12 * max(0.0, 45.0 - h_temps[hr]))
            h_app.append(round(float(app), 1))

        h_prec = [0.0] * 24
        if precip_total > 0:
            # Concentrate rain during 3-6 daytime hours so wx_day_precip_mm >= 2.0
            start_hr = int(rng.integers(7, 17))
            dur_hr = int(rng.integers(3, 6))
            weights = rng.dirichlet(np.ones(dur_hr))
            for k in range(dur_hr):
                hr = min(21, start_hr + k)
                h_prec[hr] = round(h_prec[hr] + float(precip_total * weights[k]), 2)
            precip_total = round(sum(h_prec), 2)

        b = _yr_bucket(d.year)
        bd = b["daily"]
        bd["time"].append(d.isoformat())
        bd["temperature_2m_max"].append(tmax)
        bd["temperature_2m_min"].append(tmin)
        bd["temperature_2m_mean"].append(round(tmean, 1))
        bd["daylight_duration"].append(int(round(daylight_h * 3600.0)))
        bd["sunrise"].append(sr_str)
        bd["sunset"].append(ss_str)
        bd["precipitation_sum"].append(precip_total)
        bd["relative_humidity_2m_mean"].append(round(rh_mean, 0))
        bd["dew_point_2m_mean"].append(round(dew_mean, 1))

        bh = b["hourly"]
        bh["time"].extend(h_times)
        bh["temperature_2m"].extend(h_temps)
        bh["relative_humidity_2m"].extend(h_rhs)
        bh["dew_point_2m"].extend(h_dews)
        bh["apparent_temperature"].extend(h_app)
        bh["precipitation"].extend(h_prec)

        daily_info[d] = {
            "tmean": tmean,
            "tmin": tmin,
            "tmax": tmax,
            "dew_mean": dew_mean,
            "precip_day": sum(h_prec[7:22]),
            "h_temps": h_temps,
            "h_dews": h_dews,
        }

    # Pre-compute night_temp_f matching context.py (22..23 of d-1 and 00..06 of d)
    for i, d in enumerate(dates):
        prev_d = d - dt.timedelta(days=1)
        if prev_d in daily_info:
            nt_vals = daily_info[prev_d]["h_temps"][22:24] + daily_info[d]["h_temps"][0:7]
            daily_info[d]["night_temp_f"] = float(np.mean(nt_vals))
        else:
            daily_info[d]["night_temp_f"] = daily_info[d]["tmin"] + 2.0

    return daily_info, by_year


# ------------------------------------------------------------------ calendar generator
def _generate_calendar(
    lm: dict[str, dt.date],
    rng: np.random.Generator,
) -> tuple[str, dict[dt.date, dict[str, Any]]]:
    """Generate demo-calendar.ics and per-day flags for planted effects."""
    start, end = lm["start"], lm["end"]
    trip_start, trip_end = lm["trip_start"], lm["trip_end"]
    conf_start, conf_end = lm["conf_start"], lm["conf_end"]
    ill1_start, ill1_end = lm["illness1_start"], lm["illness1_end"]
    ill2_start, ill2_end = lm["illness2_start"], lm["illness2_end"]

    events_ics: list[str] = []
    cal_flags: dict[dt.date, dict[str, Any]] = {}
    uid_seq = 1

    def _flag(d: dt.date) -> dict[str, Any]:
        return cal_flags.setdefault(d, {"late": False, "evening": False, "busy": False, "early": False})

    def _add_timed(d: dt.date, sh: int, sm: int, dur_min: int, summary: str, location: str = "Chicago") -> None:
        nonlocal uid_seq
        start_dt = dt.datetime(d.year, d.month, d.day, sh, sm)
        end_dt = start_dt + dt.timedelta(minutes=dur_min)
        events_ics.append(
            "\n".join([
                "BEGIN:VEVENT",
                f"UID:aura-demo-{uid_seq}@demo.local",
                f"DTSTART;TZID={HOME_TZ_NAME}:{_fmt_ics_local(start_dt.date(), start_dt.hour, start_dt.minute)}",
                f"DTEND;TZID={HOME_TZ_NAME}:{_fmt_ics_local(end_dt.date(), end_dt.hour, end_dt.minute)}",
                f"SUMMARY:{summary}",
                f"LOCATION:{location}",
                "STATUS:CONFIRMED",
                "END:VEVENT",
            ])
        )
        uid_seq += 1
        st_h = sh + sm / 60.0
        fl = _flag(d)
        if st_h < 9.5:
            fl["early"] = True
        if st_h >= 18.0:
            fl["evening"] = True
        if st_h >= 20.0:
            fl["late"] = True

    def _add_allday(d0: dt.date, d1_inclusive: dt.date, summary: str, location: str = "") -> None:
        nonlocal uid_seq
        d_excl = d1_inclusive + dt.timedelta(days=1)
        events_ics.append(
            "\n".join([
                "BEGIN:VEVENT",
                f"UID:aura-demo-{uid_seq}@demo.local",
                f"DTSTART;VALUE=DATE:{d0:%Y%m%d}",
                f"DTEND;VALUE=DATE:{d_excl:%Y%m%d}",
                f"SUMMARY:{summary}",
                f"LOCATION:{location}",
                "STATUS:CONFIRMED",
                "END:VEVENT",
            ])
        )
        uid_seq += 1

    # Flights & trip all-day event matching Lisbon trip
    _add_timed(trip_start - dt.timedelta(days=1), 17, 30, 180, "Flight to Lisbon", "ORD Airport")
    _add_allday(trip_start, trip_end, "Lisbon trip", "Lisbon")
    _add_timed(trip_end + dt.timedelta(days=1), 11, 0, 210, "Return flight from Lisbon", "LIS Airport")

    # Races
    _add_timed(lm["race_10k"], 8, 0, 75, "Lakefront 10k race", "Chicago")
    _add_timed(lm["race_hm"], 7, 30, 130, "Chicago Half Marathon race", "Chicago")

    # Conference week (~90 days before end): busy daytime + late receptions
    for offset in range(5):
        cd = conf_start + dt.timedelta(days=offset)
        _add_timed(cd, 9, 0, 180, f"Annual tech conference keynote day {offset + 1}", "Conference Center")
        _add_timed(cd, 13, 30, 180, f"Conference workshop track {offset + 1}", "Conference Center")
        _flag(cd)["busy"] = True
        if offset in (0, 2, 3):
            _add_timed(cd, 20, 15, 135, f"Conference reception dinner {offset + 1}", "Downtown")

    work_titles = [
        "Product sprint planning", "Design review meeting", "Architecture sync",
        "Client roadmap workshop", "Engineering planning review", "Quarterly strategy meeting",
        "Project status sync", "Partner kickoff meeting", "System review workshop",
    ]
    dinner_venues = [
        "Team dinner (Loop)", "Team dinner (River North)", "Team dinner (West Loop)",
        "Team dinner (Lincoln Park)", "Team dinner (Lakeview)",
    ]
    late_titles = [
        "Late jazz concert", "Evening comedy show", "Late dinner with friends",
        "Neighborhood live show", "Late night social hangout", "Evening gallery opening",
    ]
    build_titles = [
        "Side-project coding meetup", "Local maker prototype session",
        "Open-source demo meetup", "Weekend co-working build session",
    ]

    # Walk day by day from start to end + 14 (include 14 upcoming days for training module)
    cur = start
    while cur <= end + dt.timedelta(days=14):
        in_trip = (trip_start - dt.timedelta(days=1)) <= cur <= (trip_end + dt.timedelta(days=1))
        in_conf = conf_start <= cur <= conf_end
        in_ill = (ill1_start - dt.timedelta(days=1) <= cur <= ill1_end + dt.timedelta(days=1)) or (
            ill2_start - dt.timedelta(days=1) <= cur <= ill2_end + dt.timedelta(days=1)
        )
        in_last3 = cur >= end - dt.timedelta(days=2) and cur <= end
        if in_trip or in_conf or in_ill:
            cur += dt.timedelta(days=1)
            continue

        wd = cur.weekday()  # 0=Mon..6=Sun
        if wd < 5:
            # Daytime work meetings on ~65% of weekdays (vary titles so not flagged as >20x recurring)
            if rng.random() < 0.65:
                n_meet = int(rng.choice([1, 2, 3], p=[0.40, 0.38, 0.22]))
                slots = [(8, 45), (10, 30), (14, 0), (15, 45)]
                chosen = rng.choice(len(slots), size=n_meet, replace=False)
                for si in sorted(chosen):
                    sh, sm = slots[int(si)]
                    dur = int(rng.choice([60, 90]))
                    title = f"{work_titles[int(rng.integers(0, len(work_titles)))]} #{(cur.month + int(si)) % 12 + 1}"
                    _add_timed(cur, sh, sm, dur, title)
                if n_meet >= 3:
                    _flag(cur)["busy"] = True

            # Weekly team dinner on Thursdays at 19:30 (~80% of Thursdays)
            if wd == 3 and not in_last3 and rng.random() < 0.80:
                venue = dinner_venues[(cur.isocalendar().week) % len(dinner_venues)]
                _add_timed(cur, 19, 30, 120, venue)

        # Occasional build / side-project meetup (~2/month on Tue or Sat)
        if wd in (1, 5) and not in_last3 and rng.random() < 0.12:
            btitle = build_titles[int(rng.integers(0, len(build_titles)))]
            _add_timed(cur, 18, 30, 120, btitle)

        # Monthly+ late event (20:30-21:15 start, ~2.5/month, avoiding last 3 days and illness 2)
        if not in_last3 and cur <= end:
            if cur.day == 15 or (wd in (4, 5) and rng.random() < 0.14):
                ltitle = late_titles[int(rng.integers(0, len(late_titles)))]
                sh = int(rng.choice([20, 21]))
                sm = int(rng.choice([15, 30, 45])) if sh == 20 else int(rng.choice([0, 15]))
                _add_timed(cur, sh, sm, 120, ltitle)

        cur += dt.timedelta(days=1)

    # One guaranteed upcoming late event in [end+4 .. end+10] for training.py upcoming calendar check
    up_d = end + dt.timedelta(days=6)
    _add_timed(up_d, 20, 30, 120, "Late dinner with friends")

    ics_text = "\n".join([
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Aura//Demo Runner Calendar//EN",
        "CALSCALE:GREGORIAN",
        *events_ics,
        "END:VCALENDAR",
        "",
    ])
    return ics_text, cal_flags


# ------------------------------------------------------------------ runs & 1 Hz details
def _simulate_run_detail(
    dur_s: float,
    base_speed: float,
    target_hr: float,
    cadence_base: float,
    drift_pct: float,
    is_bad_hr: bool,
    rng: np.random.Generator,
) -> tuple[dict[str, Any], float, float, tuple[float, float, float, float, float]]:
    """Build synthetic Garmin activity_details payload and return (det_dict, avg_hr, max_hr, zones_s)."""
    step = 1 if dur_s <= 2100 else max(2, int(math.ceil(dur_s / 1800.0)))
    ts = np.arange(0.0, dur_s + 0.1, float(step))
    n = len(ts)
    frac = ts / max(dur_s, 1.0)

    # Speed profile: slight warm-up then steady with minor variation
    warmup_s = np.minimum(1.0, ts / 120.0)
    spd = base_speed * (0.94 + 0.06 * warmup_s) * (1.0 - 0.015 * frac) + rng.normal(0.0, 0.04, size=n)
    spd = np.clip(spd, 1.6, 5.5)
    gas = spd * (1.0 + rng.normal(0.0, 0.008, size=n))

    cad = cadence_base + rng.normal(0.0, 1.6, size=n)

    if is_bad_hr:
        # Optical HR lock onto cadence + rapid spike to >= 178 within 45s
        spike = np.where(ts < 45.0, 110.0 + (179.0 - 110.0) * (ts / 45.0), 178.0)
        hr = np.where(ts < 60.0, spike, cad + rng.normal(1.2, 1.5, size=n))
        hr = np.clip(hr, 100.0, 194.0)
    else:
        # Physiologically realistic warm-up (reaches 90% of steady HR after ~220-260s)
        tau = 115.0
        hr_rest = 96.0
        # Gentle cardiac drift across the run (larger in humid heat)
        drift_bpm = target_hr * (drift_pct / 100.0) * np.maximum(0.0, (frac - 0.25) / 0.75)
        steady_hr = target_hr + drift_bpm
        hr = hr_rest + (steady_hr - hr_rest) * (1.0 - np.exp(-ts / tau)) + rng.normal(0.0, 1.8, size=n)
        # Ensure t90 is safely >= 180s even if peak happens to reach 175+
        hr = np.clip(hr, 95.0, 192.0)

    avg_hr = float(np.mean(hr))
    max_hr = float(np.max(hr))

    # Time in Garmin HR zones (seconds)
    z = [0.0, 0.0, 0.0, 0.0, 0.0]
    for v in hr:
        if v >= ZONE_FLOORS[4]:
            z[4] += step
        elif v >= ZONE_FLOORS[3]:
            z[3] += step
        elif v >= ZONE_FLOORS[2]:
            z[2] += step
        elif v >= ZONE_FLOORS[1]:
            z[1] += step
        elif v >= ZONE_FLOORS[0]:
            z[0] += step

    descriptors = [
        {"metricsIndex": 0, "key": "sumDuration"},
        {"metricsIndex": 1, "key": "directHeartRate"},
        {"metricsIndex": 2, "key": "directSpeed"},
        {"metricsIndex": 3, "key": "directGradeAdjustedSpeed"},
        {"metricsIndex": 4, "key": "directDoubleCadence"},
    ]
    metrics = [
        {
            "metrics": [
                round(float(ts[i]), 1),
                round(float(hr[i]), 1),
                round(float(spd[i]), 3),
                round(float(gas[i]), 3),
                round(float(cad[i]), 1),
            ]
        }
        for i in range(n)
    ]
    det = {"metricDescriptors": descriptors, "activityDetailMetrics": metrics}
    return det, avg_hr, max_hr, (z[0], z[1], z[2], z[3], z[4])


def _generate_runs(
    lm: dict[str, dt.date],
    wx_daily: dict[dt.date, dict[str, Any]],
    fetched_iso: str,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], dict[dt.date, dict[str, Any]]]:
    """Generate ~2 years of realistic runs, activity_details payloads, and per-day run summaries."""
    start, end = lm["start"], lm["end"]
    total_days = (end - start).days + 1
    ill1_start, ill1_end = lm["illness1_start"], lm["illness1_end"]
    ill2_start, ill2_end = lm["illness2_start"], lm["illness2_end"]
    trip_start, trip_end = lm["trip_start"], lm["trip_end"]
    bad_hr_start, bad_hr_end = lm["bad_hr_start"], lm["bad_hr_end"]
    gap_start, gap_end = lm["gap_start"], lm["gap_end"]
    race_10k, race_hm = lm["race_10k"], lm["race_hm"]

    activities: list[dict[str, Any]] = []
    details_map: dict[int, dict[str, Any]] = {}
    day_runs: dict[dt.date, dict[str, Any]] = {}
    act_id = 900_000_001
    last_run_date: dt.date | None = None

    # Two 10-week build blocks leading into 10k and Half Marathon
    b1_start = race_10k - dt.timedelta(days=70)
    b2_start = race_hm - dt.timedelta(days=70)

    cur = start
    day_idx = 0
    while cur <= end:
        prog = day_idx / max(total_days - 1, 1)  # 0.0 -> 1.0 over 2 years
        wd = cur.weekday()  # 0=Mon .. 6=Sun

        # Check no-run windows
        no_run = False
        if (ill1_start - dt.timedelta(days=1)) <= cur <= (ill1_start + dt.timedelta(days=4)):
            no_run = True  # 6 days no runs around Flu (demo)
        elif ill2_start <= cur <= ill2_end:
            no_run = True  # 3 days no runs during unlabelled illness
        elif gap_start <= cur <= gap_end:
            no_run = True  # 2-week injury / cutback gap
        elif cur in (trip_start - dt.timedelta(days=1), trip_end + dt.timedelta(days=1)):
            no_run = True  # flight days
        elif trip_start <= cur <= trip_end:
            # Exactly one run during Lisbon trip (day 4 of trip)
            no_run = cur != (trip_start + dt.timedelta(days=3))

        # Special guaranteed day end-1: hard long run (11.0 mi) so night `end` is WATCH after long run
        is_final_long = cur == (end - dt.timedelta(days=1))
        if cur == end:
            no_run = True  # rest on final morning (WATCH day)

        wx = wx_daily[cur]
        rainy = wx["precip_day"] >= 2.0

        # Volume factor: build blocks ramp from 1.0 to 1.38
        vol_mult = 1.0
        if b1_start <= cur < race_10k:
            vol_mult = 1.05 + 0.30 * ((cur - b1_start).days / 70.0)
        elif b2_start <= cur < race_hm:
            vol_mult = 1.10 + 0.35 * ((cur - b2_start).days / 70.0)
        elif gap_end < cur <= gap_end + dt.timedelta(days=14):
            vol_mult = 0.72  # gentle return after injury gap

        run_kind: str | None = None
        if not no_run:
            if cur == race_10k:
                run_kind = "race_10k"
            elif cur == race_hm:
                run_kind = "race_hm"
            elif is_final_long:
                run_kind = "long_hard"
            elif trip_start <= cur <= trip_end:
                run_kind = "lisbon"
            else:
                # Typical 4 runs/week: Tue (easy/steady), Thu (steady/tempo), Sat (easy or occasional long), Sun (long)
                rain_pen = 0.14 if rainy else 0.0
                if wd == 6:  # Sunday long run
                    if rng.random() < (0.86 - rain_pen):
                        run_kind = "long"
                elif wd == 5:  # Saturday easy (or occasional long if rain/mix)
                    if rng.random() < (0.48 - rain_pen):
                        run_kind = "long" if rng.random() < 0.22 else "easy"
                elif wd == 1:  # Tuesday
                    if rng.random() < (0.82 - rain_pen):
                        run_kind = "steady" if rng.random() < 0.55 else "easy"
                elif wd == 3:  # Thursday
                    if rng.random() < (0.80 - rain_pen):
                        run_kind = "tempo" if rng.random() < 0.45 else "steady"
                elif wd == 2:  # Wednesday optional easy
                    if rng.random() < (0.34 - rain_pen):
                        run_kind = "easy"
                elif wd == 4:  # Friday light optional
                    if rng.random() < (0.20 - rain_pen):
                        run_kind = "easy"

        if run_kind is not None:
            is_lisbon = run_kind == "lisbon"
            is_treadmill = (
                not is_lisbon
                and run_kind in ("easy", "steady")
                and ((wx["tmean"] < 24.0 and rng.random() < 0.45) or (rainy and rng.random() < 0.35) or rng.random() < 0.05)
            )
            is_bad_hr = (not is_treadmill) and (not is_lisbon) and (bad_hr_start <= cur <= bad_hr_end)

            # Start hour (mostly morning 06:30-08:30, some evening 17:30-18:45 on weekdays)
            if run_kind in ("race_10k", "race_hm"):
                start_h = 8 if run_kind == "race_10k" else 7
                start_m = 0 if run_kind == "race_10k" else 30
            elif run_kind in ("long", "long_hard") or wd in (5, 6):
                start_h = int(rng.choice([7, 8, 9], p=[0.40, 0.45, 0.15]))
                start_m = int(rng.choice([0, 15, 30, 45]))
            else:
                if rng.random() < 0.24:
                    start_h = int(rng.choice([17, 18], p=[0.45, 0.55]))
                else:
                    start_h = int(rng.choice([6, 7], p=[0.45, 0.55]))
                start_m = int(rng.choice([0, 15, 30, 45]))

            # Weather at run start hour (outdoor home runs)
            run_temp = wx["h_temps"][start_h]
            run_dew = wx["h_dews"][start_h]

            # Fitness improvement over 2 years: speed improves +6.5% at fixed HR
            fit_speed_mult = 0.968 + 0.068 * prog

            # Heat/humidity penalty at fixed HR (strong enough for weather.py to detect clearly!)
            heat_pen = 0.0
            if not is_treadmill and not is_lisbon:
                if run_dew >= 65.0:
                    heat_pen = 0.048 + 0.0020 * (run_dew - 65.0)
                elif run_dew >= 60.0:
                    heat_pen = 0.032 + 0.0032 * (run_dew - 60.0)
                elif run_dew >= 50.0:
                    heat_pen = 0.008 * (run_dew - 50.0) / 10.0
                if run_temp >= 75.0:
                    heat_pen += 0.015 + 0.0012 * (run_temp - 75.0)

            # Determine miles, target HR, base pace (min/mi at prog=0.5, cool weather)
            if run_kind == "race_10k":
                miles = 6.22
                base_pace = 7.75
                target_hr = 172.0
                act_name = "Lakefront 10k Race"
            elif run_kind == "race_hm":
                miles = 13.11
                base_pace = 8.15
                target_hr = 170.0
                act_name = "Chicago Half Marathon"
            elif run_kind == "long_hard":
                miles = 11.2
                base_pace = 8.85
                target_hr = 154.0
                act_name = "Chicago Long Run"
            elif run_kind == "lisbon":
                miles = 5.2
                base_pace = 9.25
                target_hr = 148.0
                act_name = "Lisbon Waterfront Run"
            elif run_kind == "long":
                miles = round(float(np.clip(rng.normal(9.5 * vol_mult, 1.3), 7.5, 14.5)), 2)
                base_pace = 9.15
                target_hr = float(rng.uniform(145.5, 150.5))
                act_name = "Sunday Long Run" if wd == 6 else "Saturday Long Run"
            elif run_kind == "tempo":
                miles = round(float(np.clip(rng.normal(5.2 * vol_mult, 0.7), 4.0, 7.5)), 2)
                base_pace = 8.45
                target_hr = float(rng.uniform(156.5, 162.5))
                act_name = "Chicago Tempo Run"
            elif run_kind == "steady":
                miles = round(float(np.clip(rng.normal(4.8 * vol_mult, 0.7), 3.2, 6.8)), 2)
                base_pace = 9.05
                target_hr = float(rng.uniform(146.0, 151.0))
                act_name = "Treadmill Run" if is_treadmill else "Chicago Aerobic Run"
            else:  # easy
                miles = round(float(np.clip(rng.normal(4.0 * vol_mult, 0.6), 2.8, 5.8)), 2)
                base_pace = 9.50
                target_hr = float(rng.uniform(134.0, 140.5))
                act_name = "Treadmill Easy Run" if is_treadmill else "Chicago Easy Run"

            # Convert base_pace -> speed (m/s), apply fitness trend + heat penalty + rest/morning shifts + noise
            rest_days = (cur - last_run_date).days if last_run_date is not None else 2
            rest_boost = 0.017 if (not is_treadmill and not is_lisbon and rest_days >= 3) else 0.0
            morning_boost = 0.011 if (not is_treadmill and not is_lisbon and start_h < 9.5) else 0.0
            base_speed = (MI_M / (base_pace * 60.0)) * fit_speed_mult * (1.0 - heat_pen) * (1.0 + rest_boost + morning_boost)
            base_speed *= float(1.0 + rng.normal(0.0, 0.011))
            base_speed = float(np.clip(base_speed, 2.2, 4.4))

            dist_m = round(miles * MI_M, 1)
            dur_s = round(dist_m / base_speed, 1)

            # Decoupling / cardiac drift
            drift_pct = 2.6 + (2.8 if (not is_treadmill and run_dew >= 60.0) else 0.0) + float(rng.normal(0.0, 1.0))
            drift_pct = float(np.clip(drift_pct, 0.2, 9.5))

            race_cad_boost = 12.0 if run_kind in ("race_10k", "race_hm") else (4.0 if run_kind == "tempo" else 0.0)
            cadence_base = float(np.clip(170.0 + 2.5 * prog + race_cad_boost + rng.normal(0.0, 1.5), 164.0, 188.0))

            det_data, avg_hr, max_hr, zones_s = _simulate_run_detail(
                dur_s=dur_s,
                base_speed=base_speed,
                target_hr=target_hr,
                cadence_base=cadence_base,
                drift_pct=drift_pct,
                is_bad_hr=is_bad_hr,
                rng=rng,
            )

            tz = TRIP_TZ if is_lisbon else HOME_TZ
            local_dt = dt.datetime(cur.year, cur.month, cur.day, start_h, start_m, 0, tzinfo=tz)
            gmt_dt = local_dt.astimezone(dt.timezone.utc)

            # Training load & aerobic TE scaled realistically
            intensity = max(0.7, (target_hr - 115.0) / 40.0)
            load = round(float(miles * 14.5 * intensity + rng.normal(0.0, 6.0)), 1)
            if run_kind == "long_hard":
                load = max(load, 220.0)
            load = max(25.0, load)
            aero_te = round(float(np.clip(1.8 + load / 70.0, 1.8, 5.0)), 1)
            anaero_te = round(float(np.clip(0.2 + (1.8 if run_kind in ("tempo", "race_10k", "race_hm") else 0.3), 0.0, 3.8)), 1)
            vo2 = round(float(47.2 + 3.8 * prog + rng.normal(0.0, 0.35)), 1)
            elev_m = round(float(0.0 if is_treadmill else miles * rng.uniform(5.0, 14.0)), 1)

            act = {
                "activityId": act_id,
                "activityName": act_name,
                "activityType": {"typeKey": "treadmill_running" if is_treadmill else "running"},
                "startTimeLocal": local_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "startTimeGMT": gmt_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "distance": dist_m,
                "duration": dur_s,
                "averageHR": round(avg_hr, 1),
                "maxHR": round(max_hr, 1),
                "elevationGain": elev_m,
                "aerobicTrainingEffect": aero_te,
                "anaerobicTrainingEffect": anaero_te,
                "activityTrainingLoad": load,
                "vO2MaxValue": None if is_treadmill else vo2,
                "averageRunningCadenceInStepsPerMinute": round(cadence_base, 1),
                "averageSpeed": round(dist_m / dur_s, 3),
                "maxSpeed": round((dist_m / dur_s) * 1.18, 3),
                "minTemperature": round((run_temp - 32.0) * 5.0 / 9.0, 1) if not is_treadmill else None,
                "differenceBodyBattery": -int(min(45, round(load / 6.0))),
                "steps": int(round((dur_s / 60.0) * cadence_base)),
                "locationName": "Lisbon" if is_lisbon else ("Indoor" if is_treadmill else "Chicago"),
                "hrTimeInZone_1": round(zones_s[0], 1),
                "hrTimeInZone_2": round(zones_s[1], 1),
                "hrTimeInZone_3": round(zones_s[2], 1),
                "hrTimeInZone_4": round(zones_s[3], 1),
                "hrTimeInZone_5": round(zones_s[4], 1),
            }
            if not is_treadmill:
                act["startLatitude"] = TRIP_LAT if is_lisbon else HOME_LAT
                act["startLongitude"] = TRIP_LON if is_lisbon else HOME_LON

            activities.append(act)
            details_map[act_id] = {
                "ok": True,
                "details": {"ok": True, "data": det_data, "fetched": fetched_iso},
                "splits": {"ok": True, "data": {"lapDTOs": []}, "fetched": fetched_iso},
                "fetched": fetched_iso,
            }
            day_runs[cur] = {
                "miles": miles,
                "load": load,
                "kind": run_kind,
                "is_hard_or_long": run_kind in ("long", "long_hard", "tempo", "race_10k", "race_hm"),
                "steps": act["steps"],
                "dur_min": dur_s / 60.0,
                "max_hr": max_hr,
            }
            act_id += 1
            last_run_date = cur

        cur += dt.timedelta(days=1)
        day_idx += 1

    return activities, details_map, day_runs


# ------------------------------------------------------------------ sleep timeline builder
def _build_sleep_timelines(
    g0_ms: int,
    deep_s: int,
    light_s: int,
    rem_s: int,
    awake_s: int,
    sleep_avg_hr: float,
    spo2_avg: float,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build exact-matching sleepLevels, SpO2 epochs, sleepHeartRate, and sleepMovement arrays."""
    # Ensure awake_s splits into 2 core awakenings (>= 60s) + 1 final-90-min awakening
    # and all 4 stage totals sum EXACTLY to deep_s, light_s, rem_s, awake_s.
    a_last = max(120, int(round(awake_s * 0.42)))
    a_core = max(0, awake_s - a_last)
    if a_core >= 180:
        a1 = int(round(a_core * 0.55))
        a2 = a_core - a1
    else:
        a1, a2 = a_core, 0

    # Split deep, light, rem across 4 sleep cycles
    def _split(total: int, weights: tuple[float, ...]) -> list[int]:
        parts = [int(round(total * w)) for w in weights[:-1]]
        rem = total - sum(parts)
        parts.append(max(0, rem))
        # Adjust if rounding made last negative
        if sum(parts) != total:
            parts[0] += total - sum(parts)
        return parts

    d_parts = _split(deep_s, (0.45, 0.35, 0.15, 0.05))
    l_parts = _split(light_s, (0.20, 0.25, 0.28, 0.27))
    r_parts = _split(rem_s, (0.10, 0.22, 0.33, 0.35))

    # Sequence of (level_code, seconds): 0=deep, 1=light, 2=rem, 3=awake
    seq: list[tuple[float, int]] = [
        (1.0, l_parts[0]),
        (0.0, d_parts[0]),
        (2.0, r_parts[0]),
        (1.0, l_parts[1]),
        (0.0, d_parts[1]),
        (3.0, a1),
        (2.0, r_parts[1]),
        (1.0, l_parts[2]),
        (0.0, d_parts[2]),
        (3.0, a2),
        (2.0, r_parts[2]),
        (1.0, l_parts[3]),
        (0.0, d_parts[3]),
        (2.0, r_parts[3]),
        (3.0, a_last),
    ]

    levels: list[dict[str, Any]] = []
    cur_t = dt.datetime.fromtimestamp(g0_ms / 1000.0, dt.timezone.utc)
    for code, sec in seq:
        if sec <= 0:
            continue
        nxt_t = cur_t + dt.timedelta(seconds=sec)
        levels.append({
            "startGMT": cur_t.strftime("%Y-%m-%dT%H:%M:%S.0"),
            "endGMT": nxt_t.strftime("%Y-%m-%dT%H:%M:%S.0"),
            "activityLevel": code,
        })
        cur_t = nxt_t

    total_s = deep_s + light_s + rem_s + awake_s
    # Compact 15-min epochs for SpO2, HR, movement (fast & faithful to normalize.night_detail)
    n_ep = max(12, total_s // 900)
    t0 = dt.datetime.fromtimestamp(g0_ms / 1000.0, dt.timezone.utc)
    spo2_list: list[dict[str, Any]] = []
    hr_list: list[dict[str, Any]] = []
    mv_list: list[dict[str, Any]] = []
    for k in range(n_ep):
        et = t0 + dt.timedelta(seconds=k * 900)
        et_end = et + dt.timedelta(seconds=900)
        sp_val = int(round(float(np.clip(spo2_avg + rng.normal(0.0, 1.3), 89.0, 99.0))))
        spo2_list.append({
            "epochTimestamp": et.strftime("%Y-%m-%dT%H:%M:%S.0"),
            "spo2Reading": sp_val,
            "readingConfidence": 95,
        })
        hr_val = int(round(float(np.clip(sleep_avg_hr + rng.normal(0.0, 2.5), 42.0, 95.0))))
        hr_list.append({
            "startGMT": int(et.timestamp() * 1000),
            "value": hr_val,
        })
        mv_list.append({
            "startGMT": et.strftime("%Y-%m-%dT%H:%M:%S.0"),
            "endGMT": et_end.strftime("%Y-%m-%dT%H:%M:%S.0"),
            "activityLevel": round(float(np.clip(abs(rng.normal(0.4, 0.35)), 0.0, 3.0)), 2),
        })

    return levels, spo2_list, hr_list, mv_list


# ------------------------------------------------------------------ main entry
def prepare(
    home: Path,
    end: dt.date | None = None,
    days: int = 730,
    seed: int = 42,
    force: bool = False,
) -> Path:
    """Generate a deterministic synthetic AURA_HOME under ``home``.

    Idempotent: skips regeneration if ``home/.demo-stamp`` matches
    (version, seed, end, days) and core files exist, unless ``force=True``.
    """
    home = Path(home).expanduser()
    if end is None:
        end = dt.date.today() - dt.timedelta(days=1)
    if days < 120:
        raise ValueError("days must be >= 120 for meaningful demo analysis")

    stamp_path = home / ".demo-stamp"
    want_stamp = {
        "version": GENERATOR_VERSION,
        "seed": int(seed),
        "end": end.isoformat(),
        "days": int(days),
    }
    if not force and stamp_path.is_file():
        try:
            cur_stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            cur_stamp = None
        if (
            cur_stamp == want_stamp
            and (home / "events.json").is_file()
            and (home / "demo-calendar.ics").is_file()
            and (home / "sick_labels.json").is_file()
            and (home / "raw" / "activities" / "index.json.gz").is_file()
        ):
            return home

    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    for sub in ("raw", "data", "out", "logs", "work"):
        (home / sub).mkdir(mode=0o700, parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    lm = landmarks(end, days=days)
    start = lm["start"]
    fetched_iso = f"{end.isoformat()}T08:00:00"

    # 1. Weather
    wx_daily, wx_by_year = _generate_weather(start, end, rng)
    wx_dir = home / "raw" / "weather"
    for yr, payload in sorted(wx_by_year.items()):
        _write_gz_json(wx_dir / f"archive-{yr}.json.gz", payload)

    # 2. Calendar (.ics)
    ics_text, cal_flags = _generate_calendar(lm, rng)
    _write_text(home / "demo-calendar.ics", ics_text)

    # 3. Runs + activity details
    activities, details_map, day_runs = _generate_runs(lm, wx_daily, fetched_iso, rng)
    _write_gz_json(
        home / "raw" / "activities" / "index.json.gz",
        {
            "ok": True,
            "since": start.isoformat(),
            "until": end.isoformat(),
            "fetched": fetched_iso,
            "data": activities,
        },
    )
    for aid, det_rec in details_map.items():
        _write_gz_json(home / "raw" / "activity_details" / f"{aid}.json.gz", det_rec)

    # 4. Alcohol nights (~1-2/month, mostly Fri/Sat nights = Sat/Sun wake dates)
    ill1_start, ill1_end = lm["illness1_start"], lm["illness1_end"]
    aft1_start, aft1_end = lm["aftermath1_start"], lm["aftermath1_end"]
    ill2_start, ill2_end = lm["illness2_start"], lm["illness2_end"]
    trip_start, trip_end = lm["trip_start"], lm["trip_end"]

    alcohol_dates: set[dt.date] = set()
    cur = start + dt.timedelta(days=10)
    while cur <= end - dt.timedelta(days=12):
        protected = (
            (ill1_start - dt.timedelta(days=5) <= cur <= aft1_end + dt.timedelta(days=3))
            or (ill2_start - dt.timedelta(days=5) <= cur <= ill2_end + dt.timedelta(days=3))
            or (trip_start - dt.timedelta(days=3) <= cur <= trip_end + dt.timedelta(days=5))
            or cur in (lm["race_10k"], lm["race_hm"], lm["quiet_date"])
            or abs((cur - lm["quiet_date"]).days) <= 2
        )
        if not protected:
            wd = cur.weekday()  # wake date: 5=Sat (Fri night), 6=Sun (Sat night)
            p_alc = 0.14 if wd in (5, 6) else 0.015
            if rng.random() < p_alc and (cur - dt.timedelta(days=1)) not in alcohol_dates:
                alcohol_dates.add(cur)
        cur += dt.timedelta(days=1)

    # 5. Daily physiological series (sleep, hrv, stats, readiness)
    # AR(1) autocorrelated latent noise for realism
    dates = [start + dt.timedelta(days=i) for i in range(days)]
    n = len(dates)
    ar_hrv = np.zeros(n)
    ar_rhr = np.zeros(n)
    ar_score = np.zeros(n)
    ar_bed = np.zeros(n)
    for i in range(1, n):
        ar_hrv[i] = 0.35 * ar_hrv[i - 1] + rng.normal(0.0, 5.2)
        ar_rhr[i] = 0.35 * ar_rhr[i - 1] + rng.normal(0.0, 1.05)
        ar_score[i] = 0.25 * ar_score[i - 1] + rng.normal(0.0, 5.0)
        ar_bed[i] = 0.20 * ar_bed[i - 1] + rng.normal(0.0, 0.42)

    timeline_cutoff = end - dt.timedelta(days=124)  # ~4 months of minute-level timelines
    hrv_hist: list[float] = []
    load_hist: list[float] = []
    prev_day_stress = 27.0
    steps_hist: list[int] = []
    miles_hist: list[float] = []

    for i, d in enumerate(dates):
        prog = i / max(n - 1, 1)
        prev_d = d - dt.timedelta(days=1)
        wd = d.weekday()  # wake-date weekday: 5=Sat (Fri night), 6=Sun (Sat night)
        prev_cal = cal_flags.get(prev_d, {})
        prev_run = day_runs.get(prev_d)
        cur_run = day_runs.get(d)
        wx = wx_daily[d]

        in_trip = trip_start <= d <= trip_end
        trip_night_idx = (d - trip_start).days if in_trip else -1
        post_trip_k = (d - trip_end).days if (d > trip_end and (d - trip_end).days <= 5) else 0
        is_flight_edge = d in (trip_start - dt.timedelta(days=1), trip_end + dt.timedelta(days=1))

        in_ill1 = ill1_start <= d <= ill1_end
        in_aft1 = aft1_start <= d <= aft1_end
        in_ill2 = ill2_start <= d <= ill2_end
        is_alcohol = d in alcohol_dates
        is_last_watch = d == end
        is_quiet_buffer = d in (end - dt.timedelta(days=2), end - dt.timedelta(days=1), lm["quiet_date"])

        # --- Bedtime (hours after 18:00; 5.25 = 23:15)
        bed_h18 = 5.20 + ar_bed[i]
        if wd == 5:        # Friday night (wakes Sat)
            bed_h18 += 0.55
        elif wd == 6:      # Saturday night (wakes Sun)
            bed_h18 += 0.65
        elif wd == 0:      # Sunday night (wakes Mon)
            bed_h18 -= 0.15
        if prev_cal.get("late"):
            bed_h18 += 0.85  # +51 min later after >= 20:00 calendar event
        elif prev_cal.get("evening"):
            bed_h18 += 0.25
        if is_alcohol:
            bed_h18 += 1.05
        if in_trip and trip_night_idx < 3:
            bed_h18 += 1.15 - 0.25 * trip_night_idx
        if in_ill1 or in_ill2 or is_quiet_buffer or is_last_watch:
            bed_h18 = float(np.clip(5.05 + rng.normal(0.0, 0.18), 4.5, 5.6))
        else:
            bed_h18 = float(np.clip(bed_h18, 3.6, 8.2))

        # --- Time in bed (h)
        in_bed_h = 7.65 + rng.normal(0.0, 0.42)
        if wd in (5, 6):
            in_bed_h += 0.25
        if bed_h18 >= 6.5:
            in_bed_h -= 0.45 + 0.22 * (bed_h18 - 6.5)
        if in_ill1:
            in_bed_h = 8.4 + rng.normal(0.0, 0.3)
        elif in_ill2:
            in_bed_h = 7.9 + rng.normal(0.0, 0.25)
        elif is_quiet_buffer or is_last_watch:
            in_bed_h = 7.6 + rng.normal(0.0, 0.18)
        in_bed_h = float(np.clip(in_bed_h, 5.4, 9.8))

        # --- Baselines with smooth 2-year fitness trend + gentle daylight & 28d mileage modulation
        daylight_h = 12.15 + 3.05 * math.sin(2.0 * math.pi * (d.timetuple().tm_yday - 80) / 365.25)
        miles_28d = float(sum(miles_hist[-28:]))
        base_rhr = 52.0 - 3.0 * prog - 0.18 * (daylight_h - 12.15)
        base_hrv = 56.0 + 3.0 * prog + 0.55 * (daylight_h - 12.15) + 0.03 * miles_28d
        base_resp = 14.6
        base_sleep_hr = base_rhr + 2.3
        base_stress = 17.0
        base_score = 78.5

        rhr = base_rhr + ar_rhr[i]
        # Log-normal-ish variation around base_hrv
        hrv = base_hrv * math.exp(float(np.clip(ar_hrv[i] / 58.0, -0.32, 0.32)))
        resp = base_resp + rng.normal(0.0, 0.42)
        sleep_hr = base_sleep_hr + 0.85 * ar_rhr[i] + rng.normal(0.0, 0.7)
        sleep_stress = base_stress + rng.normal(0.0, 2.4)
        score = base_score + ar_score[i] + 6.5 * (in_bed_h - 7.6)
        awake_min = 24.0 + rng.normal(0.0, 5.0)
        deep_min = 75.0 + rng.normal(0.0, 10.0)
        rem_min = 95.0 + rng.normal(0.0, 12.0)
        spo2_avg = 95.2 + rng.normal(0.0, 0.7)

        # --- Planted clean-home effects
        # 1. Late bedtime after 00:30 (hinge bend around midnight/00:30)
        if bed_h18 >= 6.5:
            over = bed_h18 - 6.5
            score -= 8.0 + 3.5 * over
            hrv -= 5.2 + 1.5 * over
            rem_min -= 12.0
            sleep_stress += 2.5
        elif bed_h18 >= 6.0:
            score -= 2.5
            hrv -= 1.8

        # 2. Long / hard run the day before (day D -> night ending D+1)
        if prev_run is not None and prev_run["is_hard_or_long"] and not is_last_watch:
            hrv -= 4.5
            rhr += 1.6
            sleep_stress += 3.5
            score -= 2.5
            sleep_hr += 1.2

        # 3. Saturday night slightly worse recovery (wakes Sunday)
        if wd == 6 and not is_quiet_buffer and not is_last_watch:
            score -= 4.2
            hrv -= 3.2
            sleep_stress += 2.4
            rhr += 0.7

        # 4. Hot summer nights (night temp > 72 F) -> awake +10 min
        if not in_trip and wx["night_temp_f"] > 72.0:
            awake_min += 10.5
            score -= 3.2

        # 5. Prev-day daytime stress carryover into overnight recovery
        if not is_quiet_buffer and not is_last_watch:
            ds_excess = prev_day_stress - 27.0
            hrv -= 0.25 * ds_excess
            sleep_stress += 0.16 * max(0.0, ds_excess)
            score -= 0.20 * ds_excess

        # 6. Multi-day activity wave: 48h run rebound + 72h low-step dip
        if not is_quiet_buffer and not is_last_watch:
            if day_runs.get(d - dt.timedelta(days=2)) is not None:
                hrv += 2.2
                sleep_stress -= 1.3
            if len(steps_hist) >= 3 and steps_hist[-3] <= 9000:
                hrv -= 2.1
                rhr += 0.65

        # --- Planted special episodes
        if is_alcohol:
            rhr += 5.2
            hrv -= 12.5
            sleep_stress += 10.5
            rem_min -= 30.0
            sleep_hr += 4.5
            score -= 13.0
            awake_min += 8.0

        if in_trip:
            if trip_night_idx < 3:
                score -= 10.5 - 2.0 * trip_night_idx
                hrv -= 8.5 - 1.5 * trip_night_idx
                rhr += 2.5 - 0.5 * trip_night_idx
                sleep_stress += 5.5
                awake_min += 11.0
            else:
                score -= 3.0
                hrv -= 3.0
                rhr += 0.8
        elif is_flight_edge:
            score -= 6.5
            hrv -= 6.0
            rhr += 1.8
            sleep_stress += 4.0
        elif post_trip_k > 0:
            # Post-trip rebound over k=1..3 (d = trip_end + 2 .. trip_end + 4)
            if post_trip_k == 2:      # k = 1
                hrv -= 9.0
                rhr += 2.5
                score -= 7.0
                sleep_stress += 5.0
            elif post_trip_k == 3:    # k = 2
                hrv -= 6.5
                rhr += 1.8
                score -= 4.5
                sleep_stress += 3.0
            elif post_trip_k == 4:    # k = 3
                hrv -= 3.0
                rhr += 0.8
                score -= 2.0
                sleep_stress += 1.5

        if in_ill1:
            k_ill = (d - ill1_start).days  # 0, 1, 2, 3
            mult = (0.85, 1.15, 1.05, 0.80)[k_ill]
            rhr = base_rhr + 7.2 * mult + rng.normal(0.0, 0.4)
            hrv = base_hrv - 20.5 * mult + rng.normal(0.0, 1.5)
            resp = base_resp + 2.3 * mult + rng.normal(0.0, 0.15)
            sleep_hr = base_sleep_hr + 6.2 * mult + rng.normal(0.0, 0.4)
            sleep_stress = base_stress + 18.5 * mult + rng.normal(0.0, 1.0)
            score = 35.0 + rng.normal(0.0, 3.0)
            awake_min += 24.0
            deep_min -= 22.0
            rem_min -= 28.0
            spo2_avg -= 1.5
        elif in_aft1:
            k_aft = (d - aft1_start).days  # 0..3 tapering recovery
            frac_rem = 0.55 - 0.14 * k_aft
            rhr = base_rhr + 5.0 * frac_rem + rng.normal(0.0, 0.5)
            hrv = base_hrv - 14.0 * frac_rem + rng.normal(0.0, 2.0)
            resp = base_resp + 1.2 * frac_rem + rng.normal(0.0, 0.2)
            sleep_hr = base_sleep_hr + 4.0 * frac_rem + rng.normal(0.0, 0.5)
            sleep_stress = base_stress + 10.0 * frac_rem + rng.normal(0.0, 1.2)
            score = 62.0 + 4.0 * k_aft + rng.normal(0.0, 3.0)
        elif in_ill2:
            k_ill = (d - ill2_start).days  # 0, 1, 2 (lead -> peak -> taper)
            mult = (0.72, 1.15, 0.90)[k_ill]
            rhr = base_rhr + 4.5 * mult + rng.normal(0.0, 0.35)
            hrv = base_hrv - 13.0 * mult + rng.normal(0.0, 1.4)
            resp = base_resp + 1.65 * mult + rng.normal(0.0, 0.15)
            sleep_hr = base_sleep_hr + 4.2 * mult + rng.normal(0.0, 0.4)
            sleep_stress = base_stress + 11.5 * mult + rng.normal(0.0, 1.0)
            score = 54.0 + rng.normal(0.0, 3.0)
            awake_min += 12.0
            deep_min -= 12.0
        elif is_quiet_buffer:
            # Keep quiet test date and end-2 / end-1 cleanly normal (CLEAR)
            rhr = base_rhr + rng.normal(0.0, 0.5)
            hrv = base_hrv + rng.normal(0.0, 2.0)
            resp = base_resp + rng.normal(0.0, 0.2)
            sleep_hr = base_sleep_hr + rng.normal(0.0, 0.5)
            sleep_stress = base_stress + rng.normal(0.0, 1.0)
            score = 81.0 + rng.normal(0.0, 2.5)
        elif is_last_watch:
            # Last night: mild WATCH (exactly 2 core signals off after hard long run on end-1;
            # keeps n_strong <= 2 so high-bar LIKELY never triggers regardless of end date)
            rhr = base_rhr + 4.0      # z >= +2.3 (strong)
            hrv = base_hrv - 14.5     # z >= +1.7 (moderate/strong)
            sleep_stress = base_stress + 2.5  # z ~ +0.7 (normal)
            resp = base_resp + 0.1    # normal
            sleep_hr = base_sleep_hr + 1.0    # normal
            score = 69.0

        # Clamp physiological bounds
        rhr = round(float(np.clip(rhr, 42.0, 72.0)), 0)
        hrv = round(float(np.clip(hrv, 22.0, 92.0)), 0)
        resp = round(float(np.clip(resp, 12.2, 20.5)), 1)
        sleep_hr = round(float(np.clip(sleep_hr, rhr + 0.5, 82.0)), 0)
        sleep_stress = round(float(np.clip(sleep_stress, 6.0, 58.0)), 0)
        score = int(round(float(np.clip(score, 26.0, 94.0))))
        spo2_avg = round(float(np.clip(spo2_avg, 91.0, 98.5)), 0)
        spo2_low = round(float(max(85.0, spo2_avg - rng.uniform(3.0, 5.5))), 0)

        # Stage durations (seconds), ensuring awake + deep + rem + light == total_s
        total_s = int(round(in_bed_h * 3600.0))
        awake_s = int(round(float(np.clip(awake_min, 10.0, 75.0)) * 60.0))
        asleep_s = max(3600 * 4, total_s - awake_s)
        deep_s = int(round(float(np.clip(deep_min, 35.0, 120.0)) * 60.0))
        rem_s = int(round(float(np.clip(rem_min, 38.0, 145.0)) * 60.0))
        # Ensure distinct stage durations for unambiguous derive_level_mapping
        if abs(deep_s - awake_s) < 240:
            deep_s = awake_s + 360
        if abs(rem_s - deep_s) < 240:
            rem_s = deep_s + 300
        light_s = asleep_s - deep_s - rem_s
        if light_s < 3600:
            light_s = 3600
            asleep_s = deep_s + rem_s + light_s
            total_s = asleep_s + awake_s

        # Sleep timestamps (Local wall clock vs GMT using actual DST-aware tz offset!)
        tz = TRIP_TZ if in_trip else HOME_TZ
        off_h = _tz_offset_hours(d, tz, hour=3)
        # Bed wall time: 18:00 of prev_d + bed_h18 hours
        bed_wall = dt.datetime(prev_d.year, prev_d.month, prev_d.day, 18, 0, tzinfo=dt.timezone.utc) + dt.timedelta(
            seconds=int(round(bed_h18 * 3600.0))
        )
        wake_wall = bed_wall + dt.timedelta(seconds=total_s)
        l0_ms = int(bed_wall.timestamp() * 1000)
        l1_ms = int(wake_wall.timestamp() * 1000)
        off_ms = int(round(off_h * 3600.0 * 1000.0))
        g0_ms = l0_ms - off_ms
        g1_ms = l1_ms - off_ms

        # Body Battery overnight recharge & HRV status
        bb_change = int(round(float(np.clip(55.0 + 0.55 * (score - 78.0) + 0.4 * (hrv - base_hrv) + rng.normal(0.0, 4.0), 12.0, 82.0))))
        hrv_hist.append(hrv)
        weekly_hrv = float(np.mean(hrv_hist[-7:]))
        base_low = int(round(base_hrv - 7.0))
        base_high = int(round(base_hrv + 9.0))
        hrv_status = "LOW" if weekly_hrv < base_low - 4 else ("UNBALANCED" if weekly_hrv < base_low else "BALANCED")

        feedback = (
            "POSITIVE_LONG_AND_REFRESHING" if score >= 82
            else "POSITIVE_RESTORATIVE" if score >= 72
            else "NEGATIVE_NOT_ENOUGH_SLEEP" if score >= 55
            else "NEGATIVE_HIGH_STRESS"
        )

        sleep_dto = {
            "calendarDate": d.isoformat(),
            "sleepStartTimestampGMT": g0_ms,
            "sleepEndTimestampGMT": g1_ms,
            "sleepStartTimestampLocal": l0_ms,
            "sleepEndTimestampLocal": l1_ms,
            "sleepTimeSeconds": asleep_s,
            "deepSleepSeconds": deep_s,
            "lightSleepSeconds": light_s,
            "remSleepSeconds": rem_s,
            "awakeSleepSeconds": awake_s,
            "unmeasurableSleepSeconds": 0,
            "napTimeSeconds": 1800 if (not in_ill1 and not in_ill2 and not is_quiet_buffer and rng.random() < 0.035) else 0,
            "awakeCount": int(np.clip(round(awake_s / 600.0), 1, 8)),
            "sleepScores": {"overall": {"value": score}},
            "sleepScoreFeedback": feedback,
            "avgHeartRate": sleep_hr,
            "avgSleepStress": sleep_stress,
            "averageRespirationValue": resp,
            "lowestRespirationValue": round(resp - 2.1, 1),
            "highestRespirationValue": round(resp + 2.8, 1),
            "averageSpO2Value": spo2_avg,
            "lowestSpO2Value": spo2_low,
            "sleepFromDevice": True,
            "sleepWindowConfirmed": True,
            "sleepVersion": 2,
            "deviceRemCapable": True,
        }
        sleep_payload: dict[str, Any] = {
            "dailySleepDTO": sleep_dto,
            "restingHeartRate": int(rhr),
            "avgOvernightHrv": int(hrv),
            "hrvStatus": hrv_status,
            "bodyBatteryChange": bb_change,
            "restlessMomentsCount": int(np.clip(round(18 + (sleep_stress - 17.0) * 0.9 + rng.normal(0.0, 4.0)), 4, 65)),
        }
        if d >= timeline_cutoff:
            levels, spo2_ep, hr_ep, mv_ep = _build_sleep_timelines(
                g0_ms, deep_s, light_s, rem_s, awake_s, sleep_hr, spo2_avg, rng
            )
            sleep_payload["sleepLevels"] = levels
            sleep_payload["wellnessEpochSPO2DataDTOList"] = spo2_ep
            sleep_payload["sleepHeartRate"] = hr_ep
            sleep_payload["sleepMovement"] = mv_ep

        _write_gz_json(home / "raw" / "sleep" / f"{d.isoformat()}.json.gz", {"ok": True, "data": sleep_payload, "fetched": fetched_iso})

        # HRV endpoint
        hrv_payload = {
            "hrvSummary": {
                "calendarDate": d.isoformat(),
                "lastNightAvg": int(hrv),
                "weeklyAvg": int(round(weekly_hrv)),
                "lastNight5MinHigh": int(round(hrv + rng.uniform(12.0, 26.0))),
                "status": hrv_status,
                "baseline": {
                    "lowUpper": base_low - 3,
                    "balancedLow": base_low,
                    "balancedUpper": base_high,
                },
            }
        }
        _write_gz_json(home / "raw" / "hrv" / f"{d.isoformat()}.json.gz", {"ok": True, "data": hrv_payload, "fetched": fetched_iso})

        # Daily stats endpoint
        day_load = cur_run["load"] if cur_run else 0.0
        load_hist.append(day_load)
        acute_load = float(sum(load_hist[-7:]))
        chronic_load = float(sum(load_hist[-28:])) / 4.0 if len(load_hist) >= 7 else acute_load
        acwr_ratio = (acute_load / chronic_load) if chronic_load > 1e-6 else 1.0

        base_steps = 10200.0 + rng.normal(0.0, 1450.0)
        if in_trip:
            base_steps = 18200.0 + rng.normal(0.0, 2100.0)
        elif in_ill1:
            base_steps = 2600.0 + rng.normal(0.0, 600.0)
        elif in_ill2:
            base_steps = 4500.0 + rng.normal(0.0, 800.0)
        else:
            if cur_run:
                base_steps += cur_run["steps"] * 0.72
            if wx["precip_day"] >= 2.0:
                base_steps -= 1350.0
        total_steps = int(max(1200, round(base_steps)))

        day_stress = 27.0 + rng.normal(0.0, 4.5)
        if cal_flags.get(d, {}).get("busy"):
            day_stress += 6.0
        if in_ill1:
            day_stress += 16.0
        elif in_ill2:
            day_stress += 9.0
        elif is_alcohol:
            day_stress += 6.0
        day_stress = float(np.clip(day_stress, 14.0, 68.0))

        bb_wake = int(np.clip(round(32 + bb_change), 40, 100))
        bb_high = min(100, bb_wake + int(rng.integers(0, 4)))
        bb_drain = int(np.clip(round(46 + (day_load / 6.0) + (day_stress - 27.0) * 0.6 + rng.normal(0.0, 5.0)), 22, 85))
        bb_low = max(5, bb_high - bb_drain)

        stats_payload = {
            "totalSteps": total_steps,
            "totalDistanceMeters": int(round(total_steps * 0.78)),
            "activeKilocalories": int(round(280 + total_steps * 0.032 + (cur_run["miles"] * 95 if cur_run else 0))),
            "floorsAscended": int(np.clip(round(8 + (10 if in_trip else 0) + rng.normal(0.0, 3.0)), 1, 35)),
            "moderateIntensityMinutes": int(round(18 + (cur_run["dur_min"] * 0.35 if cur_run else 0))),
            "vigorousIntensityMinutes": int(round(cur_run["dur_min"] * 0.65 if cur_run else 0)),
            "averageStressLevel": round(day_stress, 0),
            "maxStressLevel": int(np.clip(round(day_stress + rng.uniform(30, 52)), 45, 99)),
            "highStressDuration": int(max(0, round((day_stress - 20) * 180))),
            "mediumStressDuration": int(max(600, round(day_stress * 320))),
            "restStressDuration": int(max(3600, round((85 - day_stress) * 420))),
            "bodyBatteryHighestValue": bb_high,
            "bodyBatteryLowestValue": bb_low,
            "bodyBatteryChargedValue": bb_change,
            "bodyBatteryDrainedValue": bb_drain,
            "bodyBatteryAtWakeTime": bb_wake,
            "restingHeartRate": int(rhr),
            "maxHeartRate": int(round(cur_run["max_hr"])) if cur_run else int(round(108 + rng.uniform(0, 18))),
            "minHeartRate": int(max(39, rhr - 3)),
            "sleepingSeconds": asleep_s,
            "avgWakingRespirationValue": round(resp + 1.1, 1),
            "averageSpo2": spo2_avg,
            "lowestSpo2": spo2_low,
            "highlyActiveSeconds": int(round((cur_run["dur_min"] * 60 if cur_run else 0) + 900)),
            "activeSeconds": int(round(total_steps * 0.52)),
            "sedentarySeconds": int(max(14400, 86400 - asleep_s - int(round(total_steps * 0.52)) - 1200)),
        }
        _write_gz_json(home / "raw" / "stats" / f"{d.isoformat()}.json.gz", {"ok": True, "data": stats_payload, "fetched": fetched_iso})

        # Training readiness endpoint
        readiness_score = int(np.clip(round(
            68.0 + 0.55 * (score - 78.0) + 0.65 * (hrv - base_hrv) - 2.2 * (rhr - base_rhr) - (10.0 if prev_run and prev_run["is_hard_or_long"] else 0.0) + rng.normal(0.0, 4.0)
        ), 24, 96))
        readiness_level = "HIGH" if readiness_score >= 75 else ("MODERATE" if readiness_score >= 50 else "LOW")
        rec_time_min = int(np.clip(round(8 * 60 + (prev_run["load"] * 9 if prev_run else 0) + (18 * 60 if in_ill1 else 0)), 120, 72 * 60))
        readiness_payload = [{
            "score": readiness_score,
            "level": readiness_level,
            "recoveryTime": rec_time_min,
            "acuteLoad": round(acute_load, 1),
            "acwrFactorPercent": int(np.clip(round(100 - max(0.0, acwr_ratio - 1.2) * 80), 30, 100)),
            "hrvFactorPercent": int(np.clip(round(75 + (hrv - base_hrv) * 2.0), 15, 100)),
            "sleepHistoryFactorPercent": int(np.clip(round(score), 20, 100)),
            "stressHistoryFactorPercent": int(np.clip(round(95 - sleep_stress * 1.4), 20, 100)),
        }]
        _write_gz_json(home / "raw" / "readiness" / f"{d.isoformat()}.json.gz", {"ok": True, "data": readiness_payload, "fetched": fetched_iso})
        prev_day_stress = day_stress
        steps_hist.append(total_steps)
        miles_hist.append(float(cur_run["miles"]) if cur_run else 0.0)

    # 6. events.json (Flu (demo) + aftermath, Lisbon trip (demo), alcohol nights, race references; NOT Illness 2)
    events_list: list[dict[str, str]] = [
        {
            "start": ill1_start.isoformat(),
            "end": ill1_end.isoformat(),
            "kind": "illness",
            "label": "Flu (demo)",
            "note": "Synthetic 4-night flu episode with feverish vitals and 6-day running break.",
        },
        {
            "start": aft1_start.isoformat(),
            "end": aft1_end.isoformat(),
            "kind": "aftermath",
            "label": "Post-flu recovery (demo)",
            "note": "Gradual 4-night return to baseline after Flu (demo).",
        },
        {
            "start": trip_start.isoformat(),
            "end": trip_end.isoformat(),
            "kind": "travel",
            "label": "Lisbon trip (demo)",
            "note": "9-night trip to Lisbon (Europe/Lisbon) with jet lag and heavy walking.",
        },
        {
            "start": lm["race_10k"].isoformat(),
            "end": lm["race_10k"].isoformat(),
            "kind": "reference",
            "label": "Lakefront 10k race (demo)",
            "note": "Peak 10k race effort at the end of build block 1.",
        },
        {
            "start": lm["race_hm"].isoformat(),
            "end": lm["race_hm"].isoformat(),
            "kind": "reference",
            "label": "Half marathon race (demo)",
            "note": "Peak half marathon effort at the end of build block 2.",
        },
    ]
    for ad in sorted(alcohol_dates):
        events_list.append({
            "start": ad.isoformat(),
            "end": ad.isoformat(),
            "kind": "alcohol",
            "label": "Drinks / social evening (demo)",
            "note": "Synthetic alcohol night.",
        })
    events_list.sort(key=lambda e: (e["start"], e["kind"]))
    _write_text(home / "events.json", json.dumps(events_list, indent=2) + "\n")

    # 7. sick_labels.json (only labelled Flu (demo))
    sick_labels = [
        {
            "start": ill1_start.isoformat(),
            "end": ill1_end.isoformat(),
            "label": "Flu (demo)",
            "note": "Synthetic confirmed flu episode.",
        }
    ]
    _write_text(home / "sick_labels.json", json.dumps(sick_labels, indent=2) + "\n")

    # 8. Demo .env file
    env_lines = [f"{k}={v}" for k, v in demo_env(home).items()]
    _write_text(home / ".env", "\n".join(env_lines) + "\n")

    # 9. Stamp (written last so partial runs are never treated as complete)
    _write_text(stamp_path, json.dumps(want_stamp, indent=2) + "\n")
    return home

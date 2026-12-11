"""Deterministic synthetic sample data generator for `aura demo` and tests."""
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

from ..config import ensure_private_dir
from ..context import approx_daylight_hours
from ..geo import MI_METERS, encode_polyline, haversine_m
from ..schema import fmt_clock
from . import SourceAdapter, SourceResult

DEFAULT_DEMO_DAYS = 1120
DEFAULT_DEMO_END = dt.date(2026, 11, 15)
DEFAULT_DEMO_SEED = 202601

# Synthetic city centers and trailheads (public waterfronts/parks only; zero real user routes)
_CITY_PROFILES: dict[str, dict[str, Any]] = {
    "chicago": {
        "center": (41.8940, -87.6200),
        "home": (41.9060, -87.6460),
        "trailheads": [
            (41.8825, -87.6195),
            (41.9180, -87.6285),
            (41.8660, -87.6120),
            (41.9340, -87.6340),
            (41.8520, -87.6090),
        ],
    },
    "seattle": {
        "center": (47.6280, -122.3450),
        "home": (47.6520, -122.3500),
        "trailheads": [
            (47.6180, -122.3550),
            (47.6790, -122.3370),
            (47.6380, -122.3330),
            (47.6030, -122.3390),
            (47.6650, -122.3820),
        ],
    },
    "boston": {
        "center": (42.3560, -71.0720),
        "home": (42.3495, -71.0815),
        "trailheads": [
            (42.3555, -71.0740),
            (42.3620, -71.0920),
            (42.3450, -71.0450),
            (42.3710, -71.0610),
            (42.3380, -71.0950),
        ],
    },
    "denver": {
        "center": (39.7320, -104.9710),
        "home": None,
        "trailheads": [(39.7290, -104.9710), (39.7475, -104.9510), (39.7180, -104.9960)],
    },
    "london": {
        "center": (51.5074, -0.1657),
        "home": None,
        "trailheads": [(51.5074, -0.1657)],
    },
    "vancouver": {
        "center": (49.3017, -123.1417),
        "home": None,
        "trailheads": [(49.3017, -123.1417)],
    },
}


_CITY_BEARINGS_DEG: dict[str, tuple[float, float]] = {
    "chicago": (0.0, -7.0),     # Orthogonal N/S-E/W street grid + slight NNW Lakefront curve
    "seattle": (0.0, -18.0),    # N/S avenues + Puget Sound / Lake Union shoreline
    "boston": (22.0, -12.0),    # Back Bay street grid + Charles River corridor
    "denver": (0.0, 14.0),      # Orthogonal mile grid + Cherry Creek trail
    "london": (12.0, 8.0),      # Hyde Park Serpentine + park perimeter
    "vancouver": (-28.0, -35.0),# Downtown grid + Stanley Park Seawall
}


def _subdivide_polyline(
    waypoints: list[tuple[float, float]],
    n_pts: int,
    variant: int,
    jitter_scale: float = 0.008,
) -> list[tuple[float, float]]:
    """Interpolate piecewise waypoints into n_pts with subtle GPS receiver wander."""
    if len(waypoints) < 2 or n_pts <= len(waypoints):
        return waypoints
    seg_lens = [
        math.hypot(waypoints[i][0] - waypoints[i - 1][0], waypoints[i][1] - waypoints[i - 1][1])
        for i in range(1, len(waypoints))
    ]
    total = sum(seg_lens) or 1.0
    cum = [0.0]
    for sl in seg_lens:
        cum.append(cum[-1] + sl / total)

    prng = np.random.default_rng(104729 + variant * 31)
    out: list[tuple[float, float]] = []
    for k in range(n_pts):
        f = k / max(1, n_pts - 1)
        idx = min(len(seg_lens) - 1, max(0, next((j for j in range(len(seg_lens)) if cum[j + 1] >= f), len(seg_lens) - 1)))
        span = max(cum[idx + 1] - cum[idx], 1e-9)
        u = (f - cum[idx]) / span
        x0, y0 = waypoints[idx]
        x1, y1 = waypoints[idx + 1]
        bx = x0 + u * (x1 - x0)
        by = y0 + u * (y1 - y0)
        if 0 < k < n_pts - 1:
            taper = math.sin(math.pi * f)
            bx += float(prng.normal(0.0, jitter_scale)) * taper
            by += float(prng.normal(0.0, jitter_scale)) * taper
        out.append((bx, by))
    out[0] = waypoints[0]
    out[-1] = waypoints[-1]
    return out


def _route_points_for_city(
    city: str,
    miles: float,
    variant: int,
    from_home: bool,
    n_pts: int = 56,
) -> list[tuple[float, float]]:
    """Generate a plausible street-grid, waterfront out-and-back, or park perimeter route scaled to ~miles."""
    prof = _CITY_PROFILES[city]
    heads = prof["trailheads"]
    anchor = prof["home"] if (from_home and prof["home"] is not None) else heads[variant % len(heads)]
    lat0, lng0 = float(anchor[0]), float(anchor[1])
    cos_lat = math.cos(math.radians(lat0))

    grid_deg, river_deg = _CITY_BEARINGS_DEG.get(city, (0.0, 0.0))
    target_m = max(1200.0, miles * MI_METERS)
    quad_sx = -1.0 if ((variant // 2) % 2) else 1.0
    quad_sy = -1.0 if ((variant // 4) % 2) else 1.0
    kind = variant % 3

    if kind == 0:
        # Street-grid stepped city block / L-loop (orthogonal turns in grid frame)
        angle = math.radians(grid_deg + (90.0 if (variant % 6) >= 3 else 0.0))
        asp = 0.65 + 0.15 * (variant % 4)
        if variant % 5 == 0:
            # Stepped L-block neighborhood loop
            wp = [
                (0.0, 0.0),
                (1.0 * quad_sx, 0.0),
                (1.0 * quad_sx, 0.55 * asp * quad_sy),
                (0.55 * quad_sx, 0.55 * asp * quad_sy),
                (0.55 * quad_sx, 1.0 * asp * quad_sy),
                (0.0, 1.0 * asp * quad_sy),
                (0.0, 0.0),
            ]
        else:
            # Classic rectangular city-block loop with 1-block jog
            wp = [
                (0.0, 0.0),
                (1.0 * quad_sx, 0.0),
                (1.0 * quad_sx, asp * quad_sy),
                (0.0, asp * quad_sy),
                (0.0, 0.0),
            ]
        raw_xy = _subdivide_polyline(wp, n_pts=n_pts, variant=variant, jitter_scale=0.004)
    elif kind == 1:
        # Waterfront / park path out-and-back with gentle bends and parallel return track
        angle = math.radians(river_deg + (180.0 if quad_sy < 0 else 0.0))
        half = max(12, n_pts // 2)
        bend1 = 0.075 * quad_sx
        bend2 = -0.045 * quad_sx
        out_pts: list[tuple[float, float]] = []
        ret_pts: list[tuple[float, float]] = []
        prng = np.random.default_rng(7919 + variant * 17)
        for k in range(half):
            s = k / max(1, half - 1)
            curve = bend1 * math.sin(math.pi * s) + bend2 * math.sin(2.3 * math.pi * s)
            wob = float(prng.normal(0.0, 0.003)) if 0 < k < half - 1 else 0.0
            out_pts.append((curve + wob, s))
        for k in range(half):
            s = 1.0 - (k / max(1, half - 1))
            curve = bend1 * math.sin(math.pi * s) + bend2 * math.sin(2.3 * math.pi * s)
            # Slight 10-15m return path offset so the two tracks don't sit on identical pixels
            lat_off = 0.014 * math.sin(math.pi * s)
            ret_pts.append((curve + lat_off, s))
        raw_xy = out_pts + ret_pts[1:]
    else:
        # Irregular park perimeter loop (rounded polygon following city trails)
        angle = math.radians(river_deg + (25.0 if quad_sx < 0 else -15.0))
        wp = [
            (0.0, 0.0),
            (0.28 * quad_sx, 0.14 * quad_sy),
            (0.52 * quad_sx, 0.58 * quad_sy),
            (0.32 * quad_sx, 1.02 * quad_sy),
            (-0.18 * quad_sx, 0.96 * quad_sy),
            (-0.34 * quad_sx, 0.46 * quad_sy),
            (-0.14 * quad_sx, 0.10 * quad_sy),
            (0.0, 0.0),
        ]
        raw_xy = _subdivide_polyline(wp, n_pts=n_pts, variant=variant, jitter_scale=0.007)

    rot_xy: list[tuple[float, float]] = []
    ca, sa = math.cos(angle), math.sin(angle)
    for ux, uy in raw_xy:
        rot_xy.append((ux * ca - uy * sa, ux * sa + uy * ca))

    raw_len = sum(math.hypot(rot_xy[i][0] - rot_xy[i - 1][0], rot_xy[i][1] - rot_xy[i - 1][1]) for i in range(1, len(rot_xy)))
    scale = target_m / max(raw_len, 1e-6)

    pts: list[tuple[float, float]] = []
    for rx, ry in rot_xy:
        dx = rx * scale
        dy = ry * scale
        la = lat0 + dy / 110540.0
        ln = lng0 + dx / (111320.0 * cos_lat)
        pts.append((round(la, 5), round(ln, 5)))
    return pts


def _make_marathon_payload(
    date_iso: str,
    rng: np.random.Generator,
) -> tuple[dict[str, Any], float, float, float, float]:
    """Create a 26.22-mile Charles River / Back Bay marathon course with per-second HR and track_stream."""
    miles = 26.22
    dur_min = 224.8
    dur_sec = int(round(dur_min * 60))

    # Realistic multi-bridge Boston / Charles River out-and-back + Common perimeter course
    # Waypoints in relative (east_km, north_km) around Boston center, scaled cleanly to 26.22 mi
    lat0, lng0 = _CITY_PROFILES["boston"]["center"]
    cos_lat = math.cos(math.radians(lat0))
    course_km = [
        (0.0, 0.0),      # Start at Common / Back Bay
        (0.9, 0.4),      # Boylston -> Beacon St
        (1.3, 1.1),      # Cross Longfellow into Cambridge side
        (-0.8, 0.9),     # Memorial Dr west past Kendall
        (-2.9, 0.2),     # Memorial Dr west past MIT / Harvard Bridge
        (-4.7, 0.8),     # Magazine Beach -> Riverbend Park
        (-6.8, 1.6),     # Mt Auburn St -> Watertown greenway turn
        (-9.1, 1.1),     # Watertown Square river bend
        (-11.2, 0.6),    # Turnaround along nonantum bank
        (-9.2, 0.9),     # Soldiers Field Rd return bank
        (-6.9, 1.3),     # Allston / Harvard Stadium
        (-4.6, 0.4),     # Western Ave -> BU Bridge
        (-2.7, -0.3),    # Commonwealth Ave east
        (-1.4, -0.2),    # Kenmore -> Comm Ave mall
        (-0.5, -0.1),    # Exeter -> Copley finish stretch
        (0.0, 0.0),
    ]
    # Add realistic secondary double-loop around Chestnut Hill Reservoir (miles 13..18)
    # Wait: the waypoints above naturally form ~26.2 miles once scaled; check total length and preserve geometry
    raw_xy = _subdivide_polyline(course_km, n_pts=520, variant=2026, jitter_scale=0.015)
    raw_len = sum(math.hypot(raw_xy[i][0] - raw_xy[i - 1][0], raw_xy[i][1] - raw_xy[i - 1][1]) for i in range(1, len(raw_xy)))
    scale_m = (miles * MI_METERS) / max(raw_len, 1e-6)
    pts_full = [
        (
            round(lat0 + (ry * scale_m) / 110540.0, 5),
            round(lng0 + (rx * scale_m) / (111320.0 * cos_lat), 5),
        )
        for rx, ry in raw_xy
    ]

    cum_m = [0.0]
    for i in range(1, len(pts_full)):
        cum_m.append(cum_m[-1] + haversine_m(pts_full[i - 1][0], pts_full[i - 1][1], pts_full[i][0], pts_full[i][1]))
    total_m = cum_m[-1] or (miles * MI_METERS)

    t_frac = np.linspace(0.0, 1.0, dur_sec)
    hr_curve = (
        139.0
        + 16.0 * (1.0 - np.exp(-t_frac * 12.0))
        + 16.5 * (t_frac ** 1.4)
        + 6.5 * np.maximum(0.0, (t_frac - 0.88) / 0.12)
        + 2.2 * np.sin(t_frac * 26.2 * 2.0 * math.pi)
        + rng.normal(0.0, 1.4, size=dur_sec)
    )
    hr_stream = [int(round(float(np.clip(v, 118.0, 188.0)))) for v in hr_curve]
    avg_hr = round(float(np.mean(hr_stream)), 1)
    max_hr = float(max(hr_stream))

    track_stream: list[list[Any]] = []
    for idx, (la, ln) in enumerate(pts_full):
        frac = cum_m[idx] / total_m
        s_idx = min(dur_sec - 1, max(0, int(round(frac * (dur_sec - 1)))))
        track_stream.append([la, ln, hr_stream[s_idx], round(frac * miles, 3)])

    poly = encode_polyline(pts_full[::2], 5)
    elev_m = 215.0
    load = round(dur_min * ((avg_hr - 60.0) / 85.0) * 1.75, 1)
    act = {
        "id": f"demo_race_{date_iso}",
        "source": "demo",
        "date": date_iso,
        "start": f"{date_iso}T08:00:00",
        "type": "running",
        "is_run": True,
        "is_race": True,
        "miles": miles,
        "min": dur_min,
        "avg_hr": avg_hr,
        "max_hr": max_hr,
        "elev_m": elev_m,
        "pace_min_mi": round(dur_min / miles, 2),
        "load": load,
        "name": "Charles River Marathon",
        "polyline": poly,
        "start_latlng": [pts_full[0][0], pts_full[0][1]],
        "has_hr_stream": True,
        "hr_stream": hr_stream,
        "track_stream": track_stream,
    }
    return act, miles, dur_min, avg_hr, max_hr


def _generate_historical_gps_activities(
    window_start: dt.date,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Fallback multi-city GPS history used only when days < 730 in short unit tests."""
    hist_days = 1095
    hist_start = window_start - dt.timedelta(days=hist_days)
    acts: list[dict[str, Any]] = []

    for i in range(hist_days):
        d = hist_start + dt.timedelta(days=i)
        dow = d.weekday()
        frac = i / hist_days
        if 180 <= i <= 192 or 710 <= i <= 722:
            city = "denver"
        elif 420 <= i <= 426:
            city = "london"
        elif 860 <= i <= 866:
            city = "vancouver"
        elif frac < 0.44:
            city = "chicago"
        elif frac < 0.84:
            city = "seattle"
        else:
            city = "boston"

        is_travel_city = city in ("denver", "london", "vancouver")
        did_run = False
        mi = 0.0
        start_h = 7.5
        if dow == 6 and rng.random() < (0.80 if not is_travel_city else 0.65):
            did_run = True
            mi = float(np.clip(9.4 + rng.normal(0.0, 1.8), 6.2, 16.5))
            start_h = 8.0
        elif dow in (0, 2, 4) and rng.random() < (0.68 if not is_travel_city else 0.55):
            did_run = True
            mi = float(np.clip(4.8 + rng.normal(0.0, 1.1), 2.6, 8.2))
            start_h = 18.0 if (dow == 2 and rng.random() < 0.3) else 7.25

        if did_run:
            pace = float(np.clip(9.25 - 0.45 * frac + rng.normal(0.0, 0.30), 7.45, 10.6))
            name = "Morning Run"
            if i in (240, 560, 910):
                mi = 6.22 if i == 560 else 3.12
                pace = 7.15 if i == 910 else 7.38
                name = "10K Tempo" if mi > 5.0 else "5K Time Trial"
            elif mi >= 8.5:
                name = "Long Run"
            elif start_h >= 17.5:
                name = "Evening Run"

            dur_m = mi * pace
            hr = float(np.clip(144.0 + (mi - 4.5) * 1.3 + (14.0 if pace < 7.6 else 0.0) + rng.normal(0.0, 4.0), 128.0, 178.0))
            mx = float(min(194.0, hr + rng.uniform(10.0, 22.0)))
            elev = float(max(12.0, mi * rng.uniform(12.0, 32.0 if city == "denver" else 22.0)))
            load = float(round(dur_m * ((hr - 60.0) / 85.0) * 1.6, 1))
            from_home = (not is_travel_city) and (rng.random() < 0.52)
            pts = _route_points_for_city(city, miles=mi, variant=i, from_home=from_home, n_pts=48)
            hh = int(start_h)
            mm = int(round((start_h % 1.0) * 60)) % 60
            acts.append({
                "id": f"demo_hist_run_{d.isoformat()}",
                "source": "demo",
                "date": d.isoformat(),
                "start": f"{d.isoformat()}T{hh:02d}:{mm:02d}:00",
                "type": "running",
                "is_run": True,
                "miles": round(mi, 2),
                "min": round(dur_m, 1),
                "avg_hr": round(hr, 1),
                "max_hr": round(mx, 1),
                "elev_m": round(elev, 1),
                "pace_min_mi": round(pace, 2),
                "load": load,
                "name": name,
                "polyline": encode_polyline(pts, 5),
                "start_latlng": [pts[0][0], pts[0][1]],
            })
        elif dow == 5 and rng.random() < 0.35:
            cmin = float(round(rng.uniform(42.0, 88.0), 1))
            cmi = round(cmin * 0.27, 2)
            pts = _route_points_for_city(city, miles=cmi, variant=i + 13, from_home=False, n_pts=52)
            acts.append({
                "id": f"demo_hist_ride_{d.isoformat()}",
                "source": "demo",
                "date": d.isoformat(),
                "start": f"{d.isoformat()}T09:30:00",
                "type": "cycling",
                "is_run": False,
                "miles": cmi,
                "min": cmin,
                "avg_hr": 136.0,
                "max_hr": 158.0,
                "elev_m": round(cmi * 14.0, 1),
                "pace_min_mi": None,
                "load": round(cmin * 1.1, 1),
                "name": "Weekend Ride",
                "polyline": encode_polyline(pts, 5),
                "start_latlng": [pts[0][0], pts[0][1]],
            })
    return acts


def generate_synthetic_data(
    days: int = DEFAULT_DEMO_DAYS,
    end_date: dt.date | None = None,
    seed: int = DEFAULT_DEMO_SEED,
) -> SourceResult:
    """Generate realistic multi-year health, weather, and GPS data without any real user records."""
    rng = np.random.default_rng(seed)
    end_d = end_date or DEFAULT_DEMO_END
    start_d = end_d - dt.timedelta(days=days - 1)
    dates = [start_d + dt.timedelta(days=i) for i in range(days)]

    long_span = days >= 730

    # Schedule travel windows and illness-like episodes
    if long_span:
        travel_starts = [int(days * 0.14), int(days * 0.36), int(days * 0.58), int(days * 0.78), int(days * 0.91)]
        travel_map: dict[int, tuple[str, float]] = {}
        trip_cities = [("denver", -7.0), ("london", 0.0), ("vancouver", -8.0), ("denver", -7.0), ("london", 0.0)]
        for ts, (tc, tz_v) in zip(travel_starts, trip_cities):
            for k in range(ts, min(days - 8, ts + 5)):
                travel_map[k] = (tc, tz_v)
        travel_days = set(travel_map.keys())

        sick_starts = [int(days * 0.18), int(days * 0.34), int(days * 0.50), int(days * 0.66), int(days * 0.82), days - 26]
        sick_days: set[int] = set()
        sick_lead_days: set[int] = set()
        for ss in sick_starts:
            if 20 <= ss < days - 4:
                for k in range(ss, min(days - 2, ss + 3)):
                    sick_days.add(k)
                sick_lead_days.add(ss - 1)
    else:
        travel_start = max(35, days // 4)
        travel_days = set(range(travel_start, min(days - 10, travel_start + 5)))
        travel_map = {k: ("denver", -7.0) for k in travel_days}
        sick1_start = max(70, days // 2)
        sick2_start = max(110, days - 35)
        sick_days = set(range(sick1_start, min(days - 5, sick1_start + 3))) | set(range(sick2_start, min(days - 3, sick2_start + 3)))
        sick_lead_days = {sick1_start - 1, sick2_start - 1}

    # Marathon Sunday inside recent window
    target_m = max(18, days - 75) if long_span else max(18, min(days - 12, days // 3))
    race_idx: int | None = None
    for offset in range(0, 14):
        cand = target_m + offset
        if 10 <= cand < days - 7 and dates[cand].weekday() == 6 and cand not in sick_days and cand not in travel_days:
            race_idx = cand
            break
    if race_idx is None and days >= 14:
        race_idx = min(days - 7, max(7, days // 3))

    activities: list[dict[str, Any]] = [] if long_span else _generate_historical_gps_activities(start_d, rng)

    # Astronomical daylight + synthetic weather
    daylight_arr = approx_daylight_hours(pd.Series(dates), 42.1)
    doy_arr = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    wx_tmean = np.clip(56.0 + 23.0 * np.sin(2.0 * math.pi * (doy_arr - 108.0) / 365.24) + rng.normal(0.0, 5.5, size=days), 16.0, 93.0)
    wx_dew = np.clip(wx_tmean - rng.uniform(7.0, 19.0, size=days), 10.0, 74.0)
    wx_night_temp = wx_tmean - rng.uniform(7.0, 14.0, size=days)
    wx_day_precip = np.where(rng.random(days) < 0.22, rng.exponential(5.5, size=days), 0.0)

    run_miles = np.zeros(days, dtype=float)
    run_min = np.zeros(days, dtype=float)
    run_load = np.zeros(days, dtype=float)
    run_avg_hr = np.full(days, np.nan, dtype=float)
    run_max_hr = np.full(days, np.nan, dtype=float)
    run_elev_m = np.zeros(days, dtype=float)
    run_evening = np.zeros(days, dtype=float)
    run_n = np.zeros(days, dtype=float)
    cycling_min = np.zeros(days, dtype=float)
    yoga_min = np.zeros(days, dtype=float)
    day_steps = np.zeros(days, dtype=float)
    day_stress = np.zeros(days, dtype=float)
    bed_h18 = np.zeros(days, dtype=float)
    in_bed_h = np.zeros(days, dtype=float)
    tz_offset = np.full(days, -5.0, dtype=float)

    for i, d in enumerate(dates):
        dow = d.weekday()
        frac = i / max(1, days - 1)
        is_travel = i in travel_days
        is_sick = i in sick_days
        dl_c = float(daylight_arr[i] - 12.1)

        if is_travel:
            city, tz_v = travel_map[i]
            tz_offset[i] = tz_v
        else:
            if long_span:
                city = "chicago" if frac < 0.44 else ("seattle" if frac < 0.80 else "boston")
            else:
                city = "boston"
            tz_offset[i] = (-4.0 if 3 <= d.month <= 10 else -5.0)

        # Bedtime: Fri/Sat nights later by ~1.05 h + mild daylight shift
        prev_dow = (d - dt.timedelta(days=1)).weekday()
        base_bed = 4.55 + (1.15 if prev_dow == 4 else (0.95 if prev_dow == 5 else 0.0)) + 0.12 * dl_c
        if is_travel:
            base_bed += 0.75
        bed_h18[i] = float(np.clip(base_bed + rng.normal(0.0, 0.50), 2.8, 8.6))

        late_pen = max(0.0, bed_h18[i] - 5.5) * 0.42
        in_bed_h[i] = float(np.clip(8.05 - late_pen + rng.normal(0.0, 0.42), 5.0, 9.8))

        # 8-week training frequency cycle (2 to 5 runs/wk across blocks) + seasonal daylight modulation
        block_idx = i // 56
        block_mode = block_idx % 3  # 0=base, 1=build, 2=peak
        freq_boost = (0.0 if block_mode == 0 else (0.20 if block_mode == 1 else 0.36)) + 0.04 * dl_c

        if race_idx is not None and i == race_idx:
            race_act, r_mi, r_min, r_hr, r_mx = _make_marathon_payload(d.isoformat(), rng)
            run_n[i] = 1.0
            run_miles[i] = r_mi
            run_min[i] = r_min
            run_load[i] = float(race_act["load"])
            run_avg_hr[i] = r_hr
            run_max_hr[i] = r_mx
            run_elev_m[i] = float(race_act["elev_m"])
            activities.append(race_act)
        else:
            did_run = False
            mi = 0.0
            start_hr_clock = 7.5
            if not is_sick:
                if is_travel:
                    if i % 3 == 1:
                        did_run = True
                        mi = float(round(rng.uniform(4.0, 6.8), 2))
                        start_hr_clock = 8.0
                elif dow == 6 and rng.random() < np.clip(0.76 + 0.25 * freq_boost, 0.55, 0.94):
                    did_run = True
                    mi = float(np.clip(9.3 + 0.3 * dl_c + rng.normal(0.0, 1.5), 6.2, 16.0))
                    start_hr_clock = 8.0
                elif dow in (0, 2, 4) and rng.random() < np.clip(0.56 + freq_boost, 0.35, 0.92):
                    did_run = True
                    mi = float(np.clip(4.6 + 0.15 * dl_c + rng.normal(0.0, 1.0), 2.6, 8.2))
                    start_hr_clock = 18.2 if (dow == 2 and rng.random() < 0.35) else 7.5
                elif dow == 1 and block_mode == 2 and rng.random() < 0.55:
                    did_run = True
                    mi = float(np.clip(4.2 + rng.normal(0.0, 0.8), 2.6, 6.5))
                    start_hr_clock = 7.25

            if did_run:
                # Temperature + block frequency shape pace at ~148 bpm
                run_temp = float(wx_tmean[i] + (9.0 if start_hr_clock >= 14.0 else -5.0))
                run_dew = float(wx_dew[i])
                heat_slow = 0.42 if run_temp >= 80.0 else (0.18 if run_temp >= 74.0 else 0.0)
                freq_fast = -0.35 * (0.0 if block_mode == 0 else (0.5 if block_mode == 1 else 1.0))
                pace = float(np.clip(9.05 + freq_fast + heat_slow - 0.22 * frac + rng.normal(0.0, 0.22), 7.25, 10.6))
                name = "Long Run" if mi >= 8.0 else ("Evening Run" if start_hr_clock >= 17.5 else "Morning Run")
                if long_span and i in (int(days * 0.28), int(days * 0.55), int(days * 0.82)):
                    mi = 6.22 if i == int(days * 0.55) else 3.12
                    pace = 7.12 if i == int(days * 0.82) else 7.36
                    name = "10K Tempo" if mi > 5.0 else "5K Time Trial"

                dur_m = mi * pace
                hr = float(np.clip(146.0 + (mi - 4.5) * 1.1 + (4.5 if run_temp >= 80.0 else 0.0) + (12.0 if pace < 7.5 else 0.0) + rng.normal(0.0, 3.2), 132.0, 174.0))
                mx = float(min(193.0, hr + rng.uniform(10.0, 22.0)))
                elev = float(max(12.0, mi * rng.uniform(10.0, 28.0 if city == "denver" else 22.0)))
                load = float(round(dur_m * ((hr - 60.0) / 85.0) * 1.6, 1))
                run_n[i] = 1.0
                run_miles[i] = round(mi, 2)
                run_min[i] = round(dur_m, 1)
                run_load[i] = load
                run_avg_hr[i] = round(hr, 1)
                run_max_hr[i] = round(mx, 1)
                run_elev_m[i] = round(elev, 1)
                end_clock = start_hr_clock + dur_m / 60.0
                run_evening[i] = 1.0 if end_clock >= 18.0 else 0.0

                from_home = (not is_travel) and (rng.random() < 0.52)
                pts = _route_points_for_city(city, miles=mi, variant=i + 1000, from_home=from_home, n_pts=48)
                hh = int(start_hr_clock)
                mm = int(round((start_hr_clock % 1.0) * 60)) % 60
                activities.append({
                    "id": f"demo_run_{d.isoformat()}",
                    "source": "demo",
                    "date": d.isoformat(),
                    "start": f"{d.isoformat()}T{hh:02d}:{mm:02d}:00",
                    "type": "running",
                    "is_run": True,
                    "miles": round(mi, 2),
                    "min": round(dur_m, 1),
                    "avg_hr": round(hr, 1),
                    "max_hr": round(mx, 1),
                    "elev_m": round(elev, 1),
                    "pace_min_mi": round(pace, 2),
                    "load": load,
                    "name": name,
                    "wx_temp_f": round(run_temp, 1),
                    "wx_dew_f": round(run_dew, 1),
                    "polyline": encode_polyline(pts, 5),
                    "start_latlng": [pts[0][0], pts[0][1]],
                })
            elif dow in (3, 5) and not is_sick and not is_travel:
                # Cycling blocks vary across 16-week waves so 28d cycling hours vary meaningfully
                cyc_wave = 0.5 + 0.4 * math.sin(2.0 * math.pi * i / 112.0)
                if rng.random() < cyc_wave * 0.65:
                    cmin = float(round(rng.uniform(42.0, 82.0), 1))
                    cmi = round(cmin * 0.26, 2)
                    cycling_min[i] = cmin
                    pts = _route_points_for_city(city, miles=cmi, variant=i + 1500, from_home=False, n_pts=48)
                    activities.append({
                        "id": f"demo_ride_{d.isoformat()}",
                        "source": "demo",
                        "date": d.isoformat(),
                        "start": f"{d.isoformat()}T10:00:00",
                        "type": "cycling",
                        "is_run": False,
                        "miles": cmi,
                        "min": cmin,
                        "avg_hr": 135.0,
                        "max_hr": 157.0,
                        "elev_m": round(cmi * 13.0, 1),
                        "pace_min_mi": None,
                        "load": round(cmin * 1.1, 1),
                        "name": "Aerobic Ride",
                        "polyline": encode_polyline(pts, 5),
                        "start_latlng": [pts[0][0], pts[0][1]],
                    })

        # Yoga sessions ~1-2x/week on non-race, non-sick days
        if not is_sick and not is_travel and (race_idx is None or i != race_idx):
            if (dow in (1, 3) and rng.random() < 0.34) or (dow == 5 and cycling_min[i] == 0 and rng.random() < 0.25):
                ymin = float(round(rng.uniform(35.0, 55.0), 0))
                yoga_min[i] = ymin
                activities.append({
                    "id": f"demo_yoga_{d.isoformat()}",
                    "source": "demo",
                    "date": d.isoformat(),
                    "start": f"{d.isoformat()}T18:30:00",
                    "type": "yoga",
                    "is_run": False,
                    "miles": 0.0,
                    "min": ymin,
                    "avg_hr": 94.0,
                    "max_hr": 112.0,
                    "elev_m": 0.0,
                    "pace_min_mi": None,
                    "load": round(ymin * 0.35, 1),
                    "name": "Mobility & Yoga",
                })

        base_steps = 6600.0 + run_miles[i] * 1650.0 + (1200.0 if is_travel else 0.0)
        if is_sick:
            base_steps *= 0.45
        day_steps[i] = float(np.clip(base_steps + rng.normal(0.0, 1750.0), 2200.0, 26000.0))

        ds_val = (
            24.0
            + (5.0 if dow in (0, 1, 2, 3) else -2.0)
            + (18.0 if i in sick_lead_days else (10.0 if is_sick else 0.0))
            + (4.0 if is_travel else 0.0)
            + rng.normal(0.0, 5.5)
        )
        day_stress[i] = float(np.clip(ds_val, 10.0, 75.0))

    # Pre-compute rolling 28d run miles & cycling hours for physiological couplings
    s_run = pd.Series(run_miles).rolling(28, min_periods=1).sum().to_numpy()
    s_cyc_h = (pd.Series(cycling_min) / 60.0).rolling(28, min_periods=1).sum().to_numpy()
    low_step_cut = float(np.percentile(day_steps, 25))

    rows: list[dict[str, Any]] = []
    nights_detail: dict[str, dict[str, Any]] = {}

    hrv_hist = np.full(days, 58.0, dtype=float)

    for i, d in enumerate(dates):
        dl_c = float(daylight_arr[i] - 12.1)
        prev_dow = (d - dt.timedelta(days=1)).weekday()
        is_wknd_night = prev_dow in (4, 5)
        late_bed = bed_h18[i] >= 5.5

        prev_any_run = 1.0 if (i >= 1 and run_miles[i - 1] > 0.0) else 0.0
        two_days_after_run = 1.0 if (i >= 2 and run_miles[i - 2] > 0.0) else 0.0
        prev_long_run = 1.0 if (i >= 1 and run_miles[i - 1] >= 8.0) else 0.0
        two_days_after_long = 1.0 if (i >= 2 and run_miles[i - 2] >= 8.0) else 0.0
        prev_high_stress = 1.0 if (i >= 1 and day_stress[i - 1] >= 32.0) else 0.0
        prev_evening_run = 1.0 if (i >= 1 and run_evening[i - 1] > 0) else 0.0
        sed_72h = 1.0 if (i >= 3 and day_steps[i - 3] <= low_step_cut) else 0.0
        prev_ride_48h = 1.0 if ((i >= 1 and cycling_min[i - 1] >= 20.0) or (i >= 2 and cycling_min[i - 2] >= 20.0)) else 0.0
        prev_yoga = 1.0 if (i >= 1 and yoga_min[i - 1] >= 15.0) else 0.0
        prev_hrv_dev = (hrv_hist[i - 1] - 58.0) if i >= 1 else 0.0

        # Weekend late-night extra penalty + stressor stacking cliff
        wknd_late_pen = 1.0 if (is_wknd_night and bed_h18[i] >= 5.0) else 0.0
        n_stressors = int(late_bed) + int(prev_high_stress) + int(prev_long_run)
        super_cliff = 1.0 if n_stressors >= 2 else 0.0

        cliff = max(0.0, bed_h18[i] - 5.5)
        fitness_tide = 0.09 * s_run[i] + 0.75 * dl_c

        hrv = (
            51.0
            + fitness_tide
            + 0.22 * prev_hrv_dev
            - 3.2 * cliff
            - 4.8 * wknd_late_pen
            - 7.5 * super_cliff
            - 2.2 * prev_any_run
            - 4.2 * prev_long_run
            + 3.0 * two_days_after_run
            + 2.0 * two_days_after_long
            - 3.6 * prev_high_stress
            - 2.4 * prev_evening_run
            - 3.0 * sed_72h
            + 2.5 * prev_ride_48h
            + 2.6 * prev_yoga
            + rng.normal(0.0, 3.3)
        )
        rhr = (
            52.5
            - 0.03 * s_run[i]
            - 0.32 * s_cyc_h[i]
            - 0.35 * dl_c
            + 1.3 * cliff
            + 2.4 * prev_long_run
            - 0.8 * two_days_after_long
            + 1.3 * prev_high_stress
            + 1.1 * sed_72h
            - 0.8 * prev_yoga
            + rng.normal(0.0, 1.3)
        )
        resp_avg = 14.3 + 0.25 * cliff + 0.4 * prev_long_run + rng.normal(0.0, 0.4)
        sleep_stress = (
            15.0
            + 3.0 * cliff
            + 3.8 * wknd_late_pen
            + 5.5 * super_cliff
            + 3.8 * prev_long_run
            + 3.6 * prev_high_stress
            - 2.2 * prev_yoga
            + rng.normal(0.0, 2.6)
        )

        if i in sick_days:
            hrv -= 19.5
            rhr += 7.8
            resp_avg += 2.5
            sleep_stress += 13.0

        if i in travel_days:
            hrv -= 6.0
            rhr += 2.5
            sleep_stress += 4.0

        hrv = float(np.clip(hrv, 22.0, 110.0))
        hrv_hist[i] = hrv
        rhr = float(np.clip(rhr, 38.0, 82.0))
        resp_avg = float(np.clip(resp_avg, 11.0, 22.0))
        sleep_stress = float(np.clip(sleep_stress, 6.0, 55.0))
        sleep_avg_hr = float(np.clip(rhr + 3.5 + 0.1 * sleep_stress + rng.normal(0.0, 1.1), 40.0, 90.0))

        awake_min = float(np.clip(22.0 + 9.0 * cliff + (16.0 if i in sick_days else 0.0) + rng.normal(0.0, 8.0), 6.0, 95.0))
        asleep_h = float(max(3.5, in_bed_h[i] - awake_min / 60.0))
        asleep_min = asleep_h * 60.0
        rem_pct = float(np.clip(22.5 - 1.8 * cliff - 1.5 * prev_long_run + rng.normal(0.0, 2.2), 10.0, 32.0))
        deep_pct = float(np.clip(17.5 + 0.8 * prev_long_run - 1.1 * cliff + rng.normal(0.0, 2.0), 8.0, 28.0))
        rem_min = asleep_min * rem_pct / 100.0
        deep_min = asleep_min * deep_pct / 100.0
        light_min = max(0.0, asleep_min - rem_min - deep_min)

        score = float(
            np.clip(
                76.0
                + 5.2 * (asleep_h - 7.3)
                - 6.2 * cliff
                - 4.8 * wknd_late_pen
                - 6.5 * super_cliff
                - 0.25 * (sleep_stress - 16.0)
                - 4.2 * prev_long_run
                - (14.0 if i in sick_days else 0.0)
                + rng.normal(0.0, 3.5),
                32.0,
                98.0,
            )
        )
        bb_change = float(np.clip(32.0 + 0.7 * (score - 70.0) - 0.5 * sleep_stress + rng.normal(0.0, 6.0), 10.0, 85.0))
        day_bb_wake = float(np.clip(40.0 + bb_change * 0.75, 25.0, 100.0))
        day_bb_high = float(min(100.0, day_bb_wake + rng.uniform(0.0, 6.0)))
        day_bb_low = float(max(5.0, day_bb_wake - 28.0 - 0.55 * day_stress[i] - 0.35 * run_load[i] * 0.2 - rng.uniform(0.0, 10.0)))
        readiness = float(np.clip(62.0 + 1.2 * (hrv - 55.0) - 4.0 * prev_long_run + rng.normal(0.0, 6.0), 10.0, 99.0))

        wake_h = (bed_h18[i] + 18.0 + in_bed_h[i]) % 24.0
        wake_clock = f"{int(wake_h):02d}:{int(round((wake_h % 1.0) * 60)) % 60:02d}"
        bed_clock = fmt_clock(bed_h18[i]) or "22:30"
        pace_day = round(run_min[i] / run_miles[i], 2) if run_miles[i] > 0.25 else None

        rows.append({
            "date": d.isoformat(),
            "sleep_present": 1.0,
            "score": round(score, 1),
            "in_bed_h": round(in_bed_h[i], 2),
            "asleep_h": round(asleep_h, 2),
            "deep_min": round(deep_min, 1),
            "light_min": round(light_min, 1),
            "rem_min": round(rem_min, 1),
            "awake_min": round(awake_min, 1),
            "rem_pct": round(rem_pct, 1),
            "deep_pct": round(deep_pct, 1),
            "awake_count": int(max(1, round(awake_min / 11.0))),
            "sleep_avg_hr": round(sleep_avg_hr, 1),
            "sleep_stress": round(sleep_stress, 1),
            "bed_clock": bed_clock,
            "wake_clock": wake_clock,
            "bed_h18": round(bed_h18[i], 3),
            "wake_h": round(wake_h, 3),
            "tz_offset_h": float(tz_offset[i]),
            "nap_min": 0.0,
            "hrv": round(hrv, 1),
            "rhr": round(rhr, 1),
            "resp_avg": round(resp_avg, 1),
            "spo2_avg": round(float(np.clip(96.5 + rng.normal(0.0, 0.6), 92.0, 99.5)), 1),
            "spo2_low": round(float(np.clip(92.0 + rng.normal(0.0, 1.2), 86.0, 97.0)), 1),
            "bb_change": round(bb_change, 1),
            "readiness": round(readiness, 1),
            "day_steps": round(day_steps[i], 0),
            "day_active_kcal": round(day_steps[i] * 0.04 + run_miles[i] * 85.0, 0),
            "day_stress_avg": round(day_stress[i], 1),
            "day_bb_high": round(day_bb_high, 0),
            "day_bb_low": round(day_bb_low, 0),
            "day_bb_wake": round(day_bb_wake, 0),
            "n_activities": int(run_n[i] + (1 if cycling_min[i] > 0 else 0) + (1 if yoga_min[i] > 0 else 0)),
            "run_n": int(run_n[i]),
            "run_miles": round(run_miles[i], 2),
            "run_min": round(run_min[i], 1),
            "run_load": round(run_load[i], 1),
            "run_avg_hr": None if math.isnan(run_avg_hr[i]) else float(run_avg_hr[i]),
            "run_max_hr": None if math.isnan(run_max_hr[i]) else float(run_max_hr[i]),
            "run_elev_m": round(run_elev_m[i], 1),
            "run_pace_min_mi": pace_day,
            "run_evening": float(run_evening[i]),
            "cycling_min": round(cycling_min[i], 1),
            "yoga_min": round(yoga_min[i], 1),
            "other_min": round(yoga_min[i], 1),
            "load_total": round(run_load[i] + cycling_min[i] * 1.1 + yoga_min[i] * 0.35, 1),
            "wx_daylight_h": round(float(daylight_arr[i]), 2),
            "wx_tmean_f": round(float(wx_tmean[i]), 1),
            "wx_dew_mean_f": round(float(wx_dew[i]), 1),
            "wx_night_temp_f": round(float(wx_night_temp[i]), 1),
            "wx_day_precip_mm": round(float(wx_day_precip[i]), 1),
        })

        if i >= days - 60:
            core = round(awake_min * 0.62, 1)
            last90 = round(awake_min * 0.38, 1)
            nights_detail[d.isoformat()] = {
                "mapping_ok": True,
                "awk_n": 2 if core >= 12 else 1,
                "awk_core_min": core,
                "awk_last90_min": last90,
                "awk_by_hour": {"02": round(core * 0.45, 1), "03": round(core * 0.35, 1), "04": round(core * 0.20, 1)},
            }

    return SourceResult(
        source="demo",
        daily=pd.DataFrame(rows),
        activities=activities,
        nights_detail=nights_detail,
        notes=["Synthetic demo dataset (generated locally; no real user data)."],
    )


class SyntheticAdapter(SourceAdapter):
    name = "demo"
    display_name = "Synthetic Demo Data"
    provides = ("sleep", "hrv", "rhr", "stress", "body_battery", "steps", "activities", "gps_routes")
    limitations = "Synthetic sample dataset for previewing reports and Ask Aura without connecting an account."

    def pull(
        self,
        raw_root: Path,
        since: dt.date | None = None,
        until: dt.date | None = None,
        days: int = DEFAULT_DEMO_DAYS,
        seed: int = DEFAULT_DEMO_SEED,
        **kwargs: Any,
    ) -> dict[str, Any]:
        res = generate_synthetic_data(days=days, end_date=until, seed=seed)
        out_dir = ensure_private_dir(raw_root / "demo")
        cache_file = out_dir / "synthetic.json.gz"
        payload = {
            "daily": res.daily.to_dict(orient="records"),
            "activities": res.activities,
            "nights_detail": res.nights_detail,
        }
        with gzip.open(cache_file, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh)
        try:
            os.chmod(cache_file, 0o600)
        except OSError:
            pass
        return {"source": self.name, "days": len(res.daily), "activities": len(res.activities)}

    def normalize(self, raw_root: Path, home_tz_offset: float | None = None) -> SourceResult:
        cache_file = raw_root / "demo" / "synthetic.json.gz"
        if not cache_file.exists():
            return generate_synthetic_data()
        with gzip.open(cache_file, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        return SourceResult(
            source=self.name,
            daily=pd.DataFrame(payload.get("daily") or []),
            activities=payload.get("activities") or [],
            nights_detail=payload.get("nights_detail") or {},
            notes=[self.limitations],
        )

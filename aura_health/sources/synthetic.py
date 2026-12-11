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
from ..geo import MI_METERS, encode_polyline, haversine_m
from ..schema import fmt_clock
from . import SourceAdapter, SourceResult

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


def _route_points_for_city(
    city: str,
    miles: float,
    variant: int,
    from_home: bool,
    n_pts: int = 56,
) -> list[tuple[float, float]]:
    """Generate a smooth procedural park/waterfront/grid loop scaled to ~miles."""
    prof = _CITY_PROFILES[city]
    heads = prof["trailheads"]
    anchor = prof["home"] if (from_home and prof["home"] is not None) else heads[variant % len(heads)]
    lat0, lng0 = float(anchor[0]), float(anchor[1])
    cos_lat = math.cos(math.radians(lat0))

    target_m = max(1200.0, miles * MI_METERS)
    rot = ((variant * 47) % 360) * math.pi / 180.0
    aspect = 0.55 + 0.35 * ((variant % 4) / 3.0)
    wobble = 0.14 if (variant % 3 == 0) else 0.08
    harm = 2 + (variant % 3)

    # Unit parametric closed loop starting & ending near (0, 0)
    raw_xy: list[tuple[float, float]] = []
    for k in range(n_pts):
        t = 2.0 * math.pi * (k / (n_pts - 1))
        # Shifted ellipse + gentle park bends so start is at (0, 0)
        r_mod = 1.0 + wobble * math.sin(harm * t + 0.5) + 0.06 * math.cos((harm + 1) * t)
        ux = (1.0 - math.cos(t)) * r_mod
        uy = aspect * math.sin(t) * r_mod
        # Grid-like turn flattening on every 4th variant
        if variant % 4 == 2:
            ux = math.copysign(abs(ux) ** 0.85, ux)
            uy = math.copysign(abs(uy) ** 0.85, uy)
        rx = ux * math.cos(rot) - uy * math.sin(rot)
        ry = ux * math.sin(rot) + uy * math.cos(rot)
        raw_xy.append((rx, ry))

    raw_len = sum(math.hypot(raw_xy[i][0] - raw_xy[i - 1][0], raw_xy[i][1] - raw_xy[i - 1][1]) for i in range(1, len(raw_xy)))
    scale = target_m / max(raw_len, 1e-6)

    pts: list[tuple[float, float]] = []
    for rx, ry in raw_xy:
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
    """Create a 26.22-mile synthetic marathon activity with per-second HR and track_stream."""
    miles = 26.22
    dur_min = 224.8  # ~8:34/mi
    dur_sec = int(round(dur_min * 60))
    pts_full = _route_points_for_city("boston", miles=miles, variant=7, from_home=False, n_pts=520)

    # Cumulative distances along pts_full
    cum_m = [0.0]
    for i in range(1, len(pts_full)):
        cum_m.append(cum_m[-1] + haversine_m(pts_full[i - 1][0], pts_full[i - 1][1], pts_full[i][0], pts_full[i][1]))
    total_m = cum_m[-1] or (miles * MI_METERS)

    # Per-second HR curve: warmup 138 -> steady 154 -> cardiac drift 168 -> final kick 179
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
    """Generate ~3.0 years of pre-window GPS runs and rides across Chicago, Seattle, Denver, London, Vancouver."""
    hist_days = 1095
    hist_start = window_start - dt.timedelta(days=hist_days)
    acts: list[dict[str, Any]] = []

    for i in range(hist_days):
        d = hist_start + dt.timedelta(days=i)
        dow = d.weekday()
        frac = i / hist_days

        # City eras over the 3 pre-window years + brief travel trips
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
            # Occasional fast 5K / 10K effort for Hall of Fame variety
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
    days: int = 240,
    end_date: dt.date | None = None,
    seed: int = 202601,
) -> SourceResult:
    """Generate realistic multi-metric health data and multi-year GPS routes without any real user records."""
    rng = np.random.default_rng(seed)
    end_d = end_date or dt.date.today()
    start_d = end_d - dt.timedelta(days=days - 1)
    dates = [start_d + dt.timedelta(days=i) for i in range(days)]

    # Pick deterministic travel window and 2 illness-like windows well inside span
    travel_start = max(35, days // 4)
    travel_days = set(range(travel_start, min(days - 10, travel_start + 5)))
    sick1_start = max(70, days // 2)
    sick2_start = max(110, days - 35)
    sick_days = set(range(sick1_start, min(days - 5, sick1_start + 3))) | set(
        range(sick2_start, min(days - 3, sick2_start + 3))
    )
    sick_lead_days = {sick1_start - 1, sick2_start - 1}

    # Pick one Sunday inside window (away from sick/travel) for the marathon race replay
    target_m = max(18, min(days - 12, days // 3))
    race_idx: int | None = None
    for offset in range(0, 14):
        cand = target_m + offset
        if 10 <= cand < days - 7 and dates[cand].weekday() == 6 and cand not in sick_days and cand not in travel_days:
            race_idx = cand
            break
    if race_idx is None and days >= 14:
        race_idx = min(days - 7, max(7, days // 3))

    # Pre-window multi-year GPS history (Chicago -> Seattle -> Boston + Denver/London/Vancouver trips)
    activities: list[dict[str, Any]] = _generate_historical_gps_activities(start_d, rng)

    # First pass: generate daytime schedule (runs, steps, stress, bedtimes)
    run_miles = np.zeros(days, dtype=float)
    run_min = np.zeros(days, dtype=float)
    run_load = np.zeros(days, dtype=float)
    run_avg_hr = np.full(days, np.nan, dtype=float)
    run_max_hr = np.full(days, np.nan, dtype=float)
    run_elev_m = np.zeros(days, dtype=float)
    run_evening = np.zeros(days, dtype=float)
    run_n = np.zeros(days, dtype=float)
    cycling_min = np.zeros(days, dtype=float)
    other_min = np.zeros(days, dtype=float)
    day_steps = np.zeros(days, dtype=float)
    day_stress = np.zeros(days, dtype=float)
    bed_h18 = np.zeros(days, dtype=float)
    in_bed_h = np.zeros(days, dtype=float)
    tz_offset = np.full(days, -5.0, dtype=float)

    for i, d in enumerate(dates):
        dow = d.weekday()  # 0=Mon..6=Sun
        is_travel = i in travel_days
        is_sick = i in sick_days

        if is_travel:
            tz_offset[i] = -7.0
        elif 3 <= d.month <= 10:
            tz_offset[i] = -4.0
        else:
            tz_offset[i] = -5.0

        # Bedtime (hours after 18:00): Friday/Saturday nights tend later
        # Note: row i is wake date D, so row i's bedtime happened on evening D-1.
        prev_dow = (d - dt.timedelta(days=1)).weekday()
        base_bed = 4.6 + (1.35 if prev_dow == 4 else 0.7 if prev_dow == 5 else 0.0)
        if is_travel:
            base_bed += 0.8
        bed_h18[i] = float(np.clip(base_bed + rng.normal(0.0, 0.55), 2.8, 8.6))

        # Time in bed (shorter if very late bedtime)
        late_pen = max(0.0, bed_h18[i] - 5.5) * 0.45
        in_bed_h[i] = float(np.clip(8.1 - late_pen + rng.normal(0.0, 0.45), 5.0, 9.8))

        if race_idx is not None and i == race_idx:
            race_act, r_mi, r_min, r_hr, r_mx = _make_marathon_payload(d.isoformat(), rng)
            run_n[i] = 1.0
            run_miles[i] = r_mi
            run_min[i] = r_min
            run_load[i] = float(race_act["load"])
            run_avg_hr[i] = r_hr
            run_max_hr[i] = r_mx
            run_elev_m[i] = float(race_act["elev_m"])
            run_evening[i] = 0.0
            activities.append(race_act)
        else:
            # Runs: Mon, Wed, Fri easy; Sun long run (>= 8 mi most weeks); Sat occasional cross-train; Denver runs on travel
            did_run = False
            mi = 0.0
            start_hr_clock = 7.5
            city = "denver" if is_travel else "boston"
            if not is_sick:
                if is_travel:
                    if i in (travel_start + 1, travel_start + 3):
                        did_run = True
                        mi = float(round(rng.uniform(4.2, 6.8), 2))
                        start_hr_clock = 8.0
                elif dow == 6 and rng.random() < 0.82:
                    did_run = True
                    mi = float(np.clip(9.2 + rng.normal(0.0, 1.4), 6.5, 13.5))
                    start_hr_clock = 8.0
                elif dow in (0, 2, 4) and rng.random() < 0.72:
                    did_run = True
                    mi = float(np.clip(4.6 + rng.normal(0.0, 0.9), 2.8, 7.2))
                    start_hr_clock = 18.2 if (dow == 2 and rng.random() < 0.4) else 7.5

            if did_run:
                pace = float(np.clip(8.9 - 0.002 * i + rng.normal(0.0, 0.25), 7.8, 10.2))
                dur_m = mi * pace
                hr = float(np.clip(142.0 + (mi - 4.5) * 1.4 + rng.normal(0.0, 4.0), 128.0, 174.0))
                mx = float(min(192.0, hr + rng.uniform(10.0, 22.0)))
                elev = float(max(10.0, mi * rng.uniform(10.0, 24.0)))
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
                    "name": "Long Run" if mi >= 8.0 else ("Evening Run" if end_clock >= 18.0 else "Morning Run"),
                    "polyline": encode_polyline(pts, 5),
                    "start_latlng": [pts[0][0], pts[0][1]],
                })
            elif dow == 5 and not is_sick and not is_travel and rng.random() < 0.35:
                cmin = float(round(rng.uniform(35.0, 65.0), 1))
                cmi = round(cmin * 0.25, 2)
                cycling_min[i] = cmin
                pts = _route_points_for_city("boston", miles=cmi, variant=i + 1500, from_home=False, n_pts=48)
                activities.append({
                    "id": f"demo_ride_{d.isoformat()}",
                    "source": "demo",
                    "date": d.isoformat(),
                    "start": f"{d.isoformat()}T10:00:00",
                    "type": "cycling",
                    "is_run": False,
                    "miles": cmi,
                    "min": cmin,
                    "avg_hr": 134.0,
                    "max_hr": 156.0,
                    "elev_m": 120.0,
                    "pace_min_mi": None,
                    "load": round(cmin * 1.1, 1),
                    "name": "Easy Spin",
                    "polyline": encode_polyline(pts, 5),
                    "start_latlng": [pts[0][0], pts[0][1]],
                })

        base_steps = 6800.0 + run_miles[i] * 1650.0 + (1200.0 if is_travel else 0.0)
        if is_sick:
            base_steps *= 0.45
        day_steps[i] = float(np.clip(base_steps + rng.normal(0.0, 1500.0), 2200.0, 26000.0))
        day_stress[i] = float(
            np.clip(
                24.0
                + (5.0 if dow in (0, 1, 2, 3) else -2.0)
                + (10.0 if is_sick else 0.0)
                + (4.0 if is_travel else 0.0)
                + rng.normal(0.0, 5.5),
                10.0,
                75.0,
            )
        )

    # Second pass: generate overnight physiology on row i (driven by night i bedtime + day i-1 exposure)
    rows: list[dict[str, Any]] = []
    nights_detail: dict[str, dict[str, Any]] = {}

    for i, d in enumerate(dates):
        prev_long_run = 1.0 if (i >= 1 and run_miles[i - 1] >= 8.0) else 0.0
        two_days_after_long = 1.0 if (i >= 2 and run_miles[i - 2] >= 8.0) else 0.0
        prev_high_stress = 1.0 if (i >= 1 and day_stress[i - 1] >= 33.0) else 0.0
        prev_evening_run = 1.0 if (i >= 1 and run_evening[i - 1] > 0) else 0.0

        # Bedtime cliff effect above 23:30 (bed_h18 = 5.5)
        cliff = max(0.0, bed_h18[i] - 5.5)
        slow_fitness_trend = 3.5 * math.sin(2 * math.pi * i / 365.0) + 0.015 * i

        # HRV (ms)
        hrv = (
            58.0
            + slow_fitness_trend
            - 4.2 * cliff
            - 5.5 * prev_long_run
            + 2.2 * two_days_after_long
            - 3.8 * prev_high_stress
            - 3.0 * prev_evening_run
            + rng.normal(0.0, 3.6)
        )
        # Resting HR (bpm)
        rhr = (
            51.0
            - 0.008 * i
            + 1.6 * cliff
            + 2.6 * prev_long_run
            - 0.8 * two_days_after_long
            + 1.4 * prev_high_stress
            + rng.normal(0.0, 1.4)
        )
        resp_avg = 14.3 + 0.25 * cliff + 0.4 * prev_long_run + rng.normal(0.0, 0.4)
        sleep_stress = 15.0 + 3.2 * cliff + 4.0 * prev_long_run + 3.5 * prev_high_stress + rng.normal(0.0, 2.8)

        # Illness-like injections (plus evening-before lead signal)
        if i in sick_lead_days:
            hrv -= 10.5
            rhr += 4.5
            resp_avg += 1.4
            sleep_stress += 7.0
        elif i in sick_days:
            hrv -= 17.0
            rhr += 7.0
            resp_avg += 2.3
            sleep_stress += 12.0

        if i in travel_days:
            hrv -= 6.0
            rhr += 2.5
            sleep_stress += 4.0

        hrv = float(np.clip(hrv, 22.0, 110.0))
        rhr = float(np.clip(rhr, 38.0, 82.0))
        resp_avg = float(np.clip(resp_avg, 11.0, 22.0))
        sleep_stress = float(np.clip(sleep_stress, 6.0, 55.0))
        sleep_avg_hr = float(np.clip(rhr + 3.5 + 0.1 * sleep_stress + rng.normal(0.0, 1.1), 40.0, 90.0))

        # Sleep stages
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
                - 6.8 * cliff
                - 0.25 * (sleep_stress - 16.0)
                - 4.5 * prev_long_run
                - (14.0 if i in sick_days else 0.0)
                + rng.normal(0.0, 3.8),
                32.0,
                98.0,
            )
        )
        bb_change = float(np.clip(32.0 + 0.7 * (score - 70.0) - 0.5 * sleep_stress + rng.normal(0.0, 6.0), 10.0, 85.0))
        day_bb_wake = float(np.clip(40.0 + bb_change * 0.75, 25.0, 100.0))
        day_bb_high = float(min(100.0, day_bb_wake + rng.uniform(0.0, 6.0)))
        day_bb_low = float(max(5.0, day_bb_wake - 35.0 - 0.5 * run_load[i] * 0.2 - rng.uniform(0.0, 15.0)))
        readiness = float(np.clip(62.0 + 1.2 * (hrv - 55.0) - 4.0 * prev_long_run + rng.normal(0.0, 6.0), 10.0, 99.0))

        wake_h = ((bed_h18[i] + 18.0 + in_bed_h[i]) % 24.0)
        wake_clock = f"{int(wake_h):02d}:{int(round((wake_h % 1.0) * 60)) % 60:02d}"
        bed_clock = fmt_clock(bed_h18[i]) or "22:30"

        pace_day = round(run_min[i] / run_miles[i], 2) if run_miles[i] > 0.25 else None

        row = {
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
            "n_activities": int(run_n[i] + (1 if cycling_min[i] > 0 else 0)),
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
            "other_min": round(other_min[i], 1),
            "load_total": round(run_load[i] + cycling_min[i] * 1.1, 1),
        }
        rows.append(row)

        if i >= days - 60:
            core = round(awake_min * 0.62, 1)
            last90 = round(awake_min * 0.38, 1)
            nights_detail[d.isoformat()] = {
                "mapping_ok": True,
                "awk_n": 2 if core >= 12 else 1,
                "awk_core_min": core,
                "awk_last90_min": last90,
                "awk_by_hour": {
                    "02": round(core * 0.45, 1),
                    "03": round(core * 0.35, 1),
                    "04": round(core * 0.20, 1),
                },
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
        days: int = 240,
        seed: int = 202601,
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

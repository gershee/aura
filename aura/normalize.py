"""Project Aura v2 — raw cache -> normalized daily table keyed by WAKE date.

Row for date D = the night that ENDED on the morning of D (Garmin's calendarDate) + the daytime
facts of calendar day D (steps, stress, Body Battery, training). Daytime facts are prefixed
`day_`/`run_`/`load_` so a module can never confuse "the night before" with "the day after":
    exposure on day D  ->  outcome in row D+1 (the following night).

Raw payloads stay in raw/; this module only reads them. Writes:
    data/daily.csv            one row per date (0600)
    data/nights_detail.json   per-night awakenings / epoch summaries for nights that still carry
                              timelines (Garmin keeps them ~4 months)
"""
from __future__ import annotations

import datetime as dt
import gzip
import itertools
import json
import os
import statistics
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

CANON = {"deep": "deepSleepSeconds", "light": "lightSleepSeconds",
         "rem": "remSleepSeconds", "awake": "awakeSleepSeconds"}
RUN_TYPES = ("running", "trail_running", "treadmill_running", "track_running", "street_running",
             "indoor_running", "virtual_run", "ultra_run")
MI = 1609.344
DEV_COLS = ("score", "hrv", "rhr", "deep_min", "rem_min", "awake_min", "sleep_stress", "resp_avg", "bb_change",
            "rem_pct", "deep_pct", "sleep_avg_hr", "in_bed_h")


# ------------------------------------------------------------------ io
def _load(endpoint: str, key: str):
    p = config.RAW / endpoint / f"{key}.json.gz"
    if not p.exists():
        return None
    try:
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            rec = json.load(fh)
    except Exception:  # noqa: BLE001
        return None
    return rec.get("data") if rec and rec.get("ok") else None


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _wall(ms):
    """Garmin 'Local' epoch ms = wall clock encoded as if it were UTC."""
    if not isinstance(ms, (int, float)):
        return None
    return dt.datetime.fromtimestamp(ms / 1000.0, dt.timezone.utc).replace(tzinfo=None)


def _utc(v):
    if v is None:
        return None
    try:
        if isinstance(v, (int, float)):
            return dt.datetime.fromtimestamp(v / 1000.0, dt.timezone.utc)
        t = dt.datetime.fromisoformat(str(v).replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------ sleep timeline
def derive_level_mapping(segments, dto):
    totals: dict[float, float] = {}
    for s in segments:
        totals[s["level"]] = totals.get(s["level"], 0.0) + s["sec"]
    targets = {name: float(dto.get(key) or 0) for name, key in CANON.items()}
    levels = list(totals)
    if not levels or not any(targets.values()):
        return {}, float("inf")
    names = list(CANON)
    best_map, best_err = {}, float("inf")
    for chosen in itertools.permutations(names, len(levels)):
        err = sum(abs(totals[lvl] - targets[name]) for lvl, name in zip(levels, chosen))
        err += sum(targets[n] for n in names if n not in chosen)
        if err < best_err:
            best_map, best_err = {lvl: name for lvl, name in zip(levels, chosen)}, err
    return best_map, best_err


def night_detail(raw: dict, tz: dt.tzinfo) -> dict | None:
    """Awakenings (>=60 s, after onset; last 90 min reported separately), SpO2 and HR summaries.

    Arrays live at the TOP level of the sleep payload, not inside dailySleepDTO (see skill notes).
    """
    levels = raw.get("sleepLevels") or []
    if not levels:
        return None
    dto = raw.get("dailySleepDTO") or {}
    segs = []
    for s in levels:
        a, b = _utc(s.get("startGMT")), _utc(s.get("endGMT"))
        if a and b:
            segs.append({"start": a.astimezone(tz), "end": b.astimezone(tz),
                         "level": float(s.get("activityLevel", -1)), "sec": max(0.0, (b - a).total_seconds())})
    mapping, err = derive_level_mapping(segs, dto)
    declared = sum(float(dto.get(k) or 0) for k in CANON.values())
    ok = err <= max(180, 0.05 * max(declared, 1))
    onset_i = next((i for i, s in enumerate(segs) if mapping.get(s["level"]) != "awake"), None)
    if onset_i is None:
        return {"mapping_ok": ok, "awakenings": [], "awk_n": 0, "awk_core_min": 0.0, "awk_last90_min": 0.0}
    end = segs[-1]["end"]
    awk, core, last90 = [], 0.0, 0.0
    for s in segs[onset_i:]:
        if mapping.get(s["level"]) == "awake" and s["sec"] >= 60:
            m = s["sec"] / 60
            is_last = (end - s["start"]).total_seconds() <= 90 * 60
            awk.append({"clock": s["start"].strftime("%H:%M"), "min": round(m, 1), "last90": is_last})
            if is_last:
                last90 += m
            else:
                core += m
    by_hour: dict[str, float] = {}
    for a in awk:
        if not a["last90"]:
            h = a["clock"][:2]
            by_hour[h] = round(by_hour.get(h, 0.0) + a["min"], 1)

    # SpO2 epochs: values <=0 are non-readings; sustained dip = >=3 consecutive epochs <90
    sp = [(e.get("spo2Reading"), e.get("readingConfidence")) for e in (raw.get("wellnessEpochSPO2DataDTOList") or [])]
    sp = [(int(v), c) for v, c in sp if isinstance(v, (int, float)) and v > 0]
    below = [v < 90 for v, _ in sp]
    dips, run = 0, 0
    for b in below:
        run = run + 1 if b else 0
        if run == 3:
            dips += 1
    hr = [int(h["value"]) for h in (raw.get("sleepHeartRate") or []) if isinstance(h.get("value"), (int, float))]
    mv = [float(m.get("activityLevel", 0)) for m in (raw.get("sleepMovement") or [])
          if isinstance(m.get("activityLevel"), (int, float))]
    return {
        "mapping_ok": ok,
        "awakenings": awk,
        "awk_n": sum(1 for a in awk if not a["last90"]),
        "awk_core_min": round(core, 1),
        "awk_last90_min": round(last90, 1),
        "awk_by_hour": by_hour,
        "spo2_epochs": len(sp),
        "spo2_below90_pct": round(100 * sum(below) / len(sp), 1) if sp else None,
        "spo2_sustained_dips": dips if sp else None,
        "sleep_hr_min": min(hr) if hr else None,
        "sleep_hr_mean": round(statistics.mean(hr), 1) if hr else None,
        "movement_mean": round(statistics.mean(mv), 2) if mv else None,
    }


# ------------------------------------------------------------------ per-day row
def sleep_row(day: str, raw: dict | None) -> dict:
    r: dict = {"date": day}
    if not raw:
        return r
    dto = raw.get("dailySleepDTO") or {}
    if not dto or not dto.get("sleepStartTimestampGMT"):
        return r
    g0, g1 = _num(dto.get("sleepStartTimestampGMT")), _num(dto.get("sleepEndTimestampGMT"))
    l0, l1 = _num(dto.get("sleepStartTimestampLocal")), _num(dto.get("sleepEndTimestampLocal"))
    off = round((l0 - g0) / 3.6e6, 2) if (g0 is not None and l0 is not None) else None
    bed, wake = _wall(l0), _wall(l1)
    asleep = _num(dto.get("sleepTimeSeconds"))
    deep, light, rem, awake = (_num(dto.get(k)) for k in (CANON["deep"], CANON["light"], CANON["rem"], CANON["awake"]))
    unmeas = _num(dto.get("unmeasurableSleepSeconds")) or 0.0
    in_bed_h = (g1 - g0) / 3.6e6 if (g0 is not None and g1 is not None) else None
    score = ((dto.get("sleepScores") or {}).get("overall") or {}).get("value")
    hrvsum = {}
    r.update({
        "sleep_present": 1,
        "score": _num(score),
        "feedback": dto.get("sleepScoreFeedback"),
        "in_bed_h": round(in_bed_h, 3) if in_bed_h else None,
        "asleep_h": round(asleep / 3600, 3) if asleep else None,
        "deep_min": deep / 60 if deep is not None else None,
        "light_min": light / 60 if light is not None else None,
        "rem_min": rem / 60 if rem is not None else None,
        "awake_min": awake / 60 if awake is not None else None,
        "unmeasurable_min": unmeas / 60,
        "nap_min": (_num(dto.get("napTimeSeconds")) or 0) / 60,
        "rem_pct": (100 * rem / asleep) if (rem is not None and asleep) else None,
        "deep_pct": (100 * deep / asleep) if (deep is not None and asleep) else None,
        "awake_count": _num(dto.get("awakeCount")),
        "restless_moments": _num(raw.get("restlessMomentsCount")),
        "sleep_avg_hr": _num(dto.get("avgHeartRate")),
        "sleep_stress": _num(dto.get("avgSleepStress")),
        "resp_avg": _num(dto.get("averageRespirationValue")),
        "resp_low": _num(dto.get("lowestRespirationValue")),
        "resp_high": _num(dto.get("highestRespirationValue")),
        "spo2_avg": _num(dto.get("averageSpO2Value")),
        "spo2_low": _num(dto.get("lowestSpO2Value")),
        "rhr": _num(raw.get("restingHeartRate")),
        "hrv": _num(raw.get("avgOvernightHrv")),
        "hrv_status": raw.get("hrvStatus"),
        "bb_change": _num(raw.get("bodyBatteryChange")),
        "bed_clock": bed.strftime("%H:%M") if bed else None,
        "wake_clock": wake.strftime("%H:%M") if wake else None,
        "bed_h18": round(((bed.hour + bed.minute / 60) - 18) % 24, 3) if bed else None,   # hours after 18:00
        "wake_h": round(wake.hour + wake.minute / 60, 3) if wake else None,
        "tz_offset_h": off,
        "sleep_from_device": 1 if dto.get("sleepFromDevice") else 0,
        "sleep_confirmed": 1 if dto.get("sleepWindowConfirmed") else 0,
        "sleep_version": dto.get("sleepVersion"),
        "rem_capable": 1 if dto.get("deviceRemCapable") else 0,
    })
    return r


def hrv_row(raw) -> dict:
    if not isinstance(raw, dict):
        return {}
    s = raw.get("hrvSummary") or {}
    base = s.get("baseline") or {}
    return {"hrv_last_night": _num(s.get("lastNightAvg")), "hrv_weekly": _num(s.get("weeklyAvg")),
            "hrv_5min_high": _num(s.get("lastNight5MinHigh")), "hrv_status_api": s.get("status"),
            "hrv_base_low": _num(base.get("balancedLow")), "hrv_base_high": _num(base.get("balancedUpper"))}


def stats_row(raw) -> dict:
    if not isinstance(raw, dict):
        return {}
    s = raw

    def m(k):
        v = _num(s.get(k))
        return v / 60 if v is not None else None

    return {
        "day_steps": _num(s.get("totalSteps")), "day_distance_m": _num(s.get("totalDistanceMeters")),
        "day_active_kcal": _num(s.get("activeKilocalories")), "day_floors": _num(s.get("floorsAscended")),
        "day_mod_min": _num(s.get("moderateIntensityMinutes")), "day_vig_min": _num(s.get("vigorousIntensityMinutes")),
        "day_stress_avg": _num(s.get("averageStressLevel")), "day_stress_max": _num(s.get("maxStressLevel")),
        "day_stress_high_min": m("highStressDuration"), "day_stress_med_min": m("mediumStressDuration"),
        "day_rest_min": m("restStressDuration"),
        "day_bb_high": _num(s.get("bodyBatteryHighestValue")), "day_bb_low": _num(s.get("bodyBatteryLowestValue")),
        "day_bb_charged": _num(s.get("bodyBatteryChargedValue")), "day_bb_drained": _num(s.get("bodyBatteryDrainedValue")),
        "day_bb_wake": _num(s.get("bodyBatteryAtWakeTime")),
        "day_rhr": _num(s.get("restingHeartRate")), "day_hr_max": _num(s.get("maxHeartRate")), "day_hr_min": _num(s.get("minHeartRate")),
        "day_sleeping_h": (_num(s.get("sleepingSeconds")) or 0) / 3600 if s.get("sleepingSeconds") is not None else None,
        "day_resp_waking": _num(s.get("avgWakingRespirationValue")),
        "day_spo2_avg": _num(s.get("averageSpo2")), "day_spo2_low": _num(s.get("lowestSpo2")),
        "day_highly_active_min": m("highlyActiveSeconds"), "day_active_min": m("activeSeconds"),
        "day_sedentary_min": m("sedentarySeconds"),
    }


def readiness_row(raw) -> dict:
    if isinstance(raw, list) and raw:
        raw = raw[0]
    if not isinstance(raw, dict):
        return {}
    return {"readiness": _num(raw.get("score")), "readiness_level": raw.get("level"),
            "recovery_time_h": (_num(raw.get("recoveryTime")) or 0) / 60 if raw.get("recoveryTime") is not None else None,
            "acute_load": _num(raw.get("acuteLoad")), "acwr_pct": _num(raw.get("acwrFactorPercent")),
            "readiness_hrv_pct": _num(raw.get("hrvFactorPercent")),
            "readiness_sleep_hist_pct": _num(raw.get("sleepHistoryFactorPercent")),
            "readiness_stress_hist_pct": _num(raw.get("stressHistoryFactorPercent"))}


# ------------------------------------------------------------------ activities -> per day
def activities_by_day() -> tuple[dict[str, dict], list[dict]]:
    idx = _load("activities", "index") or []
    per: dict[str, dict] = {}
    runs: list[dict] = []
    for a in idx:
        start = (a.get("startTimeLocal") or "")[:19]
        if not start:
            continue
        d = start[:10]
        typ = (a.get("activityType") or {}).get("typeKey") or "other"
        dur_min = (_num(a.get("duration")) or 0) / 60
        load = _num(a.get("activityTrainingLoad")) or 0
        row = per.setdefault(d, {"n_activities": 0, "load_total": 0.0, "run_n": 0, "run_miles": 0.0, "run_min": 0.0,
                                 "run_load": 0.0, "run_hr_x_min": 0.0, "run_hr_min_w": 0.0, "run_max_hr": None,
                                 "run_elev_m": 0.0, "run_aerobic_te": None, "run_first_start_h": None,
                                 "run_last_end_h": None, "cycling_min": 0.0, "other_min": 0.0, "trail_run": 0,
                                 "run_vo2max": None, "run_treadmill": 0})
        row["n_activities"] += 1
        row["load_total"] += load
        start_h = int(start[11:13]) + int(start[14:16]) / 60
        if typ in RUN_TYPES:
            dist = _num(a.get("distance")) or 0
            row["run_n"] += 1
            row["run_miles"] += dist / MI
            row["run_min"] += dur_min
            row["run_load"] += load
            hr = _num(a.get("averageHR"))
            if hr:
                row["run_hr_x_min"] += hr * dur_min
                row["run_hr_min_w"] += dur_min
            mx = _num(a.get("maxHR"))
            row["run_max_hr"] = max(mx or 0, row["run_max_hr"] or 0) or None
            row["run_elev_m"] += _num(a.get("elevationGain")) or 0
            te = _num(a.get("aerobicTrainingEffect"))
            if te is not None:
                row["run_aerobic_te"] = max(te, row["run_aerobic_te"] or 0)
            row["run_first_start_h"] = start_h if row["run_first_start_h"] is None else min(row["run_first_start_h"], start_h)
            end_h = start_h + dur_min / 60
            row["run_last_end_h"] = end_h if row["run_last_end_h"] is None else max(row["run_last_end_h"], end_h)
            if "trail" in typ:
                row["trail_run"] = 1
            if "treadmill" in typ or "indoor" in typ:
                row["run_treadmill"] = 1
            v = _num(a.get("vO2MaxValue"))
            if v:
                row["run_vo2max"] = v
            runs.append({"id": a.get("activityId"), "date": d, "start": start, "type": typ, "miles": dist / MI,
                         "min": dur_min, "avg_hr": hr, "max_hr": mx, "pace_min_mi": (dur_min / (dist / MI)) if dist > 400 else None,
                         "load": load, "aerobic_te": te, "anaerobic_te": _num(a.get("anaerobicTrainingEffect")),
                         "elev_m": _num(a.get("elevationGain")), "cadence": _num(a.get("averageRunningCadenceInStepsPerMinute")),
                         "vo2max": v, "name": a.get("activityName"), "location": a.get("locationName"),
                         "avg_speed": _num(a.get("averageSpeed")), "max_speed": _num(a.get("maxSpeed")),
                         "temp": _num(a.get("minTemperature")), "bb_diff": _num(a.get("differenceBodyBattery")),
                         "steps": _num(a.get("steps"))})
        elif "cycling" in typ or "biking" in typ:
            row["cycling_min"] += dur_min
        else:
            row["other_min"] += dur_min
    for d, row in per.items():
        row["run_avg_hr"] = (row["run_hr_x_min"] / row["run_hr_min_w"]) if row["run_hr_min_w"] else None
        row["run_pace_min_mi"] = (row["run_min"] / row["run_miles"]) if row["run_miles"] > 0.25 else None
        row["run_evening"] = 1 if (row["run_last_end_h"] is not None and row["run_last_end_h"] >= 18.0) else 0
        del row["run_hr_x_min"], row["run_hr_min_w"]
    return per, runs


# ------------------------------------------------------------------ build
def _centered_baseline(vals, half: int = 17, gap: int = 3, min_n: int = 10) -> np.ndarray:
    """Median of vals[t-half..t-gap-1] U vals[t+gap+1..t+half]; NaN where fewer than min_n values."""
    v = np.asarray(vals, float)
    n = len(v)
    out = np.full(n, np.nan)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        idx = np.r_[lo:max(lo, i - gap), min(hi, i + gap + 1):hi]
        if len(idx) == 0:
            continue
        b = v[idx]
        b = b[~np.isnan(b)]
        if len(b) >= min_n:
            out[i] = np.median(b)
    return out


def build(write: bool = True) -> tuple[pd.DataFrame, dict, list[dict]]:
    sleep_days = sorted(p.name[:-8] for p in (config.RAW / "sleep").glob("*.json.gz"))
    stats_days = sorted(p.name[:-8] for p in (config.RAW / "stats").glob("*.json.gz"))
    if not sleep_days and not stats_days:
        raise SystemExit("no raw data; run aura.pull first")
    first = min(sleep_days[0] if sleep_days else stats_days[0], stats_days[0] if stats_days else sleep_days[0])
    last = max(sleep_days[-1] if sleep_days else "", stats_days[-1] if stats_days else "")
    per_day_acts, runs = activities_by_day()
    rows, details = [], {}
    d = dt.date.fromisoformat(first)
    end = dt.date.fromisoformat(last)
    while d <= end:
        key = d.isoformat()
        raw_sleep = _load("sleep", key)
        row = sleep_row(key, raw_sleep)
        row.update(hrv_row(_load("hrv", key)))
        row.update(stats_row(_load("stats", key)))
        row.update(readiness_row(_load("readiness", key)))
        row.update(per_day_acts.get(key, {}))
        if raw_sleep and row.get("sleep_present"):
            off = row.get("tz_offset_h")
            tz = dt.timezone(dt.timedelta(hours=off)) if off is not None else config.LOCAL_TZ
            det = night_detail(raw_sleep, tz)
            if det:
                details[key] = det
                for k in ("mapping_ok", "awk_n", "awk_core_min", "awk_last90_min", "spo2_epochs", "spo2_below90_pct",
                          "spo2_sustained_dips", "sleep_hr_min", "sleep_hr_mean", "movement_mean"):
                    row[k] = det.get(k)
        rows.append(row)
        d += dt.timedelta(days=1)

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["dow"] = df["date"].dt.day_name().str[:3]
    df["month"] = df["date"].dt.month
    df["season"] = df["month"].map(lambda m: "winter" if m in (12, 1, 2) else "spring" if m in (3, 4, 5)
                                   else "summer" if m in (6, 7, 8) else "fall")
    # fall-backs and derived fields
    if "hrv" in df and "hrv_last_night" in df:
        df["hrv"] = df["hrv"].fillna(df["hrv_last_night"])
    if "rhr" in df and "day_rhr" in df:
        df["rhr"] = df["rhr"].fillna(df["day_rhr"])
    for c in ("run_miles", "run_load", "load_total", "run_n", "run_min", "run_evening", "n_activities"):
        if c in df:
            df[c] = df[c].fillna(0.0)
    # rolling training exposure (ending on the row's own day D)
    df["run_miles_7d"] = df["run_miles"].rolling(7, min_periods=1).sum()
    df["run_miles_28d"] = df["run_miles"].rolling(28, min_periods=1).sum()
    df["load_7d"] = df["load_total"].rolling(7, min_periods=1).sum()
    df["load_28d"] = df["load_total"].rolling(28, min_periods=1).sum()
    df["acwr"] = df["load_7d"] / (df["load_28d"] / 4).replace(0, np.nan)
    df["steps_7d_mean"] = df["day_steps"].rolling(7, min_periods=3).mean()
    df["late_bed"] = (df["bed_h18"] >= 6.0).astype("float")      # onset at/after midnight (local)
    df.loc[df["bed_h18"].isna(), "late_bed"] = np.nan
    df["very_late_bed"] = (df["bed_h18"] >= 7.5).astype("float")  # 01:30 or later
    df.loc[df["bed_h18"].isna(), "very_late_bed"] = np.nan
    home_offsets = config.HOME_OFFSET_HOURS
    df["away"] = df["tz_offset_h"].map(lambda o: np.nan if pd.isna(o) else float(o not in home_offsets))
    # deviation from the person's own CENTERED 5-week median (nights t-17..t-4 and t+4..t+17; the
    # +-3-night core is excluded so an effect cannot sit inside its own baseline). Centered, not
    # trailing, so that an upward fitness trend does not leave every night "above baseline" and so
    # that "periods when I run a lot are also periods when my HRV is high" cannot pose as a next-night effect.
    for c in DEV_COLS:
        if c in df:
            df[c + "_dev"] = df[c] - _centered_baseline(df[c].values)

    if write:
        config.ensure_dirs()
        p = config.DATA / "daily.csv"
        df.to_csv(p, index=False)
        os.chmod(p, 0o600)
        pj = config.DATA / "nights_detail.json"
        pj.write_text(json.dumps(details))
        os.chmod(pj, 0o600)
        pr = config.DATA / "runs.json"
        pr.write_text(json.dumps(runs, default=str))
        os.chmod(pr, 0o600)
    return df, details, runs


def load_daily() -> pd.DataFrame:
    df = pd.read_csv(config.DATA / "daily.csv", parse_dates=["date"])
    return df


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Per-year availability of the key fields (what the device/API actually gave us)."""
    g = df.groupby(df["date"].dt.year)
    out = pd.DataFrame({
        "days": g.size(),
        "sleep_nights": g["score"].count() if "score" in df else 0,
        "hrv_nights": g["hrv"].count() if "hrv" in df else 0,
        "rhr_days": g["rhr"].count() if "rhr" in df else 0,
        "spo2_nights": g["spo2_avg"].count() if "spo2_avg" in df else 0,
        "timeline_nights": g["awk_n"].count() if "awk_n" in df else 0,
        "steps_days": g["day_steps"].count() if "day_steps" in df else 0,
        "run_days": g["run_n"].apply(lambda s: int((s > 0).sum())) if "run_n" in df else 0,
        "away_nights": g["away"].sum() if "away" in df else 0,
    })
    return out


if __name__ == "__main__":
    df, det, runs = build()
    print(f"daily rows: {len(df)}  {df['date'].min().date()} -> {df['date'].max().date()}  nights with timeline: {len(det)}  runs: {len(runs)}")
    print(coverage(df).to_string())

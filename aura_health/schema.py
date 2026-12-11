"""Canonical daily table schema and human-readable label mapping."""
from __future__ import annotations

import math

DEV_COLS: tuple[str, ...] = (
    "score",
    "hrv",
    "rhr",
    "deep_min",
    "rem_min",
    "awake_min",
    "sleep_stress",
    "resp_avg",
    "bb_change",
    "rem_pct",
    "deep_pct",
    "sleep_avg_hr",
    "in_bed_h",
    "asleep_h",
)

# Documented columns in normalized daily.csv (wake-date keyed YYYY-MM-DD).
CANONICAL_COLUMNS: tuple[str, ...] = (
    "date",
    # Sleep
    "sleep_present",
    "score",
    "in_bed_h",
    "asleep_h",
    "deep_min",
    "light_min",
    "rem_min",
    "awake_min",
    "rem_pct",
    "deep_pct",
    "awake_count",
    "sleep_avg_hr",
    "sleep_stress",
    "bed_clock",
    "wake_clock",
    "bed_h18",
    "wake_h",
    "tz_offset_h",
    "nap_min",
    # Recovery / vitals
    "hrv",
    "rhr",
    "resp_avg",
    "spo2_avg",
    "spo2_low",
    "bb_change",
    "readiness",
    # Daytime
    "day_steps",
    "day_active_kcal",
    "day_stress_avg",
    "day_bb_high",
    "day_bb_low",
    "day_bb_wake",
    "day_bb_drained",
    # Activities
    "n_activities",
    "run_n",
    "run_miles",
    "run_min",
    "run_load",
    "run_avg_hr",
    "run_max_hr",
    "run_elev_m",
    "run_pace_min_mi",
    "run_evening",
    "cycling_min",
    "cycling_h_28d",
    "yoga_min",
    "other_min",
    "load_total",
    # Derived
    "dow",
    "month",
    "season",
    "away",
    "clean_home",
    "ev_tags",
    "late_bed",
    "very_late_bed",
    "run_miles_7d",
    "run_miles_28d",
    "load_7d",
    "load_28d",
    "acwr",
    "steps_7d_mean",
)

HUMAN_LABELS: dict[str, str] = {
    "date": "Date",
    "sleep_present": "Sleep recorded",
    "score": "Sleep score",
    "in_bed_h": "Time in bed (h)",
    "asleep_h": "Time asleep (h)",
    "deep_min": "Deep sleep (min)",
    "light_min": "Light sleep (min)",
    "rem_min": "REM sleep (min)",
    "awake_min": "Awake time in bed (min)",
    "rem_pct": "REM share (%)",
    "deep_pct": "Deep sleep share (%)",
    "awake_count": "Awakenings",
    "sleep_avg_hr": "Average HR asleep (bpm)",
    "sleep_stress": "Sleep stress",
    "bed_clock": "Bedtime",
    "wake_clock": "Wake time",
    "bed_h18": "Bedtime (hours after 6 PM)",
    "wake_h": "Wake hour",
    "tz_offset_h": "Timezone offset (h)",
    "nap_min": "Nap minutes",
    "hrv": "Overnight HRV (ms)",
    "rhr": "Resting heart rate (bpm)",
    "resp_avg": "Respiration rate (/min)",
    "spo2_avg": "Average SpO2 (%)",
    "spo2_low": "Lowest SpO2 (%)",
    "bb_change": "Overnight Body Battery recharge",
    "readiness": "Training readiness",
    "day_steps": "Daily steps",
    "day_active_kcal": "Active calories (kcal)",
    "day_stress_avg": "Daytime stress",
    "day_bb_high": "Body Battery peak",
    "day_bb_low": "Body Battery low",
    "day_bb_wake": "Body Battery at wake",
    "day_bb_drained": "Daytime Body Battery drain",
    "n_activities": "Activities count",
    "run_n": "Runs count",
    "run_miles": "Run distance (mi)",
    "run_min": "Run duration (min)",
    "run_load": "Run training load",
    "run_avg_hr": "Run average HR (bpm)",
    "run_max_hr": "Run max HR (bpm)",
    "run_elev_m": "Run elevation gain (m)",
    "run_pace_min_mi": "Run pace (min/mi)",
    "run_evening": "Evening run",
    "cycling_min": "Cycling (min)",
    "cycling_h_28d": "28-day cycling hours",
    "yoga_min": "Yoga (min)",
    "other_min": "Other activity (min)",
    "load_total": "Total training load",
    "dow": "Day of week",
    "month": "Month",
    "season": "Season",
    "away": "Away / different timezone",
    "clean_home": "Clean home night",
    "ev_tags": "Event tags",
    "late_bed": "Late bedtime (midnight+)",
    "very_late_bed": "Very late bedtime (1:30 AM+)",
    "run_miles_7d": "7-day run mileage (mi)",
    "run_miles_28d": "28-day run mileage (mi)",
    "load_7d": "7-day training load",
    "load_28d": "28-day training load",
    "acwr": "Acute-to-chronic workload ratio",
    "steps_7d_mean": "7-day average steps",
}


def humanize_column(col: str) -> str:
    """Return a plain-English label for any canonical or *_dev column name."""
    if col in HUMAN_LABELS:
        return HUMAN_LABELS[col]
    if col.endswith("_dev"):
        base = col[:-4]
        return f"{HUMAN_LABELS.get(base, base)} vs 5-week baseline"
    return col.replace("_", " ").capitalize()


def fmt_clock(h18: float | None) -> str | None:
    """Convert hours-after-18:00 into HH:MM 24h clock string."""
    if h18 is None or (isinstance(h18, float) and math.isnan(h18)):
        return None
    total_min = int(round(((float(h18) + 18.0) % 24.0) * 60.0)) % (24 * 60)
    return f"{total_min // 60:02d}:{total_min % 60:02d}"

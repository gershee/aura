# Data Sources Guide

Aura normalizes every source into a single **wake-date-keyed daily table** (`~/.aura/data/daily.csv`) and an activities list (`~/.aura/data/activities.json`). You can enable one or multiple sources; Aura merges columns by source priority (`garmin` > `apple_health` > `health_connect` > `strava`) and deduplicates overlapping activities.

---

## 1. Garmin Connect

- **Provides:** Sleep stages & sleep score, overnight HRV, resting HR, respiration, SpO2, daytime stress, Body Battery, steps, and activities (summary + start coordinates).
- **Install extra:** `pip install "aura-health[garmin] @ git+https://github.com/gershee/aura"`
- **Setup:** Run `aura setup`, select Garmin Connect, and enter your email, password, and MFA code if prompted. OAuth tokens are cached locally under `~/.aura/tokens/garmin/` (mode `0600`).
- **Limits:** Relies on the unofficial community `garminconnect` / `garth` libraries. Garmin may occasionally invalidate cached tokens or ask for MFA again. Activity pulls include summaries and start coordinates only (no automatic GPX/FIT track download; optionally drop `.gpx` files into `~/.aura/raw/garmin/gpx/<activityId>.gpx` or pair with Strava / Apple Health for full route polylines).

---

## 2. Apple Health (`export.zip` / `export.xml`)

- **Provides:** Sleep analysis (`InBed`, `Awake`, `AsleepCore`, `AsleepDeep`, `AsleepREM`), HRV (SDNN), resting HR, respiratory rate, SpO2, steps, workouts, and GPS workout routes (`workout-routes/*.gpx`).
- **How to export:**
  1. Open the **Health** app on your iPhone.
  2. Tap your profile picture in the top right.
  3. Tap **Export All Health Data** and save or AirDrop `export.zip` to your computer.
- **Setup & import:** Point `aura setup` (or `aura pull --source apple_health --import-path /path/to/export.zip`) at your `export.zip` or `export.xml`. Aura streams `export.xml` with `iterparse` so large multi-year exports stay memory-light.
- **Limits:** Apple Health records HRV as SDNN (whereas Garmin reports overnight RMSSD) and does not provide Garmin sleep scores or Body Battery.

---

## 3. Android Health Connect / Google Fit

Android Health Connect stores data locally on your phone and **does not offer a cloud/server API**. Aura supports:

1. **Google Takeout Fit ZIP** containing `Daily activity metrics.csv`
2. **A documented CSV file** exported from any Health Connect / fitness exporter app

### Documented CSV Schema

Only `date` (`YYYY-MM-DD`) is required; include whichever columns your exporter provides:

| Column | Type / Unit | Notes |
| --- | --- | --- |
| `date` | `YYYY-MM-DD` | Wake date (morning date for sleep) |
| `asleep_h` | float (hours) | Total sleep duration |
| `in_bed_h` | float (hours) | Time in bed (estimated if omitted) |
| `deep_min`, `rem_min`, `light_min`, `awake_min` | float (minutes) | Sleep stage durations |
| `sleep_score` | float (0–100) | Optional sleep score |
| `bedtime`, `waketime` | `HH:MM` (24h) | Bedtime and wake clock times |
| `hrv_ms` | float (ms) | Overnight/morning HRV |
| `rhr_bpm` | float (bpm) | Resting heart rate |
| `resp_rate` | float (/min) | Breathing rate |
| `spo2_pct` | float (%) | Blood oxygen |
| `steps` | int | Daily step count |
| `active_kcal` | float | Active calories |
| `stress_avg` | float | Daytime stress score |
| `run_miles`, `run_min`, `run_avg_hr` | float | Daily running summary |

Note: Encrypted or raw binary `.db` Health Connect backups cannot be parsed directly without exporting to CSV first.

---

## 4. Strava API

- **Provides:** Activities (distance, duration, pace, elevation), GPS polylines/streams (`summary_polyline` + `latlng`), and heart-rate streams.
- **Does NOT provide:** Sleep, overnight HRV, resting HR, steps, or Body Battery. If Strava is your only source, sleep/recovery modules skip themselves cleanly.
- **Setup:**
  1. Go to `https://www.strava.com/settings/api` and create a free personal API application.
  2. Set **Authorization Callback Domain** to `127.0.0.1`.
  3. Run `aura setup`, choose Strava, enter your Client ID & Client Secret, and approve in the browser tab that opens (`http://127.0.0.1:8789/callback`).

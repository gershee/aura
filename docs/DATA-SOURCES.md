# Supported Data Sources & Schema

Aura v2 supports multiple wearable platforms and activity trackers simultaneously, merging them by priority into one normalized schema (`~/.aura/data/daily.csv`, `~/.aura/data/activities.json`, and `~/.aura/data/nights_detail.json`).

For quick per-source setup walkthroughs and Health Connect CSV column tables, see [docs/sources.md](sources.md).

---

## 1. Multi-Source Adapters & Priority

When multiple sources are enabled in `~/.config/aura/config.toml` (`garmin`, `apple_health`, `health_connect`, `strava`), Aura merges daily metrics in priority order:

`garmin` -> `apple_health` -> `health_connect` -> `strava` -> `demo`

- **Daily columns**: High-priority non-null values fill each date first; lower-priority sources fill any gaps.
- **Activities**: Deduplicated across sources by `(start_minute, sport_category, distance)` so wearing a watch synced to both Garmin and Strava never double-counts mileage, while preserving whichever source carries full GPS polylines and HR streams.

| Adapter | Primary Strengths | Missing / Skipped Behavior |
| --- | --- | --- |
| **Garmin Connect** | Full sleep architecture & scores, overnight HRV (RMSSD), resting HR, sleep stress, Body Battery, steps, activities | Missing route polylines unless paired with Strava/Apple Health or local GPX files |
| **Apple Health** | Streaming `export.zip`/`export.xml` import: sleep stages, SDNN HRV, RHR, respiration, SpO2, steps, workouts + `workout-routes/*.gpx` | Lacks Garmin sleep score & Body Battery; those metrics & dependent cards gate off cleanly |
| **Health Connect / Google Fit** | Local CSV or Google Takeout Fit ZIP daily summaries & workouts | No cloud API; lacks GPS streams unless paired with Strava |
| **Strava API** | Activities, detailed polylines (`summary_polyline` + `latlng` stream), second-by-second HR streams | Lacks sleep & overnight HRV; all sleep/HRV modules and deep-insight cards gate themselves off |
| **Demo (`aura demo`)** | Complete 1,120-day deterministic dataset covering running, cycling, yoga, multi-city travel, marathon HR stream, weather & illness episodes | Synthetic only (zero real user data) |

---

## 2. Optional Context Sources

Configure under `[context]` in `~/.config/aura/config.toml`:

```toml
[context]
lat = 42.36
lon = -71.06
tz_name = "America/New_York"
calendar_ics = ["~/Calendars/personal.ics"]
```

- **Local `.ics` Calendars (`ics.py`, `context.py`)**: Parsed purely with Python's standard library (recurring events, timezones, all-day travel detection, busy hours, late 8 PM+ starts). Enables `calendar_load` findings and the **Schedule & recovery** deep insight card. Without `.ics` paths, both skip cleanly.
- **Keyless Weather & Solar Daylight (`context.py`, `modules/weather.py`)**: Reads cached Open-Meteo archive JSONs when present (`refresh=False` during normal report generation and tests; `AURA_OFFLINE=1` disables all network calls). Astronomical daylight hours (`approx_daylight_hours`) require only latitude and zero network access.

---

## 3. Feature Gating Reference

| Feature / Card | Minimum Requirements |
| --- | --- |
| **Today Hero & Recovery Debt** | Sleep/HRV/RHR history (`>= 7` clean nights for fallback, `>= 14` ideal) |
| **Run Fitness (`runfit`, `fitness`, `training`)** | `>= 5–10` logged runs (reliable outdoor HR runs for economy/pace@150) |
| **Deep Insights Cards 1–5** | Daily sleep + HRV + stress (`run_couch_wave` also uses run miles; `baseline_map` adapts to available predictors) |
| **Deep Insights Card 6 (Calendar)** | `>= 15` calendar days and `>= 60` clean day pairs with significant HRV/stress contrast |
| **Deep Insights Card 7 (Heat Economy)** | `>= 40` reliable outdoor HR runs with temperature/dew data |
| **Deep Insights Card 8 (Sick Early Warning)** | `>= 3` detected illness-like onsets + clean baseline days |
| **Long-History Cards 9–13** | `>= 365` days span; Cards 12–13 also gate on `>= 12–20` logged cycling or yoga days |

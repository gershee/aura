# How Aura Works

Aura (`aura_health`) turns multi-source wearable exports and activity streams into a unified daily recovery model, statistical findings, interactive deep-insight cards, GPS Universe visualizations, and grounded natural-language Q&A—without third-party cloud storage or external web requests in generated reports.

---

## 1. End-to-End Pipeline

1. **Adapters (`aura_health/sources/`)**: Pull or stream-parse data from Garmin Connect, Apple Health (`export.zip` / `export.xml` + GPX), Android Health Connect / Google Fit CSV or Takeout ZIP, Strava API (activities + streams), or the built-in 1,120-day deterministic `demo` generator.
2. **Normalization (`aura_health/normalize.py`, `schema.py`)**: Align every source onto a continuous **wake-date** calendar (`YYYY-MM-DD`) merged by source priority (`garmin > apple_health > health_connect > strava`), deduplicate overlapping activities by start timestamp/duration/distance, backfill daily cycling and yoga minutes from activities, and compute:
   - Centered 5-week clean-home deviations (`_dev`, excluding away/travel and flagged illness windows) so multi-month seasonal waves do not confound short-lag regressions.
   - Rolling 7-day / 28-day running mileage, 28-day cycling hours, ACWR load ratios, daytime Body Battery drain (`day_bb_drained`), and bedtime hours after 18:00 (`bed_h18`).
   - Dynamic home timezone offset detection (accounting for DST automatically) to flag away/travel nights (`away`).
3. **Optional Context (`aura_health/context.py`, `ics.py`)**: When configured, reads local `.ics` calendars (extracting daily event counts, busy hours, late starts after 8 PM, and schedule categories cleanly) and cached Open-Meteo archive weather + offline solar daylight duration (`approx_daylight_hours`).
4. **Statistical Modules (`aura_health/modules/`)**:
   - **Pre-pass (`anomaly`)**: Flags multi-day strain/illness-like anomalies and marks those windows so downstream regression models keep clean baselines pure.
   - **Core Recovery & Pattern Modules**: `recovery` (exponential recovery debt, readiness status, and canonical `vital_usual_ranges`), `rhythm` (weekday vs weekend patterns), `lagged` (1–3 day lagged outcomes with block bootstrap), `thresholds` (BIC-selected hinge detection), `recipes` (top vs bottom sleep nights), `sleeparch` (REM/deep ratios & fragmentation), `regimes` (multi-month block shifts), and `travel` (timezone rebound).
   - **Training, Economy & Context Modules**: `runfit` (HR reliability screening filtering cadence-lock spikes, efficiency factor `EF`, pace at 150 bpm, and aerobic decoupling), `fitness` (pace-at-fixed-HR trends & heat-adjusted checks), `training` (26-week volume, boom-bust swings, long-run spacing), `weather` (temperature/dew-point impacts on economy and sleep), and `calendar_load` (busy vs light schedule effects).
   - **Plain-English Translation (`aura_health/ledes.py`)**: Translates module statistics into concise human titles and ledes while preserving underlying numeric stats.
5. **Gated Deep Insights Engine (`aura_health/insights/`)**: Computes up to 13 interactive SVG insight cards directly from in-memory frames (`dataset.py`, `compute.py`, `stats_utils.py`, `render.py`):
   - Every card checks source column presence, sample size, and statistical significance before rendering; unsupported cards drop silently without placeholders or errors.
   - Multi-year cards (`weekend_sleep_shift`, `run_freq_economy`, `seasonal_daylight_swing`, `cycling_recovery`, `yoga_recovery`) additionally require `>= 365` days of span (and cycling/yoga logs for the cross-training/mobility cards).
6. **Self-Contained Report & Universe (`report.py`, `universe.py`, `universe_ui.py`)**:
   - **Today Hero & Sparklines**: Both the Today usual-range bars and the 30-day sparkline reference bands query one shared helper (`vital_usual_ranges`) so status pills, medians, and 10th–90th percentile bands never drift apart.
   - **Universe Visuals**: Embedded Natural Earth coastline TopoJSON globe, zoomable/pannable canvas route maps, chapter eras, weekly volume calendar, hall of fame, and second-by-second marathon HR replay—all protected by default GPS privacy zones (300m start/end trim + 500m home cluster masking).
7. **Grounded Q&A (`ask.py`, `fact_pack.py`, `llm.py`, `server.py`)**: Builds a compact fact pack (recent vitals, baseline ranges, top findings, deep insight summaries, activity totals) and sends only that anonymized summary to the user's configured LLM provider (`anthropic`, `gemini`, `openai`-compatible local/cloud endpoint, or `none`).

---

## 2. Statistical Safeguards

- **Circular block bootstrap &amp; Benjamini–Hochberg FDR** (`stats.py`, `modules/`): Report findings modules preserve multi-day autocorrelation with circular-block bootstrap confidence intervals and control false discoveries across tested lags and metrics with Benjamini–Hochberg q-values.
- **HC3-robust OLS &amp; Ridge regularization** (`insights/stats_utils.py`, `insights/compute.py`): Personal insight cards use OLS with HC3 heteroskedasticity-robust standard errors (and Ridge regression in the pre-bed forecaster) with unadjusted p-values and no FDR.
- **BIC model selection** requires nonlinear hinges (bedtime cliffs, heat thresholds) to outperform linear models by at least 2 BIC points.
- **Zero raw code leakage**: UI templates strip `NaN`/`None` artifacts and humanize internal keys before HTML output.

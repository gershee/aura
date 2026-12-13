# Aura

[![CI](https://github.com/gershee/aura/actions/workflows/ci.yml/badge.svg)](https://github.com/gershee/aura/actions/workflows/ci.yml)

**Local-first personal health insight engine, Universe training maps, and "Ask Aura" Q&A.**

Aura merges data from your watches and fitness apps into a phone-first, self-contained HTML health report—combining last-night recovery bars, plain-English findings, a gated 13-card statistical deep-insights suite, interactive **Universe** maps (3D globe, every-mile city maps, calendar heatmap, HR race replay), and a grounded Q&A assistant.

> *Note: **v1 = Garmin-only engine, see tag `v1`**. Aura v2 (`aura_health`) unifies multi-source adapters, Universe visuals, and Ask Aura with v1's deep statistical insight engine.*

## What you get

<table>
  <tr>
    <td align="center"><img src="docs/screenshots/today.png" width="190" alt="Today readiness hero"><br><sub><b>Today hero &amp; usual ranges</b></sub></td>
    <td align="center"><img src="docs/screenshots/hero-globe.png" width="190" alt="Hero 3D globe"><br><sub><b>Hero 3D globe</b></sub></td>
    <td align="center"><img src="docs/screenshots/every-mile-map.png" width="190" alt="Every-mile city map"><br><sub><b>Every-mile map</b></sub></td>
    <td align="center"><img src="docs/screenshots/race-replay.png" width="190" alt="Race HR replay"><br><sub><b>Race HR replay</b></sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/calendar.png" width="190" alt="Weekly calendar heatmap"><br><sub><b>Weekly heatmap</b></sub></td>
    <td align="center"><img src="docs/screenshots/insights.png" width="190" alt="Statistical deep insights"><br><sub><b>Deep insights</b></sub></td>
    <td align="center"><img src="docs/screenshots/ask-aura.png" width="190" alt="Ask Aura Q&A"><br><sub><b>Ask Aura Q&amp;A</b></sub></td>
    <td align="center"><img src="docs/screenshots/desktop-overview.png" width="190" alt="Desktop overview"><br><sub><b>Desktop overview</b></sub></td>
  </tr>
</table>

<p align="center"><img src="docs/screenshots/desktop-overview.png" width="760" alt="Desktop overview"></p>

## One-line install

```sh
curl -fsSL https://raw.githubusercontent.com/gershee/aura/main/install.sh | sh
```

Or try it from a local clone:

```sh
sh install.sh
```

Python 3.10+ is required. `install.sh` creates an isolated virtual environment at `~/.aura/venv`, installs `aura-health` (providing the `aura` CLI), and launches the interactive `aura setup` wizard.

## Quick start

```sh
aura demo                  # Generate the 1,120-day sample report + Universe visuals (zero setup)
aura setup                 # Configure your AI model (optional) and data sources
aura pull                  # Fetch / import your latest health data
aura report                # Build and open your phone-first HTML report (Today + Deep Insights + Universe)
aura universe              # Build the standalone Universe page (globe, maps, race replay)
aura ask "Why was my HRV low last week?"
aura serve                 # Localhost web UI (http://127.0.0.1:8765) with report + Ask Aura
```

## Supported data sources

| Source | What you get | Limits / notes |
| --- | --- | --- |
| **Garmin Connect** | Sleep stages & score, overnight HRV, resting HR, stress, Body Battery, steps, activities (summary + start coordinates) | Uses unofficial community library (`pip install 'aura-health[garmin]'`); supports MFA. Pair with Strava or Apple Health for full GPS polylines unless dropping local GPX files. |
| **Apple Health** | Sleep analysis, HRV (SDNN), resting HR, respiration, SpO2, steps, workouts + GPS routes (`workout-routes/*.gpx`) | Manual iPhone `export.zip` / `export.xml` import (streaming XML parser) |
| **Android Health Connect / Google Fit** | Sleep, HRV, resting HR, steps, activities (whatever your exporter includes) | No cloud API exists for Health Connect; imports CSV or Google Takeout Fit ZIP |
| **Strava API** | Activities + GPS polylines/streams + heart-rate streams | **Activities only** — sleep and HRV modules & cards gate themselves off unless paired with another source |
| **Optional context (`.ics` & Open-Meteo)** | Local calendar busy/late-evening tags + keyless daily/hourly weather & astronomical daylight | Entirely optional and offline-safe (`AURA_OFFLINE=1` or `refresh=false`) |
| **Demo (`aura demo`)** | 1,120-day (>3 year) multi-city dataset: sleep, HRV, RHR, street/park GPS runs, cycling, yoga, marathon HR replay, travel, weather, illness episodes | Generated deterministically on your machine |

See [docs/DATA-SOURCES.md](docs/DATA-SOURCES.md) and [docs/sources.md](docs/sources.md) for adapter details, column coverage, and Health Connect CSV format.

## Deep Insights & Universe

Every HTML report is **100% self-contained** (zero third-party HTTP/CDN calls) and opens with:

1. **Today Hero & Shared Baselines**: Recovery verdict, readiness status, and horizontal usual-range bars anchored to the same 60-night clean baseline helper (`vital_usual_ranges`) used by the 30-day sparkline bands.
2. **Deep Insights Engine**: Up to 13 gated statistical cards rendered as responsive charts and plain-English takeaways—automatically hiding any card whose required source metrics or history length (`≥ 1 year` for multi-year cards) are missing:
   - Weekend bedtime cliff, Stressor budget, Tonight's pre-bed HRV forecaster, Multi-day run/couch wave, Multi-year baseline decomposition, Calendar schedule & recovery, Run economy in heat & rest spacing, Evening illness-onset early warning, plus 5 generic long-history cards: **Weekend sleep shift by year**, **Run frequency vs aerobic pace**, **Seasonal daylight swing**, **Cycling & cross-training recovery**, and **Yoga & mobility recovery** (flagged with an `Early lead` badge).
3. **14 Insight Modules**: Recovery debt, weekly rhythm, lagged responses, hinge thresholds, best/worst night recipes, sleep architecture, multi-month regimes, anomaly watch, travel/jet-lag rebound, run HR reliability & economy (`runfit`), aerobic fitness (`fitness`), training load (`training`), weather effects (`weather`), and calendar load (`calendar_load`).
4. **Aura Universe**: 3D rotatable landmass globe, zoomable/pannable every-mile city heat maps, chapter eras, weekly volume calendar, hall of fame, second-by-second marathon HR race replay, and body tie-in.

## Privacy zones (GPS routes)

Because Aura runs locally and writes portable HTML files, **GPS privacy zones are ON by default**:

- **Route end trimming (`trim_m = 300`)**: trims the first and last 300 meters of every GPS route and replay track.
- **Home cluster masking (`privacy_radius_m = 500`)**: automatically detects frequent start clusters and masks start markers and segments inside them.

Configure in `~/.config/aura/config.toml` or pass `--no-privacy` to `aura universe`.

## Statistical honesty

- Outcomes are evaluated against a **centered 5-week clean baseline** (excluding surrounding days and tagged illness/travel windows) so slow seasonal shifts do not masquerade as acute effects.
- Comparisons report **circular-block bootstrap** confidence intervals and **Benjamini-Hochberg FDR** q-values.
- Thresholds (such as bedtime or heat cliffs) are only claimed when a piecewise-linear hinge beats a straight line by BIC.
- Unsupported modules and cards gate themselves off silently with plain explanations rather than guessing.

See [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md) for architecture and methodology, and [docs/AGENT-INSTALL.md](docs/AGENT-INSTALL.md) for non-interactive setup by automation or coding agents.

## Privacy & medical disclaimer

- **Everything runs locally.** Raw exports, normalized tables, and HTML reports live under `~/.aura/` (mode `0600`).
- **Credentials stay private.** Tokens and API keys live in your OS keychain (`keyring`) or `~/.config/aura/credentials.json` (`0600`).
- **No silent uploads.** Nothing leaves your machine unless you invoke `aura ask` or the Ask box in `aura serve`, which sends a compact statistical summary (never raw files or keys) to your chosen LLM provider. Choose `none` for 100% offline use.
- **Not a medical device.** Aura is a personal analytics tool and does not diagnose, treat, or prevent any medical condition.

## License & credits

MIT License — **Gersh Labs**. See [LICENSE](LICENSE).
Bundled simplified world coastline TopoJSON comes from [Natural Earth](https://www.naturalearthdata.com/) (Public Domain) via [world-atlas](https://github.com/topojson/world-atlas) (ISC License). See [NOTICE](NOTICE).

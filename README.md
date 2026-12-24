# Aura

[![CI](https://github.com/gershee/aura/actions/workflows/ci.yml/badge.svg)](https://github.com/gershee/aura/actions/workflows/ci.yml)

**A local-first health report, training atlas, and Q&A hub built from your own watch and fitness data.**

[aura.gershee.com](https://aura.gershee.com) · [Live demo](https://aura.gershee.com/demo/) · [Hosted beta](https://tryaura.gershee.com)

<p align="center"><img src="docs/screenshots/hub-desktop.png" width="820" alt="Aura local hub showing today's recovery verdict, Explore tiles, and Ask Aura"></p>

- **Know where you stand today.** One calm page pairs last night's sleep, overnight HRV, and resting heart rate against your personal normal range, with plain-English takeaways and patterns from your own history.
- **See every mile you have logged.** Aura builds a cinematic 3D globe that flies year by year through your training chapters, zoomable city route maps, a weekly heatmap calendar, a hall of fame, and a second-by-second marathon heart-rate replay.
- **Ask questions on your own machine.** `aura serve` opens a private local hub where you can browse your report, explore Universe, pick a custom window and data types with Crunch, and ask plain-English questions grounded in your numbers.

## Tour

<table>
  <tr>
    <td align="center"><img src="docs/screenshots/today.png" width="190" alt="Today recovery view"><br><sub><b>Today &amp; usual ranges</b></sub></td>
    <td align="center"><img src="docs/screenshots/hero-globe.png" width="190" alt="Year-by-year 3D globe intro"><br><sub><b>Year-by-year globe</b></sub></td>
    <td align="center"><img src="docs/screenshots/every-mile-map.png" width="190" alt="Every-mile city map"><br><sub><b>Every-mile city map</b></sub></td>
    <td align="center"><img src="docs/screenshots/race-replay.png" width="190" alt="Race heart-rate replay"><br><sub><b>Race HR replay</b></sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/calendar.png" width="190" alt="Weekly training calendar heatmap"><br><sub><b>Weekly heatmap</b></sub></td>
    <td align="center"><img src="docs/screenshots/insights.png" width="190" alt="Personal pattern cards"><br><sub><b>Personal patterns</b></sub></td>
    <td align="center"><img src="docs/screenshots/ask-crunch.png" width="190" alt="Ask Aura and Crunch panel"><br><sub><b>Ask Aura &amp; Crunch</b></sub></td>
    <td align="center"><img src="docs/screenshots/desktop-overview.png" width="190" alt="Desktop side-by-side globe and map"><br><sub><b>Desktop atlas view</b></sub></td>
  </tr>
</table>

<p align="center"><img src="docs/screenshots/desktop-overview.png" width="820" alt="Desktop overview with side-by-side globe and city map"></p>

## Try it in 60 seconds

Requires Python 3.10+.

```sh
curl -fsSL https://raw.githubusercontent.com/gershee/aura/main/install.sh | sh
aura demo
```

`install.sh` sets up an isolated virtual environment under `~/.aura/venv`, installs the `aura` CLI, and launches setup. `aura demo` builds a 3-year multi-city sample report and opens it in your browser with zero accounts or API keys needed.

Once installed, the core workflow is a few short commands:

```sh
aura setup                 # Connect data sources and an optional AI model
aura pull                  # Sync or import your latest exports
aura report                # Build your self-contained HTML health report
aura universe              # Build the standalone globe, maps, and race replay
aura serve                 # Open the local hub on http://127.0.0.1:8765 (--llm none for offline)
aura ask "How did I sleep this week?"
```

Prefer cloning locally? Run `sh install.sh` from the repository root.

## Data sources

Aura merges whichever sources you connect and automatically skips any view whose metrics are missing.

| Source | What it brings in | Notes &amp; honest limits |
| --- | --- | --- |
| **Garmin Connect** | Sleep, HRV, resting HR, stress, Body Battery, steps, activities | Uses an unofficial community library (`pip install "aura-health[garmin] @ git+https://github.com/gershee/aura"`); MFA supported. Add Strava or GPX files for full route lines. |
| **Apple Health** | Sleep, HRV (SDNN), resting HR, respiration, SpO2, steps, workouts + GPX routes | Manual iPhone `export.zip` / `export.xml` import. |
| **Health Connect / Google Fit** | Sleep, HRV, resting HR, steps, activities | No cloud API exists for Health Connect; imports CSV or Google Takeout ZIP. |
| **Strava API** | Activities, GPS polylines, and heart-rate streams | **Activities only** — sleep and HRV views stay hidden unless paired with another source. |
| **Optional context** | Local `.ics` calendar density + cached weather and daylight | Off unless configured; works offline with cached data. |
| **Demo (`aura demo`)** | 1,120 days of sample sleep, HRV, runs, rides, yoga, travel, and a marathon replay | Generated deterministically on your machine. |

See [docs/DATA-SOURCES.md](docs/DATA-SOURCES.md) and [docs/sources.md](docs/sources.md) for export formats and coverage details.

## Privacy

- **Local-first by default.** Raw exports, normalized tables, and generated HTML reports stay under `~/.aura/` (`0600` permissions). Reports make zero external HTTP or CDN calls.
- **GPS privacy zones are ON by default.** Every route and race replay trims the first and last 300 m (`trim_m = 300`) and masks starts within 500 m of detected home clusters (`privacy_radius_m = 500`). Configure in `~/.config/aura/config.toml` or pass `--no-privacy` to `aura universe`.
- **Keys stay out of reports.** Tokens and API keys live in your OS keychain (`keyring`) or `~/.config/aura/credentials.json` (`0600`).
- **What Ask Aura sends.** Only `aura ask`, the Ask box, or Crunch in `aura serve` ever contacts an AI provider—and it sends a compact text summary of your selected window (never raw files or keys). Pass `--llm none` or choose `none` in setup to run 100% offline.
- **Not a medical device.** Aura is a personal analytics tool and does not diagnose, treat, or prevent any medical condition.

## How it works

Aura lines up your watch data, workouts, and optional weather or calendar context onto a single daily timeline, compares last night to your own normal range, checks which habits actually move your recovery and running pace, and packs the result into portable HTML files alongside the interactive Universe atlas.

<details>
<summary>Statistical methodology</summary>

- **Centered 5-week clean baselines:** Daily outcomes are compared against a centered clean-home window (excluding surrounding days and tagged illness or travel periods) so slow seasonal drifts do not masquerade as acute effects.
- **Resampling &amp; multiple testing:** The report's findings use block-bootstrap confidence intervals, because neighbouring days are alike, and Benjamini-Hochberg q-values, because many lags and metrics are tested. The insight cards don't have that second correction. They come from regressions with HC3 robust errors (Ridge for the pre-bed forecast) and show plain p-values, so some will be flukes.
- **Honest thresholds:** Nonlinear cliffs (such as bedtime or heat inflection points) are only surfaced when a piecewise-linear hinge beats a straight line by BIC.
- **Silent gating:** Patterns that lack enough history, required metrics, or reliable signal stay hidden rather than guessing.

Read the full walkthrough in [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md). For non-interactive setup by scripts or coding agents, see [docs/AGENT-INSTALL.md](docs/AGENT-INSTALL.md).

</details>

---

Looking for the original Garmin-only engine? See tag `v1`.

**License &amp; credits:** MIT License — **Gersh Labs** ([LICENSE](LICENSE)). Bundled simplified world coastlines come from [Natural Earth](https://www.naturalearthdata.com/) (Public Domain) via [world-atlas](https://github.com/topojson/world-atlas) (ISC License). See [NOTICE](NOTICE).

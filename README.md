# Aura

**Local-first personal health insight engine and "Ask Aura" Q&A.**

Aura turns exports or syncs from your watch and fitness apps into a phone-friendly HTML health report—showing recovery debt, bedtime thresholds, weekly rhythm, post-run recovery curves, and early-warning strain signals—plus interactive **Universe** maps (3D globe, every-mile city maps, calendar heatmap, HR race replay) and a grounded natural-language Q&A assistant.

## What you get

<table>
  <tr>
    <td align="center"><img src="docs/screenshots/hero-globe.png" width="190" alt="Hero 3D globe"><br><sub><b>Hero globe</b></sub></td>
    <td align="center"><img src="docs/screenshots/every-mile-map.png" width="190" alt="Every-mile city map"><br><sub><b>Every-mile map</b></sub></td>
    <td align="center"><img src="docs/screenshots/race-replay.png" width="190" alt="Race HR replay"><br><sub><b>Race HR replay</b></sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/calendar.png" width="190" alt="Weekly calendar heatmap"><br><sub><b>Weekly heatmap</b></sub></td>
    <td align="center"><img src="docs/screenshots/insights.png" width="190" alt="Statistical health insights"><br><sub><b>Personal insights</b></sub></td>
    <td align="center"><img src="docs/screenshots/ask-aura.png" width="190" alt="Ask Aura Q&A"><br><sub><b>Ask Aura Q&amp;A</b></sub></td>
  </tr>
</table>

<p align="center"><img src="docs/screenshots/desktop-overview.png" width="680" alt="Desktop overview"></p>

## One-line install

```sh
curl -fsSL https://raw.githubusercontent.com/aura-health/aura/main/install.sh | sh
```

Or try it from a local clone:

```sh
sh install.sh
```

Python 3.10+ is required. `install.sh` creates an isolated virtual environment at `~/.aura/venv`, installs `aura`, and launches the plain-English `aura setup` wizard.

## Quick start

```sh
aura demo                  # Generate a sample report + Universe visuals from synthetic data
aura setup                 # Configure your AI model (optional) and data sources
aura pull                  # Fetch / import your latest health data
aura report                # Build and open your phone-first HTML report (with Universe)
aura universe              # Build just the standalone Universe page (globe, maps, race replay)
aura ask "Why was my HRV low last week?"
aura serve                 # Localhost web UI (http://127.0.0.1:8765) with report + Ask Aura
```

## Supported data sources

| Source | What you get | Limits / notes |
| --- | --- | --- |
| **Garmin Connect** | Sleep stages & score, overnight HRV, resting HR, stress, Body Battery, steps, activities (summary + start coordinates) | Uses unofficial community library (`pip install 'aura-health[garmin]'`); supports MFA. No automatic GPX/FIT track download (pair with Strava or Apple Health for full route polylines). |
| **Apple Health** | Sleep analysis, HRV (SDNN), resting HR, respiration, SpO2, steps, workouts + GPS routes (`workout-routes/*.gpx`) | Manual iPhone `export.zip` / `export.xml` import (streaming XML parser) |
| **Android Health Connect / Google Fit** | Sleep, HRV, resting HR, steps, activities (whatever your exporter includes) | No cloud API exists for Health Connect; daily summaries only (no GPS tracks); imports CSV or Google Takeout Fit ZIP |
| **Strava API** | Activities + GPS polylines/streams + heart-rate streams | **Activities only** — sleep and HRV insights are skipped unless paired with another source |
| **Demo (`aura demo`)** | Full synthetic dataset (sleep, HRV, RHR, multi-city GPS runs, marathon HR replay, travel, strain episodes) | Generated locally for testing and previews |

See [docs/sources.md](docs/sources.md) for detailed setup instructions and the Health Connect CSV schema.

## Privacy zones (GPS routes)

Because Aura runs locally and produces self-contained HTML files you may want to keep private or share safely, **GPS privacy zones are ON by default**:

- **Route end trimming (`trim_m = 300`)**: trims the first and last 300 meters of every GPS route and replay track.
- **Home cluster masking (`privacy_radius_m = 500`)**: automatically detects frequent start clusters and hides start dots and route segments within 500 meters of them.

Configure or disable privacy zones in `~/.config/aura/config.toml`:

```toml
[privacy]
enabled = true
trim_m = 300
privacy_radius_m = 500
```

Or pass `--no-privacy` to `aura universe`.

## Statistical honesty

Aura avoids turning random noise into advice:
- Outcomes are measured against your own **centered 5-week baseline** (excluding surrounding days) so slow seasonal trends do not masquerade as next-night effects.
- Comparisons use **circular-block bootstrap** confidence intervals (preserving multi-day autocorrelation) and **Benjamini-Hochberg FDR** correction.
- Thresholds (such as a bedtime cliff) are only claimed when a piecewise-linear hinge fit beats a straight line by BIC.
- If your data source lacks sleep or HRV metrics, those modules skip themselves with a clear note rather than guessing.

## Privacy & medical disclaimer

- **Everything runs locally.** Raw payloads, normalized tables, and HTML reports live on your machine under `~/.aura/` (mode `0600`).
- **Credentials stay private.** API keys and tokens are stored in your OS keychain via `keyring` when available, or in `~/.config/aura/credentials.json` with `0600` permissions.
- **No silent uploads.** Nothing leaves your device unless you run `aura ask` or use the Ask box in `aura serve`, which sends a compact, anonymized statistical summary (never raw files or credentials) to the LLM provider you configured (Anthropic, Google Gemini, or OpenAI-compatible including local Ollama/LM Studio). Set LLM to `none` for 100% offline reports.
- **Not a medical device.** Aura is an informational personal analytics tool and does not diagnose, treat, or prevent any medical condition.

## License & credits

MIT License — originally created by **Gersh Labs**. See [LICENSE](LICENSE).
Bundled simplified world coastline and country boundary TopoJSON files come from [Natural Earth](https://www.naturalearthdata.com/) (Public Domain) via [world-atlas](https://github.com/topojson/world-atlas) (ISC License). See [NOTICE](NOTICE).

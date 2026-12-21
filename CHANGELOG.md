# Changelog

All notable changes to Aura (`aura-health`) are documented here.

## [Unreleased]

### Added
- **Local Aura Hub & Crunch panel (`aura serve`)**: Replaced the bare inline Ask box with a self-contained dark-mode hub at `/` featuring a today recovery verdict hero (sleep debt pill, explainer tooltip, 7-day trend, last-night vitals), a 4-tile Explore grid with inline SVG previews, suggestion chips, a Crunch panel (Last 24 h / 7 days / 30 days / Custom window + 6 data-type toggles), expandable recent-questions history, a Data & refresh row, dedicated `/report` and `/universe` routes, `/api/refresh` and `/api/ask/history` endpoints, and a `--llm` override with a clean offline setup notice for `--llm none`.
- **Cinematic year-by-year globe intro & dot-rail (`aura_health/universe_ui.py`)**: Upgraded the Universe cold open with a smooth chronological camera flight path across years and cities, exact limb-clipped filled continents, disc-clipped travel arcs and pulsing leading beacon, live crossfading activity captions fading into the title reveal, a dual-mode `Skip ↓` / `Explore ↓` button, top scroll progress bar, desktop right-hand section dot-rail, and explicit `prefers-reduced-motion: reduce` support while keeping GPS privacy zones ON by default.
- **Interactive hero globe**: drag to rotate (latitude-clamped, with inertia), pinch / wheel / ctrl-wheel zoom from 1x to 4x, double-tap or double-click to reset, the auto camera pauses on interaction and eases back after 4 s idle, a hint chip fades after first use, a circular hit target with `touch-action` lets swipes outside the globe keep scrolling the page, and desktop drags no longer select text. `window.__globeCtrl.getState()` exposes camera state for UI checks.

### Changed
- **Screenshots & README**: Regenerated all demo screenshots including `hub-desktop.png` and `ask-crunch.png` (replacing `ask-aura.png`), and rewrote `README.md` for runners and quantified-self readers with methodology moved into a collapsed section.

## [2.0.0] — Multi-Source Engine, Universe Visuals, Deep Insights & Ask Aura

> **Preserving v1:** The original single-source Garmin engine from prior releases is preserved at git tag `v1` (`v1 = Garmin-only engine, see tag v1`).

### Added
- **Multi-source adapters (`aura_health/sources/`)**: Garmin Connect, Apple Health (`export.zip`/`export.xml` + GPX routes), Android Health Connect / Google Fit (CSV + Takeout ZIP), Strava API (OAuth + activity/HR streams), and unified 1,120-day deterministic `demo` generator.
- **Aura Universe (`aura_health/universe*.py`)**: Offline-bundled 3D landmass globe, zoomable/pannable every-mile city route maps, training eras, weekly heatmap calendar, hall of fame, second-by-second marathon HR replay, body tie-in, and automatic GPS privacy zones (`trim_m = 300`, `privacy_radius_m = 500`).
- **Gated Deep Insights Engine (`aura_health/insights/`)**: Ported v1's dark-mode statistical deep-insight cards into the unified HTML report with strict per-card source and sample-size gating (cards cleanly hide themselves for activities-only or short-history datasets):
  - 8 core cards: Weekend bedtime cliff, Stressor budget, Pre-bed HRV forecaster, Multi-day run/couch wave, Multi-year baseline decomposition, Calendar schedule & recovery, Run economy in heat, Evening illness early warning.
  - 5 new long-history cards (`>= 1 year` + source gating): Weekend sleep shift by year, Run frequency vs aerobic pace, Seasonal daylight swing, Cycling cross-training recovery, and Yoga & mobility recovery (`badge="lead"`).
- **Ported Multi-Source Insight Modules (`aura_health/modules/`)**: `runfit` (HR reliability screening, EF, pace@150, decoupling), `fitness`, `training`, `travel`, `weather` (offline-safe Open-Meteo cache + astronomical daylight), `calendar_load` (stdlib `.ics` parser), plus plain-English `ledes.py`.
- **Unified Today Hero & Sparkline Baselines**: `Today` hero usual-range bars and 30-day sparkline bands share the single `vital_usual_ranges` helper (`median`, `p10`, `p90`), eliminating baseline drift and removing raw code tokens from visible UI text.
- **Local Web UI & Ask Aura (`aura serve`, `aura ask`)**: Grounded fact-pack builder supporting Anthropic, Google Gemini, OpenAI-compatible cloud/local endpoints, or 100% offline `none`.
- **Interactive Setup & Docs**: Rewritten `install.sh`, `aura setup` wizard, updated `HOW-IT-WORKS.md`, `DATA-SOURCES.md`, `AGENT-INSTALL.md`, and `scripts/verify_ux.py`.

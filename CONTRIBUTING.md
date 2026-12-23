# Contributing to Aura

Thank you for helping improve Aura!

## Development setup

```sh
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
pytest -v
```

You can also run tests with `python3 -B -m unittest discover -s tests`.
To skip slow end-to-end tests (> ~5 s) during local iteration, set `AURA_FAST_TESTS=1` (e.g. `AURA_FAST_TESTS=1 python3 -B -m unittest discover -s tests`). Default runs and CI execute the full suite.

## Project layout

- `aura_health/config.py` — XDG/home paths and TOML config persistence
- `aura_health/credentials.py` — OS `keyring` + mode-600 JSON fallback
- `aura_health/schema.py` — canonical daily table columns & human-readable labels
- `aura_health/sources/` — source adapters (`garmin`, `strava`, `apple_health`, `health_connect`, `synthetic`)
- `aura_health/normalize.py` — multi-source merging, deduplication, dynamic timezone inference, baseline deviations
- `aura_health/stats.py` — circular-block bootstrap, BH-FDR, hinge fits, binary-segmentation changepoints
- `aura_health/modules/` — self-contained insight modules
- `aura_health/report.py` — phone-first self-contained HTML report + Markdown findings
- `aura_health/llm.py`, `factpack.py`, `ask.py`, `server.py` — minimal stdlib LLM client, fact pack, and localhost server

## Guidelines

1. **Keep dependencies small.** Core runtime depends only on `pandas`, `numpy`, and `scipy`. Network calls use stdlib `urllib.request`.
2. **Graceful missing metrics.** Insight modules must check required columns first and return a `SkippedModule` note if data is absent.
3. **Never commit personal data or secrets.** Run `pytest tests/test_privacy.py` before opening a PR.
4. **Stay localhost-only.** `aura serve` and OAuth callbacks must bind strictly to `127.0.0.1`.

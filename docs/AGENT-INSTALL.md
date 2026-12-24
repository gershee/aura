# Installing & Operating Aura (`aura_health` v2) for Agents

Non-interactive installation and CLI reference for automation, CI, and coding agents setting up Aura v2 (`aura_health`).

> **Note:** Legacy v1 (`aura` Garmin-only scripts) is preserved read-only at git tag `v1`. Do not invoke old v1 entrypoints on `main`.

---

## 1. Install

Always isolate the Python environment (`env -u PYTHONPATH -u PYTHONHOME`) so host environment paths never shadow packages:

```sh
# Option A: One-line installer (installs into ~/.aura/venv)
curl -fsSL https://raw.githubusercontent.com/gershee/aura/main/install.sh | sh

# Option B: Editable developer install inside a fresh Python 3.11+ venv
python3.11 -m venv .venv
env -u PYTHONPATH -u PYTHONHOME .venv/bin/pip install -e ".[dev]"
```

Optional extras:
- Garmin Connect support: `garmin`
- Keyring integration: `keyring`

```sh
# After Option A (without uv, use ~/.aura/venv/bin/pip install instead)
uv pip install --python ~/.aura/venv/bin/python "aura-health[garmin,keyring] @ git+https://github.com/gershee/aura"

# After Option B
env -u PYTHONPATH -u PYTHONHOME .venv/bin/pip install -e ".[garmin,keyring]"
```

---

## 2. Verification & Demo Smoke Test (Offline, Zero Keys)

```sh
# Generate the deterministic 1,120-day demo dataset + self-contained HTML report
env -u PYTHONPATH -u PYTHONHOME aura demo --no-open --out ./demo-report.html

# Inspect report invariants (zero external URLs, zero raw code tokens, Today + Insights)
env -u PYTHONPATH -u PYTHONHOME python scripts/verify_ux.py ./demo-report.html

# Build standalone Universe page from the same demo dataset
env -u PYTHONPATH -u PYTHONHOME aura universe --demo --no-open --out ./universe.html

# Inspect the Ask Aura fact pack without making any LLM API call
env -u PYTHONPATH -u PYTHONHOME aura ask --demo --show-pack

# Check installed config, sources, and normalized data counts
env -u PYTHONPATH -u PYTHONHOME aura status
```

---

## 3. Non-Interactive Production Setup

Configure sources and optional LLM provider without prompts:

```sh
# Garmin + Apple Health export, zero LLM (100% offline reports)
aura setup --non-interactive --llm none --source garmin,apple_health \
  --garmin-email you@example.com --import-path ~/Downloads/export.zip --no-verify

# Strava + OpenAI-compatible local server (e.g. Ollama)
aura setup --non-interactive --llm openai --llm-model llama3.1 \
  --llm-base-url http://127.0.0.1:11434/v1 --source strava --strava-client-id 12345 --no-verify
```

Then run daily updates:

```sh
aura pull                  # Pull & merge configured sources into ~/.aura/data/
aura report --no-open      # Render ~/.aura/out/report.html & FINDINGS.md
aura universe --no-open    # Render ~/.aura/out/universe.html
aura serve --port 8765     # Serve local UI on 127.0.0.1:8765
```

---

## 4. Machine Paths & Permissions

- Config: `~/.config/aura/config.toml` (`[llm]`, `[sources]`, `[privacy]`, `[context]`)
- Credentials: OS Keychain via `keyring`, or fallback `~/.config/aura/credentials.json` (`0600`)
- Normalized tables: `~/.aura/data/daily.csv`, `activities.json`, `nights_detail.json` (`0600`)
- Reports: `~/.aura/out/`
- Offline mode override: set `AURA_OFFLINE=1` to guarantee zero network weather/API fetches in automated pipelines.

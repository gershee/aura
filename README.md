# Aura

**Your watch collects the data. Aura tells you what it means.**

Aura is a personal health-intelligence engine for Garmin data that runs on your own computer. It reads your history (sleep, overnight HRV, resting heart rate, breathing rate, stress, Body Battery, runs) and compares every night with *your own* normal. Then it writes one self-contained, phone-friendly HTML report: what's off today, what actually moves your sleep and recovery, and how to train around it.

**Landing page and live sample report:** https://aura.gershee.com · [demo report](https://aura.gershee.com/demo/) (synthetic data)

<p>
  <img src="docs/media/report-phone.png" alt="Aura mobile report: warm editorial Today hero card with signal status, today's call, and four vital range bars" width="300">
  &nbsp;
  <img src="docs/media/report-desktop.png" alt="Aura desktop report: Today card, 4 vital range bars, 14-day trends, and 12-week sleep rhythm" width="520">
</p>

Try it in about two minutes, with no Garmin account and no network, on a synthetic runner (two years of data, one fake flu, one fake trip to Lisbon):

```bash
git clone https://github.com/gershee/aura.git && cd aura
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
aura run --demo --open
```

> **Not medical advice.** Aura is not a medical device. It describes patterns in consumer wearable data, which is noisy. If you feel unwell, talk to a doctor.
>
> **Unofficial.** Aura is an independent project. It is not affiliated with, endorsed by, or supported by Garmin. See [Garmin data access](#garmin-data-access) below.

## Install it with your AI agent

Paste this into Claude Code, Codex, Hermes Agent or any coding agent that can use your terminal:

> Install and set up Aura for me by following https://github.com/gershee/aura/blob/main/docs/AGENT-INSTALL.md. Keep everything on this machine, show me the demo report first, and ask me before logging in to Garmin or scheduling anything.

The [full prompt](docs/AGENT-INSTALL.md) walks the agent through the demo, your time zone and city, the Garmin login (you type your own password), the first full pull, and an optional daily sick check.

## What it finds

- **Sick check.** Five overnight signals (resting HR, HRV, breathing rate, sleeping HR, sleep stress) against your rolling personal normal. The verdict is `CLEAR`, `WATCH` or `LIKELY FIGHTING SOMETHING`, with the reasons. Late nights, long runs and travel count against a sick call. It confirms the first bad night; it does not predict the future.
- **Recovery debt and a "today" card.** How far last night sits from your normal, how fast you usually clear it, and what to do tonight.
- **What actually costs you sleep.** Late bedtimes, hard and long runs, late calendar evenings and busy days, each tested against the following night (lags 0-3) on clean home nights only.
- **Thresholds.** Piecewise ("hinge") fits find where things bend, for example the bedtime after which your sleep score starts dropping fast.
- **Illness-like windows.** A composite anomaly pass finds runs of nights that look like you were fighting something, even if you never labelled them.
- **Travel.** Trips are detected from your watch's timezone, kept out of your baseline, and summarized with a rebound curve.
- **Running.** Efficiency factor, pace at a fixed heart rate, aerobic decoupling, VO2max trend, and a filter that drops runs with unreliable optical HR.
- **Weather (optional).** Free historical weather for your area (Open-Meteo, no key) shows how heat and dew point change your pace and your nights.
- **Training plan.** Volume, consistency and the long-run day, plus a 12-week game plan grounded in your own numbers that ramps at most ~10% a week, schedules cutbacks and adapts to the sick check. Optional race goal (`--goal "half 1:45 on 2027-04-12"`) and `.ics` export. Coaching, not medical advice.
- **Personal deep insight cards.** A warm, phone-first report (`Today`, `Week`, `Insights`, `Details`) anchored by up to eight statistically gated, chart-backed personal patterns—from stressor stacking and a held-out 9 PM pre-bed forecaster to 48-hour run rebound, seasonal daylight/volume tides, schedule recovery load, heat/rest run economy, and pre-sick stress warnings. Each card computes thresholds from your own distributions and drops cleanly when your history doesn't support it.
- **Honest statistics.** Every claim carries the raw difference, % of baseline, Hedges g, n, a 7-day block-bootstrap 95% CI and a Benjamini-Hochberg q-value. Weak signals are labelled leads, and empty searches are reported as "looked, found nothing".

How the pieces fit: [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md).

## Quick start with your own data

```bash
pip install -e ".[garmin]"     # adds the community garminconnect client
cp .env.example .env           # set AURA_TZ, and AURA_LAT/AURA_LON if you want weather
aura login                     # your Garmin email + password (+ MFA code); only a session token is saved
aura run --open                # first run pulls ~2 years (AURA_ACCOUNT_START), then analyzes
```

The first full pull takes a while (each day is several requests, and long histories take an hour or more); after that `aura run` only refreshes the last few days. Everything lands in `~/.aura/` (override with `AURA_HOME`); reports are in `~/.aura/out/Aura-v3-<date>.html`.

| Command | What it does |
|---|---|
| `aura run [--demo] [--no-pull] [--open]` | Pull (unless `--no-pull`), normalize, analyze, write the HTML report and a FINDINGS markdown file. Also `--goal`, `--plan-weeks`, `--train-lookback`, `--plan-ics`, `--no-calendar`, `--no-training`. |
| `aura sick-check [--date YYYY-MM-DD] [--no-pull] [--demo]` | Morning verdict for last night, or replay any past morning. |
| `aura pull [--since DATE] [--refresh-days N]` | Only refresh the local raw cache. |
| `aura report [--demo] [--open]` | Re-render the last report without re-running the analysis. |
| `aura login` | Interactive Garmin login; saves the session token to `AURA_GARMIN_TOKENS` (default `~/.garminconnect`). |
| `aura demo-data [--end DATE] [--force]` | Just generate the synthetic dataset. |

### Configuration

All settings are environment variables (or a `.env` file in the directory you run `aura` from). See [.env.example](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `AURA_HOME` | `~/.aura` | Raw cache, tables, reports. Created with 0700 permissions. |
| `AURA_TZ` | `UTC` | Your home IANA timezone. Nights recorded in another offset count as travel. **Set this.** |
| `AURA_LAT`, `AURA_LON` | unset | Rough home coordinates for weather. Unset = no weather module. |
| `AURA_EVENTS` | `$AURA_HOME/events.json` | Your own life events (illness, travel, alcohol, races). Schema: [examples/events.example.json](examples/events.example.json). |
| `AURA_CALENDAR_ICS` | unset | One or more `.ics` exports of your calendar for the calendar-load analysis ([example](examples/calendar.example.ics)). |
| `AURA_CALENDAR_RULES` | unset | JSON `{class: regex}` to override how events are classified (social, work, build, travel, exercise). |
| `AURA_SICK_LABELS` | `$AURA_HOME/sick_labels.json` | Dates you were actually sick, to sharpen the sick check. |
| `AURA_ACCOUNT_START` | 2 years ago | How far back the first pull goes. |
| `AURA_GARMIN_TOKENS` | `~/.garminconnect` | Where `aura login` stores the session token. |

**Events make the report smarter.** Tag trips, illnesses and big nights out in `events.json`, keyed by the *wake* date (the morning the night ends). Tagged nights are kept out of your clean baseline, so they don't blur what "normal" means, and the sick check names them as the likely cause instead of crying wolf.

**Calendar.** Export your calendar as `.ics` (Google Calendar: Settings → Import & export → Export; Apple Calendar: File → Export) and point `AURA_CALENDAR_ICS` at it. Only event titles, times and locations are read, locally.

## Privacy

- Aura runs on your machine. There is no server, no account and no telemetry.
- It talks to Garmin only through your own login, from your own computer. Your password is never stored; the session token stays in a local folder (`chmod 700`).
- The only other network call is optional: the Open-Meteo archive, which receives the rough latitude/longitude you configure.
- Raw payloads and tables are written with owner-only permissions. Delete `~/.aura` and the token folder to remove everything.
- The demo dataset is synthetic. No real person's data is in this repository.

## Garmin data access

Live sync uses the community [`garminconnect`](https://github.com/cyberjunky/python-garminconnect) Python library (via `garth`). That is an **unofficial** route: it talks to the same endpoints the Garmin Connect website uses, it can change or break without notice, and using it may not be sanctioned by Garmin's terms. Please read Garmin's terms yourself and decide.

- Use it only with **your own** account and **your own** data, from your own computer.
- Aura is read-only and gentle by design: it caches every day and afterwards re-fetches only recent days.
- Aura is not affiliated with or endorsed by Garmin. Garmin and Garmin Connect are trademarks of Garmin Ltd. or its subsidiaries; no Garmin logos or assets are used.

Garmin now also offers an official **Garmin Connect Personal API** (a personal API key from your Garmin Connect settings) for individuals who want their own data. Supporting it as a first-class data source is the top roadmap item. Importing the **"Export your data"** archive from your Garmin account is on the roadmap too; see [docs/DATA-SOURCES.md](docs/DATA-SOURCES.md).

## Development

```bash
pip install -e ".[dev]"
pytest -q            # ~1 minute; runs the whole pipeline on synthetic data
```

```
aura/
  cli.py              command line (aura run / pull / report / sick-check / login / demo-data)
  config.py           environment + .env configuration
  pull.py             resilient Garmin pull into a gzip cache (raw/<endpoint>/<date>.json.gz)
  normalize.py        raw -> one row per WAKE date + per-night detail
  events.py           your events, timezone travel detection, calendar context
  ics.py              small stdlib .ics reader
  context.py          weather (Open-Meteo archive) and calendar-day features
  stats.py            block bootstrap CIs, BH-FDR, effect sizes, hinge fits, changepoints
  sick.py             rolling personal z-scores and the sick-check rule
  modules/            insight modules (each returns findings with effect, n, CI, q, confidence)
  insights/           generic gated deep-insight engine (dataset, OLS/Ridge/AUC models, SVGs)
  deep_insights.py    public facade to cache, compute, and render deep-insight cards
  ledes.py            plain-English hero & finding summary copy
  report_training.py  HTML rendering helpers for the 12-week training plan
  report_v3.py        self-contained warm editorial HTML + FINDINGS markdown
  demo.py             synthetic two-year dataset generator
scripts/
  verify_ux.py        headless Chrome layout, overflow, font-size & copy-cleanliness verifier
tests/                unit tests + end-to-end pipeline & deep-insight tests on demo data
```

## Roadmap

- Official Garmin Connect Personal API as a data source
- Import from Garmin's "Export your data" archive (no login needed)
- Other wearables (Oura, Apple Health export) through the same normalized table
- A small local web UI for tagging events and sick days

## Credits

Built by [Gersh Labs](https://gershlabs.dev). More projects: [gershee.com/projects](https://gershee.com/projects/).
Uses [pandas](https://pandas.pydata.org), [NumPy](https://numpy.org), [SciPy](https://scipy.org), [python-garminconnect](https://github.com/cyberjunky/python-garminconnect) and [garth](https://github.com/matin/garth), and weather from [Open-Meteo](https://open-meteo.com) (CC BY 4.0).

MIT License. See [LICENSE](LICENSE).

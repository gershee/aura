# Install Aura v1 (legacy) with your AI agent

> **Legacy.** This is the v1 (Garmin-only, `aura` CLI) install prompt, preserved from tag `v1`. For current Aura v2 (`aura_health`) see [AGENT-INSTALL.md](AGENT-INSTALL.md). The prompt below pins the clone to tag `v1` so the steps match the code.

Paste the prompt below into Claude Code, Codex, Hermes Agent, Cursor or any coding agent that can run terminal commands on your computer. The agent installs Aura, shows you the demo report, asks a few questions, then connects your own Garmin data if you want it.

---

```text
Install and set up Aura for me: https://github.com/gershee/aura
Aura is a local, open-source health-intelligence engine for Garmin data (Python CLI; writes a self-contained HTML report). Read README.md in the repo first and follow it; if anything below conflicts with the README, the README wins.

Rules:
- Keep everything on this machine. Do not upload my data anywhere, do not open ports, tunnels or cloud services.
- Never ask me to paste my Garmin password into this chat and never type it for me. `aura login` prompts for it in the terminal; I will type it there myself.
- Do not put any password, token or personal data in the repo folder or in git.
- Ask me before: logging in to Garmin, starting the first full pull (it can take an hour or more), and scheduling anything (cron/launchd/Task Scheduler).
- Show me what you see at each step (command output, or open the report for me), and stop and tell me if a step fails instead of guessing.
- Aura is not medical advice; don't present its output as a diagnosis.

Steps:
1. Check prerequisites: Python 3.11+ and git. Tell me my OS and what's missing.
2. Clone tag v1 into ~/aura (or a folder I pick) with `git clone --branch v1 https://github.com/gershee/aura ~/aura`, then: `python3 -m venv .venv && .venv/bin/pip install -e ".[garmin,dev]"`.
3. Demo first: `.venv/bin/aura run --demo --open` (synthetic data, no network, about a minute). Show me the report and briefly explain the Today card, the health check and the top findings. Ask if I want to continue with my own data.
4. Ask me: my home city (look up its IANA time zone and rough latitude/longitude yourself; tell me weather is optional and only sends those coordinates to Open-Meteo), how far back to pull (default 2 years), and whether I can export my calendar as an .ics file (optional).
5. Write .env from .env.example with my answers (AURA_TZ, optionally AURA_LAT/AURA_LON, AURA_CALENDAR_ICS). Keep .env out of git (it is already in .gitignore).
6. Garmin: explain in one sentence that live sync uses the unofficial community garminconnect library with my own account, then run `.venv/bin/aura login` in a terminal where I can type my email, password and MFA code myself. Confirm it prints AUTH_OK.
7. First run: `.venv/bin/aura run --open` (ask first; run it in the background and report progress). Show me the report.
8. Offer to help me write ~/.aura/events.json (trips, illnesses, races, big nights out; schema in examples/events.example.json; dates are WAKE dates) and re-run with `.venv/bin/aura run --no-pull`.
9. Optional, only if I say yes: a daily morning sick check (`.venv/bin/aura sick-check`) scheduled with my OS's scheduler. Show me the exact entry before adding it.
10. Finish with a short summary: where my data and reports live (~/.aura), the commands I'll use (`aura run`, `aura sick-check`, `aura report --open`), how to update (`git pull && .venv/bin/pip install -e ".[garmin]"`), and how to uninstall.
```

---

**Uninstall:** remove any scheduled sick check you added, then delete the Aura folder, `~/.aura` (your data and reports) and `~/.garminconnect` (your Garmin session token).

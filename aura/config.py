"""Aura — shared configuration loaded from environment variables and optional .env file.

No directories are created at import time; call ``ensure_dirs()`` before writing files.
All path and runtime settings can be refreshed via ``reload()`` after changing ``os.environ``.
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from zoneinfo import ZoneInfo

# Static defaults and statistical constants
DAILY_ENDPOINTS = ("sleep", "stats", "hrv", "readiness")

TRAIN_LOOKBACK_WEEKS = 26     # --train-lookback default
PLAN_WEEKS = 12               # --plan-weeks default
DEFAULT_GOAL_LABEL = "build durable aerobic base and stay healthy"

BLOCK_LEN = 7
FDR_Q = 0.10
MIN_N_LEAD = 5          # below this: not reported
MIN_N_FINDING = 10      # at/above this + CI excludes 0 -> finding

# Dynamic settings populated by reload()
HOME: Path = Path.home() / ".aura"
RAW: Path = HOME / "raw"
DATA: Path = HOME / "data"
OUT: Path = HOME / "out"
LOGS: Path = HOME / "logs"
WORK: Path = HOME / "work"
TOKENS: Path = Path.home() / ".garminconnect"

TZ_NAME: str = "UTC"
TZ_UNSET: bool = True
LOCAL_TZ: ZoneInfo = ZoneInfo("UTC")
HOME_OFFSET_HOURS: set[float] = {0.0}

LAT: float | None = None
LON: float | None = None

EVENTS_PATH: Path = HOME / "events.json"
CALENDAR_ICS: list[Path] = []
CALENDAR_RULES: Path | None = None
SICK_LABELS_PATH: Path = HOME / "sick_labels.json"

ACCOUNT_START: dt.date = dt.date.today() - dt.timedelta(days=730)
BLOCK_START: dt.date | None = None
BOOT_N: int = 2000


def parse_dotenv(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file using only the standard library."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return values
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()
        values[key] = val
    return values


def _derive_home_offsets(tz: ZoneInfo) -> set[float]:
    """Return the set of standard/DST UTC offsets (in hours) observed by ``tz``."""
    year = dt.date.today().year
    offsets: set[float] = set()
    for month in range(1, 13):
        sample = dt.datetime(year, month, 1, 12, 0, tzinfo=tz)
        off = sample.utcoffset()
        if off is not None:
            offsets.add(round(off.total_seconds() / 3600.0, 2))
    return offsets or {0.0}


def _parse_float(val: str | None) -> float | None:
    if not val:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _parse_date(val: str | None) -> dt.date | None:
    if not val:
        return None
    try:
        return dt.date.fromisoformat(val.strip())
    except ValueError:
        return None


def _parse_ics_paths(val: str | None) -> list[Path]:
    if not val or not val.strip():
        return []
    parts: list[str] = []
    for chunk in val.split(","):
        if os.pathsep == ":" and len(chunk) >= 2 and chunk[1] == ":" and os.name == "nt":
            parts.append(chunk)
        else:
            parts.extend(chunk.split(os.pathsep))
    return [Path(p.strip()).expanduser() for p in parts if p.strip()]


def reload(dotenv_path: Path | None = None) -> None:
    """Resolve all configuration values from ``os.environ`` (with optional ``.env`` fallback).

    Real environment variables always take precedence over ``.env`` entries.
    """
    global HOME, RAW, DATA, OUT, LOGS, WORK, TOKENS
    global TZ_NAME, TZ_UNSET, LOCAL_TZ, HOME_OFFSET_HOURS
    global LAT, LON
    global EVENTS_PATH, CALENDAR_ICS, CALENDAR_RULES, SICK_LABELS_PATH
    global ACCOUNT_START, BLOCK_START, BOOT_N

    env_file = dotenv_path if dotenv_path is not None else (Path.cwd() / ".env")
    dotenv_vals = parse_dotenv(env_file)

    def _get(key: str, default: str | None = None) -> str | None:
        if key in os.environ and os.environ[key] != "":
            return os.environ[key]
        if key in dotenv_vals and dotenv_vals[key] != "":
            return dotenv_vals[key]
        return default

    home_raw = _get("AURA_HOME", "~/.aura") or "~/.aura"
    HOME = Path(home_raw).expanduser()
    RAW = HOME / "raw"
    DATA = HOME / "data"
    OUT = HOME / "out"
    LOGS = HOME / "logs"
    WORK = HOME / "work"

    tok_raw = _get("AURA_GARMIN_TOKENS", "~/.garminconnect") or "~/.garminconnect"
    TOKENS = Path(tok_raw).expanduser()

    tz_raw = _get("AURA_TZ")
    TZ_UNSET = tz_raw is None
    TZ_NAME = tz_raw or "UTC"
    try:
        LOCAL_TZ = ZoneInfo(TZ_NAME)
    except Exception:  # noqa: BLE001
        TZ_NAME = "UTC"
        LOCAL_TZ = ZoneInfo("UTC")
    HOME_OFFSET_HOURS = _derive_home_offsets(LOCAL_TZ)

    LAT = _parse_float(_get("AURA_LAT"))
    LON = _parse_float(_get("AURA_LON"))

    ev_raw = _get("AURA_EVENTS")
    EVENTS_PATH = Path(ev_raw).expanduser() if ev_raw else (HOME / "events.json")

    CALENDAR_ICS = _parse_ics_paths(_get("AURA_CALENDAR_ICS"))

    rules_raw = _get("AURA_CALENDAR_RULES")
    CALENDAR_RULES = Path(rules_raw).expanduser() if rules_raw else None

    sick_raw = _get("AURA_SICK_LABELS")
    SICK_LABELS_PATH = Path(sick_raw).expanduser() if sick_raw else (HOME / "sick_labels.json")

    acct = _parse_date(_get("AURA_ACCOUNT_START"))
    ACCOUNT_START = acct if acct is not None else (dt.date.today() - dt.timedelta(days=730))

    BLOCK_START = _parse_date(_get("AURA_BLOCK_START"))

    boot_raw = _get("AURA_BOOT_N")
    if boot_raw:
        try:
            BOOT_N = max(20, int(boot_raw))
        except ValueError:
            BOOT_N = 2000
    else:
        BOOT_N = 2000


def ensure_dirs() -> None:
    """Lazily create Aura data subdirectories with 0700 permissions."""
    for p in (HOME, RAW, DATA, OUT, LOGS, WORK):
        p.mkdir(mode=0o700, parents=True, exist_ok=True)


def is_offline() -> bool:
    """Return True when network access is disabled via AURA_OFFLINE."""
    val = os.environ.get("AURA_OFFLINE", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def demo_home() -> Path:
    """Return the directory used by ``aura run --demo``."""
    raw = os.environ.get("AURA_DEMO_HOME")
    if raw:
        return Path(raw).expanduser()
    return Path("~/.aura/demo").expanduser()


reload()

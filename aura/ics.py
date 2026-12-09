"""Pure-stdlib iCalendar (.ics) VEVENT parser for Aura.

Parses VEVENT components (UID, SUMMARY, DTSTART, DTEND, LOCATION, STATUS) with RFC 5545
line unfolding, DATE vs DATE-TIME handling, TZID parameter resolution, and trailing 'Z'
UTC-to-home-timezone conversion.

Note: RRULE recurrence rules are intentionally ignored (only explicit VEVENT instances
in the exported .ics file are parsed).
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from . import config

_DUR_RE = re.compile(
    r"^(?P<sign>[+-])?P(?:(?P<weeks>\d+)W|(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$"
)


def _unfold_lines(text: str) -> list[str]:
    """Unfold RFC 5545 folded lines (CRLF/LF followed by a single space or tab)."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    for line in normalized.split("\n"):
        if line.startswith((" ", "\t")) and out:
            out[-1] += line[1:]
        else:
            out.append(line)
    return out


def _unescape_text(val: str) -> str:
    return (
        val.replace("\\n", "\n")
        .replace("\\N", "\n")
        .replace("\\,", ",")
        .replace("\\;", ";")
        .replace("\\\\", "\\")
        .strip()
    )


def _parse_params(prop_head: str) -> tuple[str, dict[str, str]]:
    """Split 'DTSTART;TZID=America/Chicago' into ('DTSTART', {'TZID': 'America/Chicago'})."""
    parts = prop_head.split(";")
    name = parts[0].strip().upper()
    params: dict[str, str] = {}
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            params[k.strip().upper()] = v.strip().strip('"')
    return name, params


def _parse_duration(raw: str) -> dt.timedelta | None:
    m = _DUR_RE.match(raw.strip())
    if not m:
        return None
    sign = -1 if m.group("sign") == "-" else 1
    td = dt.timedelta(
        weeks=int(m.group("weeks") or 0),
        days=int(m.group("days") or 0),
        hours=int(m.group("hours") or 0),
        minutes=int(m.group("minutes") or 0),
        seconds=int(m.group("seconds") or 0),
    )
    return sign * td


def _parse_dt(val: str, params: dict[str, str], home_tz: ZoneInfo) -> tuple[str | None, bool, dt.datetime | dt.date | None]:
    """Parse an ICS DATE or DATE-TIME value into (iso_str, is_allday, parsed_obj)."""
    s = val.strip()
    if not s:
        return None, False, None

    is_date = params.get("VALUE", "").upper() == "DATE" or (len(s) == 8 and s.isdigit())
    if is_date:
        digits = re.sub(r"[^0-9]", "", s)[:8]
        if len(digits) != 8:
            return None, True, None
        try:
            d = dt.date(int(digits[0:4]), int(digits[4:6]), int(digits[6:8]))
            return d.isoformat(), True, d
        except ValueError:
            return None, True, None

    # DATE-TIME: YYYYMMDDTHHMMSS[Z]
    utc_flag = s.endswith("Z")
    core = s[:-1] if utc_flag else s
    m = re.match(r"^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})?$", core)
    if not m:
        return None, False, None
    try:
        naive = dt.datetime(
            int(m.group(1)),
            int(m.group(2)),
            int(m.group(3)),
            int(m.group(4)),
            int(m.group(5)),
            int(m.group(6) or 0),
        )
    except ValueError:
        return None, False, None

    if utc_flag:
        aware = naive.replace(tzinfo=dt.timezone.utc).astimezone(home_tz)
    elif "TZID" in params:
        tzid = params["TZID"]
        try:
            src_tz = ZoneInfo(tzid)
            aware = naive.replace(tzinfo=src_tz).astimezone(home_tz)
        except Exception:  # noqa: BLE001
            aware = naive.replace(tzinfo=home_tz)
    else:
        # Floating local time: interpret in home_tz
        aware = naive.replace(tzinfo=home_tz)
    return aware.isoformat(timespec="seconds"), False, aware


def parse_ics_text(text: str, home_tz: ZoneInfo | None = None, source: str = "ics") -> list[dict[str, Any]]:
    """Parse ICS text into a list of normalized event dicts (skipping cancelled events)."""
    tz = home_tz or config.LOCAL_TZ
    events: list[dict[str, Any]] = []
    in_vevent = False
    nested_depth = 0
    cur: dict[str, Any] = {}

    for line in _unfold_lines(text):
        upper = line.strip().upper()
        if upper == "BEGIN:VEVENT":
            in_vevent = True
            nested_depth = 0
            cur = {}
            continue
        if upper == "END:VEVENT":
            if in_vevent:
                ev = _finalize_event(cur, tz, source)
                if ev is not None:
                    events.append(ev)
            in_vevent = False
            nested_depth = 0
            cur = {}
            continue
        if not in_vevent:
            continue
        if upper.startswith("BEGIN:"):
            nested_depth += 1
            continue
        if upper.startswith("END:"):
            nested_depth = max(0, nested_depth - 1)
            continue
        if nested_depth > 0:
            # Ignore nested components such as VALARM
            continue
        if ":" not in line:
            continue
        head, val = line.split(":", 1)
        name, params = _parse_params(head)
        if name in ("UID", "SUMMARY", "LOCATION", "STATUS", "DURATION"):
            cur[name] = val
        elif name in ("DTSTART", "DTEND"):
            cur[name] = (val, params)
        # RRULE is intentionally ignored; only explicit VEVENT instances are expanded.

    return events


def _finalize_event(cur: dict[str, Any], home_tz: ZoneInfo, source: str) -> dict[str, Any] | None:
    status = _unescape_text(cur.get("STATUS", "")).lower()
    if status == "cancelled":
        return None
    if "DTSTART" not in cur:
        return None
    start_raw, start_params = cur["DTSTART"]
    start_iso, is_allday, start_obj = _parse_dt(start_raw, start_params, home_tz)
    if not start_iso or start_obj is None:
        return None

    end_iso = ""
    if "DTEND" in cur:
        end_raw, end_params = cur["DTEND"]
        e_iso, _, _ = _parse_dt(end_raw, end_params, home_tz)
        end_iso = e_iso or ""
    elif "DURATION" in cur:
        td = _parse_duration(cur["DURATION"])
        if td is not None:
            if is_allday and isinstance(start_obj, dt.date):
                end_iso = (start_obj + td).isoformat()
            elif isinstance(start_obj, dt.datetime):
                end_iso = (start_obj + td).isoformat(timespec="seconds")

    summary = _unescape_text(cur.get("SUMMARY", ""))
    location = _unescape_text(cur.get("LOCATION", ""))
    uid = _unescape_text(cur.get("UID", "")) or f"{summary.lower()}|{start_iso}"
    return {
        "id": uid,
        "summary": summary,
        "start": start_iso,
        "end": end_iso,
        "location": location,
        "status": status or "confirmed",
        "_source": source,
    }


def parse_ics_file(path: Path, home_tz: ZoneInfo | None = None) -> list[dict[str, Any]]:
    """Parse a single .ics file. Returns [] if unreadable or missing."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return parse_ics_text(text, home_tz=home_tz, source=Path(path).name)


def load_ics_events(
    paths: list[Path] | None = None,
    home_tz: ZoneInfo | None = None,
    start: dt.date | None = None,
    end: dt.date | None = None,
) -> list[dict[str, Any]]:
    """Load, deduplicate, and optionally date-filter VEVENTs from configured .ics files."""
    ics_paths = list(paths) if paths is not None else list(config.CALENDAR_ICS)
    if not ics_paths:
        return []
    tz = home_tz or config.LOCAL_TZ
    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for p in ics_paths:
        for ev in parse_ics_file(p, home_tz=tz):
            ev_start = ev.get("start") or ""
            if len(ev_start) < 10:
                continue
            try:
                d0 = dt.date.fromisoformat(ev_start[:10])
            except ValueError:
                continue
            ev_end = ev.get("end") or ""
            d1 = d0
            if len(ev_end) >= 10:
                try:
                    d1 = dt.date.fromisoformat(ev_end[:10])
                    if len(ev_start) == 10 and d1 > d0:
                        d1 = d1 - dt.timedelta(days=1)
                except ValueError:
                    d1 = d0
            if start is not None and d1 < start:
                continue
            if end is not None and d0 > end:
                continue
            key = ((ev.get("summary") or "").lower().strip(), ev_start)
            if key not in dedup:
                dedup[key] = ev
    return list(dedup.values())

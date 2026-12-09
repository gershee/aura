"""Aura — event windows and clean-home tagging.

Three sources, kept separate from the daily facts:
1. User events JSON (configured via AURA_EVENTS, default $AURA_HOME/events.json): hand-confirmed
   windows (illness, travel, festival, alcohol, substance, aftermath, reference, unexplained,
   social_night) keyed by WAKE date. KNOWN_EVENTS in code is empty by default.
2. Device timezone: the sleep DTO carries GMT and Local timestamps, so every night tells us the
   device's UTC offset. Offsets outside the configured home timezone's standard/DST offsets mark
   `away`, plus one edge day on each side (`travel_edge`: the flight day itself is disrupted even
   when the clock has not moved).
3. Local .ics calendars (configured via AURA_CALENDAR_ICS, read-only): travel-ish and
   late-evening events, used as CONTEXT (explaining outliers, a `late_social` exposure), never as a
   hard exclusion on its own.

`clean_home` = not away, not travel edge, no excluding tag. All lagged/threshold comparisons run
on clean_home rows only; the illness-like windows found by the anomaly module are added as a
fourth source in a second pass (see run_all).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, ics

# kind -> excluded from clean baseline?
EXCLUDE_KINDS = {
    "illness",
    "travel",
    "festival",
    "alcohol",
    "substance",
    "aftermath",
    "social_night",
    "illness_like",
}

KNOWN_EVENTS: list[dict] = []

TRAVEL_RE = re.compile(
    r"\b(flight|fly|flying|airport|trip|hotel|airbnb|vrbo|road ?trip|vacation|"
    r"camping|cabin|beach house|festival|wedding|retreat|"
    r"boarding|depart|arrive|check[- ]?in|check[- ]?out|amtrak|train to|drive to|visit)\b",
    re.I,
)
SOCIAL_RE = re.compile(
    r"\b(party|concert|show|gig|rave|night out|wedding|bar|club|dj|birthday|dinner|date|"
    r"celebration|opening|premiere|game night|poker|karaoke|nye|new year)\b",
    re.I,
)
NOISE_RE = re.compile(r"'s birthday$|rent -|garbage|recycling|trash|bill due|payment", re.I)


def load_events(path: Path | None = None) -> list[dict]:
    """Load user event windows from JSON (missing file = empty list)."""
    p = Path(path) if path is not None else config.EVENTS_PATH
    loaded: list[dict] = []
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict) and item.get("start") and item.get("end") and item.get("kind"):
                        loaded.append(item)
        except Exception:  # noqa: BLE001
            loaded = []
    return list(KNOWN_EVENTS) + loaded


# ------------------------------------------------------------------ calendar (read-only .ics)
def fetch_calendar(start: dt.date, end: dt.date, refresh_recent_days: int = 45) -> list[dict]:
    """Load calendar events over [start, end] from configured .ics files (offline)."""
    _ = refresh_recent_days
    if not config.CALENDAR_ICS:
        return []
    return ics.load_ics_events(start=start, end=end)


def classify_calendar(events: list[dict]) -> pd.DataFrame:
    """Per calendar day: travel-ish mention, late-evening social event (start >= 20:00 local)."""
    rows = []
    for e in events:
        s = e.get("summary") or ""
        if NOISE_RE.search(s):
            continue
        start, end = e.get("start") or "", e.get("end") or ""
        if not start:
            continue
        all_day = len(start) == 10
        d0 = dt.date.fromisoformat(start[:10])
        if all_day:
            d1 = dt.date.fromisoformat(end[:10]) - dt.timedelta(days=1) if end else d0
            d1 = max(d0, d1)
            if (d1 - d0).days > 21:          # multi-week all-day blobs are not trips
                continue
            start_h = None
        else:
            d1 = d0
            start_h = int(start[11:13]) + int(start[14:16]) / 60
        travel = bool(TRAVEL_RE.search(s) or TRAVEL_RE.search(e.get("location") or ""))
        # any timed event that starts at/after 20:00 counts as a late evening out (keyword or not)
        social = bool(start_h is not None and start_h >= 20.0)
        day = d0
        while day <= d1:
            rows.append({
                "date": day.isoformat(),
                "cal_travel": int(travel),
                "cal_late_social": int(social and day == d0),
                "cal_text": s[:60],
            })
            day += dt.timedelta(days=1)
    if not rows:
        return pd.DataFrame(columns=["date", "cal_travel", "cal_late_social", "cal_text"])
    df = pd.DataFrame(rows)
    g = df.groupby("date")
    return pd.DataFrame({
        "cal_travel": g["cal_travel"].max(),
        "cal_late_social": g["cal_late_social"].max(),
        "cal_text": g["cal_text"].apply(lambda s: " | ".join(dict.fromkeys(s))[:160]),
    }).reset_index()


# ------------------------------------------------------------------ tagging
def tag(
    df: pd.DataFrame,
    extra_windows: list[dict] | None = None,
    calendar: pd.DataFrame | None = None,
    events_path: Path | None = None,
) -> pd.DataFrame:
    df = df.copy()
    ds = df["date"].dt.strftime("%Y-%m-%d")
    tags = [[] for _ in range(len(df))]
    windows = load_events(events_path) + (extra_windows or [])
    for w in windows:
        m = (ds >= w["start"]) & (ds <= w["end"])
        for i in np.where(m.values)[0]:
            tags[i].append(w["kind"])
    df["ev_tags"] = [";".join(sorted(set(t))) for t in tags]
    df["ev_exclude"] = [any(k in EXCLUDE_KINDS for k in t) for t in tags]
    # device-timezone travel: away nights + one edge day each side (the travel day itself)
    away = df["away"].fillna(0).astype(bool) if "away" in df else pd.Series(False, index=df.index)
    edge = away.shift(1, fill_value=False) | away.shift(-1, fill_value=False)
    df["travel_edge"] = (edge & ~away).astype(int)
    # calendar context
    if calendar is not None and len(calendar):
        cal = calendar.copy()
        cal["date"] = pd.to_datetime(cal["date"])
        df = df.drop(columns=[c for c in ("cal_travel", "cal_late_social", "cal_text") if c in df.columns])  # tag() runs twice
        df = df.merge(cal, on="date", how="left")
        for c in ("cal_travel", "cal_late_social"):
            df[c] = df[c].fillna(0).astype(int)
    else:
        df["cal_travel"] = 0
        df["cal_late_social"] = 0
        df["cal_text"] = ""
    # a late-social calendar evening on day D affects the night ending D+1 -> exposure column aligned to day D
    df["clean_home"] = (~away) & (df["travel_edge"] == 0) & (~df["ev_exclude"])
    # also drop nights the device did not actually record (nap-only / watch off)
    if "sleep_present" in df:
        df.loc[df["sleep_present"].isna(), "clean_home"] = False
    return df


def windows_table(df: pd.DataFrame) -> list[dict]:
    """Collapse away/edge/tag runs into windows for the report."""
    out = []
    cur = None
    for _, r in df.iterrows():
        kinds = set(r["ev_tags"].split(";")) - {""} if r["ev_tags"] else set()
        if r.get("away") == 1:
            kinds.add(f"away (UTC{r['tz_offset_h']:+.0f})")
        key = ";".join(sorted(kinds))
        d = r["date"].date().isoformat()
        if key:
            if cur and cur["kinds"] == key and (dt.date.fromisoformat(d) - dt.date.fromisoformat(cur["end"])).days <= 1:
                cur["end"] = d
                cur["n"] += 1
            else:
                cur = {"start": d, "end": d, "kinds": key, "n": 1}
                out.append(cur)
        else:
            cur = None
    return out


def save_events(df: pd.DataFrame) -> None:
    config.ensure_dirs()
    payload = {"known": load_events(), "windows": windows_table(df)}
    p = config.DATA / "events.json"
    p.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    os.chmod(p, 0o600)

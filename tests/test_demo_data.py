"""Tests for the synthetic demo dataset generator (aura.demo) and offline guards."""
from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from aura import cli, config, context, demo, pull

FIXED_END = dt.date(2026, 6, 30)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def test_demo_deterministic_and_complete(tmp_path: Path):
    home_a = tmp_path / "demo_a"
    home_b = tmp_path / "demo_b"

    demo.prepare(home_a, end=FIXED_END, days=730, seed=42)
    demo.prepare(home_b, end=FIXED_END, days=730, seed=42)

    lm = demo.landmarks(FIXED_END, days=730)

    # Every expected raw endpoint + context file exists
    for ep in ("sleep", "stats", "hrv", "readiness"):
        files = sorted((home_a / "raw" / ep).glob("*.json.gz"))
        assert len(files) == 730, f"expected 730 files for {ep}, got {len(files)}"

    idx = _read_gz(home_a / "raw" / "activities" / "index.json.gz")
    assert idx["ok"] is True
    assert len(idx["data"]) >= 200
    first_aid = idx["data"][0]["activityId"]
    det = _read_gz(home_a / "raw" / "activity_details" / f"{first_aid}.json.gz")
    assert det["ok"] is True
    assert det["details"]["ok"] is True

    wx_files = sorted((home_a / "raw" / "weather").glob("archive-*.json.gz"))
    assert len(wx_files) >= 2
    assert (home_a / "demo-calendar.ics").is_file()
    assert (home_a / "events.json").is_file()
    assert (home_a / "sick_labels.json").is_file()
    assert (home_a / ".demo-stamp").is_file()

    # Sample file hashes are bit-for-bit identical across independent runs with same seed & end
    sample_rel = [
        f"raw/sleep/{FIXED_END.isoformat()}.json.gz",
        f"raw/sleep/{lm['illness1_start'].isoformat()}.json.gz",
        f"raw/sleep/{lm['trip_start'].isoformat()}.json.gz",
        f"raw/stats/{FIXED_END.isoformat()}.json.gz",
        f"raw/hrv/{FIXED_END.isoformat()}.json.gz",
        f"raw/readiness/{FIXED_END.isoformat()}.json.gz",
        "raw/activities/index.json.gz",
        f"raw/activity_details/{first_aid}.json.gz",
        f"raw/weather/archive-{FIXED_END.year}.json.gz",
        "demo-calendar.ics",
        "events.json",
        "sick_labels.json",
    ]
    for rel in sample_rel:
        assert _sha256(home_a / rel) == _sha256(home_b / rel), f"non-deterministic file: {rel}"

    # Idempotency: second call without force leaves files untouched
    marker = home_a / "events.json"
    mtime_before = marker.stat().st_mtime_ns
    demo.prepare(home_a, end=FIXED_END, days=730, seed=42, force=False)
    assert marker.stat().st_mtime_ns == mtime_before


def test_demo_trip_offset_and_illness_rhr(tmp_path: Path):
    home = tmp_path / "demo_checks"
    demo.prepare(home, end=FIXED_END, days=730, seed=42)
    lm = demo.landmarks(FIXED_END, days=730)

    home_offsets = {-6.0, -5.0}

    # Trip nights must have non-home UTC offset (Europe/Lisbon: 0.0 or +1.0)
    cur = lm["trip_start"]
    trip_offsets = []
    while cur <= lm["trip_end"]:
        rec = _read_gz(home / "raw" / "sleep" / f"{cur.isoformat()}.json.gz")
        dto = rec["data"]["dailySleepDTO"]
        off = round((dto["sleepStartTimestampLocal"] - dto["sleepStartTimestampGMT"]) / 3.6e6, 2)
        trip_offsets.append(off)
        assert off not in home_offsets, f"trip night {cur} unexpectedly has home offset {off}"
        cur += dt.timedelta(days=1)
    assert len(trip_offsets) == 9

    # Quiet home night has a home offset
    q_rec = _read_gz(home / "raw" / "sleep" / f"{lm['quiet_date'].isoformat()}.json.gz")
    q_dto = q_rec["data"]["dailySleepDTO"]
    q_off = round((q_dto["sleepStartTimestampLocal"] - q_dto["sleepStartTimestampGMT"]) / 3.6e6, 2)
    assert q_off in home_offsets

    # Illness 1 nights have clearly elevated RHR vs surrounding 21-day baseline
    base_rhrs = []
    for k in range(5, 26):
        d = lm["illness1_start"] - dt.timedelta(days=k)
        rec = _read_gz(home / "raw" / "sleep" / f"{d.isoformat()}.json.gz")
        base_rhrs.append(rec["data"]["restingHeartRate"])
    base_med = sorted(base_rhrs)[len(base_rhrs) // 2]

    ill1_rhrs = []
    cur = lm["illness1_start"]
    while cur <= lm["illness1_end"]:
        rec = _read_gz(home / "raw" / "sleep" / f"{cur.isoformat()}.json.gz")
        ill1_rhrs.append(rec["data"]["restingHeartRate"])
        cur += dt.timedelta(days=1)
    assert min(ill1_rhrs) >= base_med + 4
    assert max(ill1_rhrs) >= base_med + 6

    # Illness 2 is NOT listed in events.json (so anomaly module must discover it)
    events = json.loads((home / "events.json").read_text(encoding="utf-8"))
    for ev in events:
        if ev.get("kind") == "illness":
            assert not (ev["start"] <= lm["illness2_end"].isoformat() and ev["end"] >= lm["illness2_start"].isoformat())


def test_offline_guards_and_cli_demo_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AURA_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="AURA_OFFLINE"):
        pull.call(lambda: None)
    assert pull.main(["--skip-activities"]) == 5
    with pytest.raises(RuntimeError, match="AURA_OFFLINE"):
        context._fetch_weather_json("https://example.invalid", {}, tmp_path / "wx.json.gz")

    out_dir = tmp_path / "cli_demo"
    rc = cli.main(["demo-data", "--home", str(out_dir), "--end", FIXED_END.isoformat(), "--days", "180"])
    assert rc == 0
    assert (out_dir / ".demo-stamp").is_file()
    assert len(list((out_dir / "raw" / "sleep").glob("*.json.gz"))) == 180

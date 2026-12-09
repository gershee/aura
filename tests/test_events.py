"""Tests for aura.events: empty KNOWN_EVENTS, JSON loading, and clean_home tagging."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from aura import config, events

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_known_events_is_empty():
    assert events.KNOWN_EVENTS == []


def test_load_example_events_and_tag(tmp_path, monkeypatch):
    ev_path = EXAMPLES / "events.example.json"
    monkeypatch.setenv("AURA_HOME", str(tmp_path / "aura"))
    monkeypatch.setenv("AURA_TZ", "America/Chicago")
    monkeypatch.setenv("AURA_EVENTS", str(ev_path))
    config.reload(dotenv_path=tmp_path / "missing.env")

    loaded = events.load_events()
    assert len(loaded) >= 5
    kinds = {e["kind"] for e in loaded}
    assert {"illness", "aftermath", "travel", "alcohol", "reference"}.issubset(kinds)

    dates = pd.date_range("2024-02-10", "2024-02-22", freq="D")
    df = pd.DataFrame({
        "date": dates,
        "sleep_present": 1,
        "away": 0.0,
        "tz_offset_h": -6.0,
    })
    tagged = events.tag(df).set_index(df["date"].dt.strftime("%Y-%m-%d"))

    # Inside fake Flu illness window (2024-02-14..2024-02-16) and aftermath (2024-02-17..2024-02-19)
    for d in ("2024-02-14", "2024-02-15", "2024-02-16"):
        assert bool(tagged.loc[d, "clean_home"]) is False
        assert "illness" in tagged.loc[d, "ev_tags"]
    for d in ("2024-02-17", "2024-02-18", "2024-02-19"):
        assert bool(tagged.loc[d, "clean_home"]) is False
        assert "aftermath" in tagged.loc[d, "ev_tags"]

    # Clean nights outside event windows remain clean_home == True
    for d in ("2024-02-11", "2024-02-12", "2024-02-21"):
        assert bool(tagged.loc[d, "clean_home"]) is True
        assert tagged.loc[d, "ev_tags"] == ""


def test_alcohol_excluded_and_reference_kept(tmp_path, monkeypatch):
    ev_path = EXAMPLES / "events.example.json"
    monkeypatch.setenv("AURA_HOME", str(tmp_path / "aura"))
    monkeypatch.setenv("AURA_EVENTS", str(ev_path))
    config.reload(dotenv_path=tmp_path / "missing.env")

    dates = pd.to_datetime(["2024-08-23", "2024-08-24", "2024-10-13"])
    df = pd.DataFrame({"date": dates, "sleep_present": 1, "away": 0.0, "tz_offset_h": -5.0})
    tagged = events.tag(df).set_index(df["date"].dt.strftime("%Y-%m-%d"))

    # Alcohol night is excluded
    assert bool(tagged.loc["2024-08-24", "clean_home"]) is False
    # Reference event is NOT excluded
    assert bool(tagged.loc["2024-10-13", "clean_home"]) is True
    assert "reference" in tagged.loc["2024-10-13", "ev_tags"]

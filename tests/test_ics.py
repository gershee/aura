"""Tests for aura.ics parser and aura.context calendar classification."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from aura import config, context, ics

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_parse_example_ics():
    ics_path = EXAMPLES / "calendar.example.ics"
    tz = ZoneInfo("America/Chicago")
    evs = ics.parse_ics_file(ics_path, home_tz=tz)

    # Cancelled event must be skipped; 6 active events remain
    assert len(evs) == 6
    summaries = {e["summary"] for e in evs}
    assert "Cancelled late event" not in summaries
    assert "Late dinner with friends" in summaries
    # Folded line unfolded cleanly
    assert "Quarterly team offsite and planning workshop" in summaries
    assert "Spring 10k race" in summaries
    assert "Flight to Lisbon" in summaries
    assert "Lisbon trip" in summaries
    assert "Side-project meetup" in summaries

    # UTC 'Z' event converted to America/Chicago (CDT = UTC-5 in May): 18:00Z -> 13:00-05:00
    flight = next(e for e in evs if e["summary"] == "Flight to Lisbon")
    assert flight["start"].startswith("2024-05-10T13:00:00-05:00")

    # All-day DATE event stays YYYY-MM-DD
    trip = next(e for e in evs if e["summary"] == "Lisbon trip")
    assert trip["start"] == "2024-05-11"
    assert trip["end"] == "2024-05-18"


def test_load_calendar_days_and_rules_override(tmp_path, monkeypatch):
    ics_path = EXAMPLES / "calendar.example.ics"
    monkeypatch.setenv("AURA_HOME", str(tmp_path / "aura"))
    monkeypatch.setenv("AURA_TZ", "America/Chicago")
    monkeypatch.setenv("AURA_CALENDAR_ICS", str(ics_path))
    monkeypatch.delenv("AURA_CALENDAR_RULES", raising=False)
    config.reload(dotenv_path=tmp_path / "missing.env")

    df = context.load_calendar_days(dt.date(2024, 4, 10), dt.date(2024, 5, 18))
    by_d = df.set_index(df["date"].dt.strftime("%Y-%m-%d"))

    # Late dinner at 20:30 -> cal_late == 1, cal_social == 1
    assert int(by_d.loc["2024-04-10", "cal_late"]) == 1
    assert int(by_d.loc["2024-04-10", "cal_social"]) == 1

    # Team offsite 09:00-16:00 -> cal_early == 1, cal_work == 1
    assert int(by_d.loc["2024-04-12", "cal_early"]) == 1
    assert int(by_d.loc["2024-04-12", "cal_work"]) == 1

    # Spring 10k race -> cal_exercise == 1
    assert int(by_d.loc["2024-04-14", "cal_exercise"]) == 1

    # Side-project meetup -> cal_build == 1
    assert int(by_d.loc["2024-04-18", "cal_build"]) == 1

    # Flight -> cal_travel == 1; all-day Lisbon trip -> cal_allday_travel == 1
    assert int(by_d.loc["2024-05-10", "cal_travel"]) == 1
    assert int(by_d.loc["2024-05-12", "cal_allday_travel"]) == 1

    # Custom AURA_CALENDAR_RULES override
    rules_file = tmp_path / "rules.json"
    rules_file.write_text(json.dumps({"social": r"lakefront"}), encoding="utf-8")
    monkeypatch.setenv("AURA_CALENDAR_RULES", str(rules_file))
    config.reload(dotenv_path=tmp_path / "missing.env")

    df2 = context.load_calendar_days(dt.date(2024, 4, 10), dt.date(2024, 4, 20))
    by_d2 = df2.set_index(df2["date"].dt.strftime("%Y-%m-%d"))
    assert int(by_d2.loc["2024-04-14", "cal_social"]) == 1
    assert int(by_d2.loc["2024-04-10", "cal_social"]) == 0

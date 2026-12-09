"""Tests for aura sick-check on synthetic demo data."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from aura import cli, config, demo, sick_check

FIXED_END = dt.date(2026, 6, 30)


def test_sick_check_likely_and_clear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    home = tmp_path / "demo_sick"
    demo.prepare(home, end=FIXED_END, days=730, seed=42)
    lm = demo.landmarks(FIXED_END, days=730)

    for k, v in demo.demo_env(home).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("AURA_DEMO_HOME", str(home))
    config.reload()
    try:
        # First night of Fake Illness 1 + 1 day -> LIKELY
        ill_day2 = lm["illness1_start"] + dt.timedelta(days=1)
        msg_ill = sick_check.build_message(ill_day2, do_pull=False)
        assert "LIKELY" in msg_ill, f"expected LIKELY on {ill_day2}, got:\n{msg_ill}"

        # Quiet date -> CLEAR
        msg_quiet = sick_check.build_message(lm["quiet_date"], do_pull=False)
        assert "CLEAR" in msg_quiet, f"expected CLEAR on {lm['quiet_date']}, got:\n{msg_quiet}"

        # Last night of demo dataset -> WATCH
        msg_end = sick_check.build_message(FIXED_END, do_pull=False)
        assert "WATCH" in msg_end, f"expected WATCH on {FIXED_END}, got:\n{msg_end}"

        # CLI wrapper `aura sick-check --demo --date ...` works offline
        rc = cli.main(["sick-check", "--demo", "--date", ill_day2.isoformat()])
        assert rc == 0
        out = capsys.readouterr().out
        assert "LIKELY" in out
    finally:
        monkeypatch.undo()
        config.reload()

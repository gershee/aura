"""End-to-end pipeline integration test on the synthetic demo dataset."""
from __future__ import annotations

import datetime as dt
import pickle
from pathlib import Path

import pytest

from aura import config, demo, run_all

FIXED_END = dt.date(2026, 6, 30)


def test_full_pipeline_on_demo_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "demo_pipeline"
    demo.prepare(home, end=FIXED_END, days=730, seed=42)
    lm = demo.landmarks(FIXED_END, days=730)

    for k, v in demo.demo_env(home).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("AURA_BOOT_N", "200")
    config.reload()
    try:
        rc = run_all.main(["--no-pull"], demo=True)
        assert rc == 0

        html_files = sorted((home / "out").glob("Aura-v3-*.html"))
        md_files = sorted((home / "out").glob("FINDINGS-*.md"))
        assert len(html_files) == 1
        assert len(md_files) == 1

        html = html_files[0].read_text(encoding="utf-8")
        assert "Today" in html
        assert "WATCH" in html

        state = pickle.loads((home / "work" / "last_run.pkl").read_bytes())
        findings = state["findings"]
        ctx = state["ctx"]

        assert len(findings) >= 10

        expected_modules = (
            "anomaly",
            "lagged",
            "thresholds",
            "recipes",
            "regimes",
            "runfit",
            "sleeparch",
            "calendar_load",
            "weather",
            "travel",
            "rhythm",
            "fitness",
            "recovery",
            "training",
        )
        for mod in expected_modules:
            assert mod in ctx, f"missing module ctx: {mod}"
            if isinstance(ctx[mod], dict):
                assert "error" not in ctx[mod], f"module {mod} reported error: {ctx[mod].get('error')}"
            mod_findings = [f for f in findings if f.module == mod]
            assert len(mod_findings) >= 1, f"module {mod} produced 0 findings"

        # Travel module detected the Lisbon trip
        trips = ctx["travel"].get("trips") or []
        assert any(
            t["start"] <= lm["trip_end"].isoformat() and t["end"] >= lm["trip_start"].isoformat()
            for t in trips
        ), f"Lisbon trip not found in travel ctx: {trips}"

        # Anomaly module discovered an unlabelled illness-like window overlapping Fake Illness 2
        ill_like = ctx["anomaly"].get("illness_like_windows") or []
        assert any(
            w["start"] <= lm["illness2_end"].isoformat() and w["end"] >= lm["illness2_start"].isoformat()
            for w in ill_like
        ), f"Fake Illness 2 not discovered in illness_like_windows: {ill_like}"
    finally:
        monkeypatch.undo()
        config.reload()

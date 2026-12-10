"""Tests for aura.insights, aura.deep_insights, and report_v3 integration."""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from aura import config, deep_insights, demo, report_v3, run_all
from aura.findings import Finding
from aura.insights import compute

FIXED_END = dt.date(2026, 6, 30)
SNAKE_RE = re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b")


def test_deep_insights_on_demo_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "demo_insights"
    demo.prepare(home, end=FIXED_END, days=730, seed=42)
    for k, v in demo.demo_env(home).items():
        monkeypatch.setenv(k, v)
    config.reload()
    try:
        rc = run_all.main(["--no-pull"], demo=True)
        assert rc == 0

        cards_path = config.WORK / "insights" / "cards.json"
        assert cards_path.is_file()
        payload = json.loads(cards_path.read_text(encoding="utf-8"))
        cards = payload.get("cards") or []
        assert len(cards) >= 4
        assert [c["order"] for c in cards] == sorted(c["order"] for c in cards)

        html_sec = deep_insights.render_deep_insights_section(payload, max_visible=6)
        n_vis = min(len(cards), 6)
        assert html_sec.count('<article class="card insight-card">') == n_vis
        assert html_sec.count("<svg ") == n_vis
        assert html_sec.count("<strong>Do this:</strong>") == n_vis
        assert html_sec.count("<summary>See the numbers</summary>") == n_vis

        sizes = [float(s) for s in re.findall(r'font-size="([0-9.]+)"', html_sec)]
        assert len(sizes) >= 12
        assert min(sizes) >= 12.0

        visible_only = re.sub(r"<details\b.*?</details>", "", html_sec, flags=re.S)
        visible_text = re.sub(r"<[^>]+>", " ", visible_only)
        for tok in ("->", ">=", "<=", "hr_ok", "illness_like", "/Users/"):
            assert tok not in visible_text, f"Visible text leaked token: {tok}"
        assert not SNAKE_RE.findall(visible_text), f"Visible text leaked snake_case: {SNAKE_RE.findall(visible_text)}"
    finally:
        monkeypatch.undo()
        config.reload()


def test_deep_insights_gates_out_sparse_dataset(tmp_path: Path) -> None:
    cache_dir = tmp_path / "sparse_cache"
    cache_dir.mkdir(parents=True)
    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "year": dates.year,
        "month": dates.month,
        "dow_num": dates.day_of_week,
        "hrv": np.full(30, 55.0),
        "rhr": np.full(30, 50.0),
        "sleep_stress": np.full(30, 16.0),
        "sleep_score": np.full(30, 80.0),
        "day_stress_avg": np.full(30, 26.0),
        "day_steps": np.full(30, 9500.0),
        "bed_h18": np.full(30, 5.2),
        "in_bed_h": np.full(30, 7.6),
        "run_miles": np.zeros(30),
        "run_miles_28d": np.zeros(30),
        "clean_home": np.ones(30, dtype=bool),
        "away": np.zeros(30, dtype=bool),
        "hrv_dev": np.zeros(30),
        "rhr_dev": np.zeros(30),
        "sleep_stress_dev": np.zeros(30),
        "sleep_score_dev": np.zeros(30),
        "day_stress_avg_dev": np.zeros(30),
        "bed_h18_dev": np.zeros(30),
        "hrv_g2dev": np.zeros(30),
        "day_stress_avg_g2dev": np.zeros(30),
    })
    df.to_csv(cache_dir / "daily_full.csv", index=False)

    payload = compute.compute_cards(cache_dir=cache_dir, sick_labels_path=tmp_path / "missing_sick.json")
    assert payload["cards"] == []
    assert payload["n_days"] == 30


def test_evening_sick_warning_gating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AURA_EVENTS", str(tmp_path / "missing_events.json"))
    config.reload()
    try:
        n = 240
        rng = np.random.default_rng(7)
        dates = pd.date_range("2025-06-01", periods=n, freq="D")
        ds_dev = rng.normal(0.0, 2.2, size=n)
        hrv_dev = rng.normal(0.0, 3.0, size=n)
        bb_low_dev = rng.normal(0.0, 3.0, size=n)
        df = pd.DataFrame({
            "date": dates,
            "run_miles": np.zeros(n),
            "day_stress_avg_g2dev": ds_dev,
            "hrv_g2dev": hrv_dev,
            "day_bb_low_g2dev": bb_low_dev,
            "ev_tags": [""] * n,
        })
        clean = pd.Series(True, index=df.index)

        def _write_labels(indices: list[int]) -> Path:
            for k, ei in enumerate(indices):
                df.loc[ei - 1, "day_stress_avg_g2dev"] = 11.5 + 0.7 * k
                df.loc[ei, "day_stress_avg_g2dev"] = 17.5 + 0.8 * k
                df.loc[ei, "hrv_g2dev"] = -14.0 - 0.9 * k
                df.loc[ei - 1, "day_bb_low_g2dev"] = -9.5 - 0.6 * k
                clean.iloc[ei : ei + 3] = False
            p = tmp_path / f"sick_{len(indices)}.json"
            p.write_text(
                json.dumps([{"start": dates[ei].date().isoformat(), "end": dates[ei + 1].date().isoformat()} for ei in indices]),
                encoding="utf-8",
            )
            return p

        p2 = _write_labels([40, 90])
        assert compute._card_8_evening_sick_warning(df, clean, sick_labels_path=p2) is None

        p4 = _write_labels([40, 90, 145, 200])
        card = compute._card_8_evening_sick_warning(df, clean, sick_labels_path=p4)
        assert card is not None
        assert card["id"] == "evening_sick_warning"
        assert card["badge"] == "Early lead"
        assert card["metrics"]["n_episodes"] == 4
        assert card["metrics"]["d1_stress_diff"] >= 10.0
    finally:
        monkeypatch.undo()
        config.reload()


def test_report_v3_fallback_when_deep_insights_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    df = pd.DataFrame({
        "date": pd.to_datetime(["2026-12-08", "2026-12-09"]),
        "hrv": [61.0, 43.0],
        "rhr": [46.0, 52.0],
        "sleep_stress": [9.0, 29.0],
        "in_bed_h": [8.8, 7.8],
        "score": [86.0, 62.0],
        "clean_home": [True, True],
        "away": [False, False],
    })
    f = Finding(
        id="rhythm_dow_effects",
        module="rhythm",
        title="Weekend rhythm",
        text="Saturday sleep scores dip by 8 points.",
        direction="bad",
        confidence="high",
        effect=None,
    )
    ctx = {
        "rhythm": {
            "dow": [
                {"day": d, "score": 80 - i, "bed_h18": 5.0, "sleep_stress": 15.0}
                for i, d in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
            ]
        }
    }

    monkeypatch.setattr(deep_insights, "load_deep_cards", lambda auto_rebuild=True: None)
    html_sec, _ = report_v3._render_insights(df, [f], ctx)
    assert "Personal insights" in html_sec
    assert "Early lead" not in html_sec

    def _boom(auto_rebuild: bool = True):
        raise RuntimeError("boom")

    monkeypatch.setattr(deep_insights, "load_deep_cards", _boom)
    html_sec_err, _ = report_v3._render_insights(df, [f], ctx)
    assert "Personal insights" in html_sec_err

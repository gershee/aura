"""Unit tests for stats toolkit, sick detector, and all insight modules."""
from __future__ import annotations

import datetime as dt
import unittest

import pandas as pd

from aura_health.modules import run_all_modules
from aura_health.normalize import merge_sources
from aura_health.sick import assess_latest
from aura_health.sources import SourceResult
from aura_health.sources.synthetic import generate_synthetic_data


class TestModules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        res = generate_synthetic_data(days=200, end_date=dt.date(2026, 11, 15), seed=42)
        cls.df, cls.details, cls.acts = merge_sources([res])

    def test_all_modules_on_synthetic_data(self):
        findings, ctx, skipped = run_all_modules(self.df, self.details, self.acts)
        self.assertGreaterEqual(len(findings), 8)
        mods_seen = {f.module for f in findings}
        for expected in ("recovery", "rhythm", "lagged", "thresholds", "recipes", "sleeparch", "regimes", "anomaly"):
            self.assertIn(expected, mods_seen, f"Missing findings from {expected}")
        self.assertEqual(skipped, [])
        self.assertIn("today", ctx["recovery"])
        self.assertIn("ideal_week", ctx["rhythm"])

        sick = assess_latest(self.df)
        self.assertIn(sick["level"], ("clear", "watch", "likely"))

    def test_partial_strava_only_skips_gracefully(self):
        dates = pd.date_range("2026-06-01", periods=60, freq="D").strftime("%Y-%m-%d").tolist()
        rows = [{"date": d, "run_n": 1 if i % 2 == 0 else 0, "run_miles": 5.0 if i % 2 == 0 else 0.0} for i, d in enumerate(dates)]
        df, det, acts = merge_sources([SourceResult(source="strava", daily=pd.DataFrame(rows))])
        findings, _ctx, skipped = run_all_modules(df, det, acts)
        skipped_mods = {s.module for s in skipped}
        self.assertTrue({"recovery", "rhythm", "lagged", "thresholds", "recipes", "sleeparch", "anomaly"}.issubset(skipped_mods))
        # No crash, plain-English reasons present
        for s in skipped:
            self.assertTrue(len(s.reason) > 10)
        self.assertIsInstance(findings, list)


if __name__ == "__main__":
    unittest.main()

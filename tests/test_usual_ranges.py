"""Tests for shared Today hero & sparkline usual-range baseline helpers."""
from __future__ import annotations

import datetime as dt
import unittest

import pandas as pd

from aura_health.modules import run_all_modules
from aura_health.modules.recovery import TODAY_METRICS, vital_status, vital_usual_ranges
from aura_health.normalize import merge_sources
from aura_health.report import _usual_ranges_for_vitals, render_report_html
from aura_health.sources.synthetic import generate_synthetic_data


class TestUsualRanges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        res = generate_synthetic_data(days=120, end_date=dt.date(2026, 11, 15), seed=99)
        cls.df, cls.details, cls.acts = merge_sources([res])

    def test_vital_status_classification(self):
        self.assertEqual(vital_status(42.0, 50.0, 70.0, good_hi=True), "off")
        self.assertEqual(vital_status(75.0, 50.0, 70.0, good_hi=True), "better")
        self.assertEqual(vital_status(60.0, 50.0, 70.0, good_hi=True), "normal")

        self.assertEqual(vital_status(62.0, 48.0, 56.0, good_hi=False), "off")
        self.assertEqual(vital_status(44.0, 48.0, 56.0, good_hi=False), "better")
        self.assertEqual(vital_status(52.0, 48.0, 56.0, good_hi=False), "normal")
        self.assertEqual(vital_status(None, 48.0, 56.0, good_hi=False), "normal")

    def test_today_hero_and_sparklines_share_exact_baseline(self):
        from aura_health.modules import recovery

        # 1. Direct identity: recovery.run(df) and vital_usual_ranges(df, cols) agree to machine precision
        _, direct_rec_ctx = recovery.run(self.df)
        direct_by_key = {m["key"]: m for m in direct_rec_ctx["today"]["metrics"]}
        cols = [spec[0] for spec in TODAY_METRICS]
        direct = vital_usual_ranges(self.df, cols)

        for key in ("hrv", "rhr", "sleep_stress", "score", "in_bed_h", "asleep_h"):
            self.assertIn(key, direct_by_key)
            d_med, d_p10, d_p90 = direct[key]
            self.assertIsNotNone(d_med)
            self.assertAlmostEqual(direct_by_key[key]["usual"], d_med, places=6)
            self.assertAlmostEqual(direct_by_key[key]["p10"], d_p10, places=6)
            self.assertAlmostEqual(direct_by_key[key]["p90"], d_p90, places=6)

        # 2. Full pipeline identity: _usual_ranges_for_vitals in report.py matches Today hero metrics
        findings, ctx, _ = run_all_modules(self.df, self.details, self.acts)
        today_ctx = ctx["recovery"]["today"]
        by_key = {m["key"]: m for m in today_ctx["metrics"]}
        shared = _usual_ranges_for_vitals(self.df, cols, rec_ctx=ctx.get("recovery"))
        for key in ("hrv", "rhr", "sleep_stress", "score", "in_bed_h", "asleep_h"):
            med, p10, p90 = shared[key]
            self.assertAlmostEqual(by_key[key]["usual"], med, places=6)
            self.assertAlmostEqual(by_key[key]["p10"], p10, places=6)
            self.assertAlmostEqual(by_key[key]["p90"], p90, places=6)

        html = render_report_html(self.df, findings, ctx, activities=self.acts, sources_used=["demo"])
        self.assertIn('id="today"', html)
        self.assertIn("Last 30 days", html)
        self.assertIn("usual", html.lower())

    def test_short_history_requires_min_clean_nights(self):
        tiny = self.df.head(6).copy()
        res_tiny = vital_usual_ranges(tiny, ["hrv", "rhr"])
        self.assertEqual(res_tiny["hrv"], (None, None, None))

        short12 = self.df.head(14).copy()
        res14 = vital_usual_ranges(short12, ["hrv", "rhr"])
        self.assertIsNotNone(res14["hrv"][0])
        self.assertLessEqual(res14["hrv"][1], res14["hrv"][0])
        self.assertLessEqual(res14["hrv"][0], res14["hrv"][2])


if __name__ == "__main__":
    unittest.main()

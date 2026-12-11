"""Tests for shared Today hero & sparkline usual-range baseline helpers."""
from __future__ import annotations

import datetime as dt
import re
import unittest

import pandas as pd

from aura_health.modules import anomaly, recovery, run_all_modules
from aura_health.modules.recovery import TODAY_METRICS, metric_display_decimals, vital_status, vital_usual_ranges
from aura_health.normalize import merge_sources
from aura_health.report import EN_DASH, _usual_ranges_for_vitals, _vital_range_row, render_report_html
from aura_health.sources.synthetic import (
    DEFAULT_DEMO_DAYS,
    DEFAULT_DEMO_END,
    DEFAULT_DEMO_SEED,
    generate_synthetic_data,
)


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

    def test_vital_status_matches_displayed_rounded_bounds(self):
        # Exact regression for Sleep stress 21 vs p10=12.52, p90=20.56 (displays "normal 13–21")
        self.assertEqual(vital_status(21.0, 12.52, 20.56, good_hi=False, nd=0), "normal")
        self.assertEqual(vital_status(22.0, 12.52, 20.56, good_hi=False, nd=0), "off")
        self.assertEqual(vital_status(12.0, 12.52, 20.56, good_hi=False, nd=0), "better")
        # Rounding boundary for 1-decimal metrics (e.g. Time in bed)
        self.assertEqual(vital_status(7.46, 7.48, 8.62, good_hi=True, nd=1), "normal")
        self.assertEqual(vital_status(7.44, 7.48, 8.62, good_hi=True, nd=1), "off")

    def test_today_metrics_displayed_range_iff_normal(self):
        # Verify on full demo dataset (including anomaly clean_home masking) and test dataset
        demo_res = generate_synthetic_data(days=DEFAULT_DEMO_DAYS, end_date=DEFAULT_DEMO_END, seed=DEFAULT_DEMO_SEED)
        demo_df, _, _ = merge_sources([demo_res])
        _, anom_ctx = anomaly.run(demo_df)
        work_demo = demo_df.copy()
        for win in (anom_ctx.get("windows") or []):
            mask = (work_demo["date"] >= pd.Timestamp(win["start"])) & (work_demo["date"] <= pd.Timestamp(win["end"]))
            work_demo.loc[mask, "clean_home"] = False

        for label, frame in (("short_99", self.df), ("full_demo", work_demo)):
            _, rec_ctx = recovery.run(frame)
            metrics = rec_ctx["today"]["metrics"]
            self.assertTrue(len(metrics) >= 4, f"Expected Today metrics for {label}")
            for m in metrics:
                val, p10, p90 = m.get("value"), m.get("p10"), m.get("p90")
                if val is None or p10 is None or p90 is None:
                    continue
                nd = int(m.get("nd") if m.get("nd") is not None else metric_display_decimals(m["key"], m.get("unit", "")))
                v_disp = float(f"{val:.{nd}f}")
                lo_disp = float(f"{p10:.{nd}f}")
                hi_disp = float(f"{p90:.{nd}f}")
                inside = lo_disp <= v_disp <= hi_disp
                self.assertEqual(
                    m["status"] == "normal",
                    inside,
                    f"[{label}] {m['key']}: displayed {v_disp} vs [{lo_disp}, {hi_disp}] had status={m['status']}",
                )
                row_html = _vital_range_row(m)
                m_val = re.search(r'<strong class="vital-val">([0-9.]+)', row_html)
                m_badge = re.search(r'<span class="vital-badge badge-[a-z]+">([^<]+)</span>', row_html)
                m_rng = re.search(rf"normal ([0-9.]+){EN_DASH}([0-9.]+)", row_html)
                self.assertIsNotNone(m_val, row_html)
                self.assertIsNotNone(m_badge, row_html)
                self.assertIsNotNone(m_rng, row_html)
                rv = float(m_val.group(1))
                rlo, rhi = float(m_rng.group(1)), float(m_rng.group(2))
                self.assertEqual(
                    m_badge.group(1) == "Normal",
                    rlo <= rv <= rhi,
                    f"[{label}] {m['key']} HTML mismatch: val={rv}, range={rlo}–{rhi}, badge={m_badge.group(1)}",
                )


if __name__ == "__main__":
    unittest.main()

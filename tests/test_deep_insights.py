"""Tests for gated deep insights engine, 5 long-history cards, and report UX cleanliness."""
from __future__ import annotations

import datetime as dt
import re
import unittest

import pandas as pd

from aura_health.insights import compute_cards_from_frames, render_deep_insights_section
from aura_health.modules import run_all_modules
from aura_health.normalize import merge_sources
from aura_health.report import render_report_html
from aura_health.sources import SourceResult
from aura_health.sources.synthetic import DEFAULT_DEMO_DAYS, generate_synthetic_data

EXPECTED_12_NON_CAL_CARDS = {
    "weekend_bedtime",
    "stressor_budget",
    "prebed_forecaster",
    "run_couch_wave",
    "baseline_map",
    "run_economy_cliff",
    "evening_sick_warning",
    "weekend_sleep_shift",
    "run_freq_economy",
    "seasonal_daylight_swing",
    "cycling_recovery",
    "yoga_recovery",
}

FORBIDDEN_CODE_TOKENS = (
    "bed_h18",
    "sleep_stress",
    "hrv_dev",
    "rhr_dev",
    "run_miles_28d",
    "cycling_h_28d",
    "day_stress_avg",
    "illness_like",
    "hr_ok",
)


def _visible_text(html_doc: str) -> str:
    stripped = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", html_doc, flags=re.I | re.S)
    stripped = re.sub(r"<[^>]+>", " ", stripped)
    return re.sub(r"\s+", " ", stripped)


class TestDeepInsights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        res = generate_synthetic_data(days=DEFAULT_DEMO_DAYS)
        cls.df, cls.details, cls.acts = merge_sources([res])
        cls.findings, cls.ctx, cls.skipped = run_all_modules(
            cls.df, details=cls.details, activities=cls.acts
        )

    def test_all_12_non_calendar_cards_fire_on_demo(self):
        self.assertEqual(self.skipped, [])
        cards_data = self.ctx.get("deep_insights", {})
        by_id = {c["id"]: c for c in cards_data.get("cards", [])}
        self.assertEqual(set(by_id.keys()), EXPECTED_12_NON_CAL_CARDS)
        self.assertEqual(by_id["yoga_recovery"].get("badge"), "lead")

    def test_calendar_card_gates_on_and_off(self):
        no_cal_ids = {c["id"] for c in self.ctx.get("deep_insights", {}).get("cards", [])}
        self.assertNotIn("calendar_recovery", no_cal_ids)

        df2 = self.df.copy()
        cal_rows = []
        for i, d in enumerate(df2["date"].head(360)):
            is_late = (i % 4 == 0)
            is_busy = (i % 5 == 0)
            cal_rows.append({
                "date": str(d)[:10],
                "cal_n": 4 if is_busy else 1,
                "cal_busy_h": 4.5 if is_busy else 1.0,
                "cal_late": 1.0 if is_late else 0.0,
                "cal_social": 1.0 if (i % 7 == 5) else 0.0,
                "cal_work": 1.0 if is_busy else 0.0,
            })
            if is_late and i + 1 < len(df2):
                df2.loc[i, "day_stress_avg"] = float(df2.loc[i, "day_stress_avg"]) + 7.0
                df2.loc[i + 1, "hrv"] = float(df2.loc[i + 1, "hrv"]) - 8.0
            if is_busy and i + 1 < len(df2):
                df2.loc[i, "day_stress_avg"] = float(df2.loc[i, "day_stress_avg"]) + 5.0
                df2.loc[i + 1, "hrv"] = float(df2.loc[i + 1, "hrv"]) - 5.0
        cards_cal = compute_cards_from_frames(df2, activities=self.acts, cal_days=pd.DataFrame(cal_rows))
        cal_ids = {c["id"] for c in cards_cal.get("cards", [])}
        self.assertIn("calendar_recovery", cal_ids)

    def test_thin_and_strava_only_data_gate_off_cleanly(self):
        short_df = self.df.tail(120).copy()
        short_acts = [a for a in self.acts if str(a.get("date") or "") >= short_df["date"].min().strftime("%Y-%m-%d")]
        short_cards = compute_cards_from_frames(short_df, activities=short_acts)
        short_ids = {c["id"] for c in short_cards.get("cards", [])}
        for long_id in (
            "weekend_sleep_shift",
            "run_freq_economy",
            "seasonal_daylight_swing",
            "cycling_recovery",
            "yoga_recovery",
        ):
            self.assertNotIn(long_id, short_ids)

        dates = pd.date_range("2026-06-01", periods=90, freq="D").strftime("%Y-%m-%d").tolist()
        strava_rows = [{"date": d, "run_n": 1 if i % 2 == 0 else 0, "run_miles": 4.5 if i % 2 == 0 else 0.0} for i, d in enumerate(dates)]
        s_df, _det, s_acts = merge_sources([SourceResult(source="strava", daily=pd.DataFrame(strava_rows))])
        strava_cards = compute_cards_from_frames(s_df, activities=s_acts)
        self.assertEqual(strava_cards.get("cards", []), [])

    def test_rendered_report_has_no_external_urls_or_code_tokens(self):
        cards_html = render_deep_insights_section(self.ctx["deep_insights"])
        self.assertNotIn("http://", cards_html)
        self.assertNotIn("https://", cards_html)
        self.assertIn("Mobility &amp; recovery", cards_html)
        self.assertIn("Yoga days", cards_html)

        full_html = render_report_html(
            self.df,
            self.findings,
            self.ctx,
            skipped=self.skipped,
            sources_used=["demo"],
            activities=self.acts,
        )
        self.assertNotIn("http://", full_html)
        self.assertNotIn("https://", full_html)

        visible = _visible_text(full_html)
        for tok in FORBIDDEN_CODE_TOKENS:
            self.assertNotRegex(visible, rf"\b{re.escape(tok)}\b", f"Found raw token {tok} in visible text")


if __name__ == "__main__":
    unittest.main()

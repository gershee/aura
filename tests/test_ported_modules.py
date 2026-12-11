"""Tests for ported multi-source insight modules, ICS calendar parser, daylight helper, and ledes."""
from __future__ import annotations

import datetime as dt
import unittest

import pandas as pd

from aura_health import ledes
from aura_health.context import approx_daylight_hours, load_calendar_days
from aura_health.ics import parse_ics_text
from aura_health.modules import calendar_load, fitness, runfit, training, travel, weather
from aura_health.normalize import merge_sources
from aura_health.sources.synthetic import generate_synthetic_data


class TestPortedModules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        res = generate_synthetic_data(days=260, end_date=dt.date(2026, 11, 15), seed=314)
        cls.df, cls.details, cls.acts = merge_sources([res])

    def test_runfit_fitness_training_and_travel(self):
        rf_f, rf_ctx = runfit.run(self.df, self.acts)
        self.assertNotIn("skipped", rf_ctx)
        self.assertGreaterEqual(len(rf_f), 1)
        runs_df = rf_ctx["runs"]

        fit_f, fit_ctx = fitness.run(self.df, runs_analysed=runs_df, wx_daily=self.df)
        self.assertNotIn("skipped", fit_ctx)
        self.assertGreaterEqual(len(fit_f), 1)

        tr_f, tr_ctx = training.run(self.df, activities=self.acts, runs_analysed=runs_df)
        self.assertNotIn("skipped", tr_ctx)
        self.assertGreaterEqual(len(tr_f), 1)

        tv_f, tv_ctx = travel.run(self.df)
        self.assertNotIn("skipped", tv_ctx)
        self.assertIsInstance(tv_f, list)

    def test_weather_and_daylight_offline(self):
        wx_f, wx_ctx = weather.run(self.df)
        self.assertIsInstance(wx_f, list)
        self.assertIsInstance(wx_ctx, dict)

        dl = approx_daylight_hours(pd.Series(["2026-06-21", "2026-12-21"]), 42.36)
        self.assertGreater(dl[0], 14.5)
        self.assertLess(dl[1], 9.8)

    def test_ics_parser_and_calendar_load(self):
        sample_ics = "\r\n".join([
            "BEGIN:VCALENDAR",
            "VERSION:2.0",
            "BEGIN:VEVENT",
            "UID:evt-1",
            "DTSTART:20260710T203000",
            "DTEND:20260710T223000",
            "SUMMARY:Dinner with friends",
            "END:VEVENT",
            "BEGIN:VEVENT",
            "UID:evt-2",
            "DTSTART;VALUE=DATE:20260712",
            "DTEND;VALUE=DATE:20260714",
            "SUMMARY:Flight to Denver",
            "END:VEVENT",
            "END:VCALENDAR",
        ])
        events = parse_ics_text(sample_ics)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["summary"], "Dinner with friends")

        cal_empty = load_calendar_days("2026-07-01", "2026-07-31", ics_paths=[])
        self.assertTrue(cal_empty.empty)

        cal_f, cal_ctx = calendar_load.run(self.df, cal_days=None)
        self.assertEqual(cal_f, [])
        self.assertEqual(cal_ctx, {})

    def test_ledes_applies_plain_english_without_clobbering_fields(self):
        rf_f, rf_ctx = runfit.run(self.df, self.acts)
        if rf_f:
            orig_title = rf_f[0].title
            ledes.apply(rf_f, {"runfit": rf_ctx})
            self.assertEqual(rf_f[0].title, orig_title)
            self.assertIsInstance(rf_f[0].extra, dict)


if __name__ == "__main__":
    unittest.main()

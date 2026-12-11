"""Unit tests for multi-source normalization, deduplication, and dynamic timezone detection."""
from __future__ import annotations

import unittest

import pandas as pd

from aura_health.normalize import merge_sources
from aura_health.sources import SourceResult


class TestNormalize(unittest.TestCase):
    def test_merge_priority_dedupe_and_dynamic_tz(self):
        dates = pd.date_range("2026-08-01", periods=45, freq="D").strftime("%Y-%m-%d").tolist()
        garmin_rows = [
            {
                "date": d,
                "sleep_present": 1.0,
                "score": 80.0 + (i % 5),
                "hrv": 60.0 + (i % 7),
                "rhr": 50.0,
                "in_bed_h": 8.0,
                "bed_h18": 4.5,
                # Home is UTC+1/+2 (e.g. Europe), days 20..22 away at UTC-5
                "tz_offset_h": -5.0 if 20 <= i <= 22 else (2.0 if i % 2 == 0 else 1.0),
                "run_n": 1 if i == 10 else 0,
                "run_miles": 5.0 if i == 10 else 0.0,
            }
            for i, d in enumerate(dates)
        ]
        strava_rows = [
            {
                "date": d,
                "run_n": 1 if i in (10, 15) else 0,
                "run_miles": 5.05 if i == 10 else (4.0 if i == 15 else 0.0),
                "run_min": 42.0 if i in (10, 15) else 0.0,
            }
            for i, d in enumerate(dates)
        ]
        garmin_acts = [
            {"id": "g1", "source": "garmin", "date": dates[10], "start": f"{dates[10]}T07:30:00", "miles": 5.0, "is_run": True}
        ]
        strava_acts = [
            # Duplicate of Garmin run within 2 minutes and 1% distance
            {"id": "s1", "source": "strava", "date": dates[10], "start": f"{dates[10]}T07:32:00", "miles": 5.05, "is_run": True},
            # Distinct run only on Strava
            {"id": "s2", "source": "strava", "date": dates[15], "start": f"{dates[15]}T08:00:00", "miles": 4.0, "is_run": True},
        ]

        df, _det, acts = merge_sources([
            SourceResult(source="garmin", daily=pd.DataFrame(garmin_rows), activities=garmin_acts),
            SourceResult(source="strava", daily=pd.DataFrame(strava_rows), activities=strava_acts),
        ])

        self.assertEqual(len(df), 45)
        # Dynamic home timezone: +1/+2 is home (away=0), -5 is away (away=1)
        self.assertEqual(df.loc[0, "away"], 0.0)
        self.assertEqual(df.loc[21, "away"], 1.0)
        self.assertFalse(bool(df.loc[21, "clean_home"]))
        # Centered baseline deviations computed
        self.assertIn("hrv_dev", df.columns)
        self.assertTrue(df["hrv_dev"].notna().sum() >= 20)
        # Activity deduplication kept g1 and s2, dropped duplicate s1
        self.assertEqual([a["id"] for a in acts], ["g1", "s2"])

    def test_strava_only_without_sleep(self):
        dates = pd.date_range("2026-09-01", periods=30, freq="D").strftime("%Y-%m-%d").tolist()
        rows = [{"date": d, "run_n": 1 if i % 3 == 0 else 0, "run_miles": 4.0 if i % 3 == 0 else 0.0} for i, d in enumerate(dates)]
        df, _det, _acts = merge_sources([SourceResult(source="strava", daily=pd.DataFrame(rows))])
        self.assertEqual(len(df), 30)
        self.assertTrue((df["away"] == 0.0).all())
        self.assertIn("run_miles_7d", df.columns)


if __name__ == "__main__":
    unittest.main()

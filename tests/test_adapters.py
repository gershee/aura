"""Unit tests for all source adapters (Apple Health, Strava, Garmin, Health Connect)."""
from __future__ import annotations

import datetime as dt
import gzip
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from aura_health.sources.apple_health import AppleHealthAdapter, parse_export_file, parse_export_stream
from aura_health.sources.garmin import GarminAdapter, save_raw as save_garmin_raw
from aura_health.sources.health_connect import HealthConnectAdapter, parse_export as parse_hc_export
from aura_health.sources.strava import StravaAdapter, parse_strava_activities

SAMPLE_APPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<HealthData locale="en_US">
  <Record type="HKCategoryTypeIdentifierSleepAnalysis" value="HKCategoryValueSleepAnalysisAsleepDeep"
          startDate="2026-10-10 23:15:00 -0400" endDate="2026-10-11 00:45:00 -0400"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis" value="HKCategoryValueSleepAnalysisAsleepREM"
          startDate="2026-10-11 04:30:00 -0400" endDate="2026-10-11 06:00:00 -0400"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis" value="HKCategoryValueSleepAnalysisAsleepCore"
          startDate="2026-10-11 00:45:00 -0400" endDate="2026-10-11 04:30:00 -0400"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis" value="HKCategoryValueSleepAnalysisAwake"
          startDate="2026-10-11 02:00:00 -0400" endDate="2026-10-11 02:15:00 -0400"/>
  <Record type="HKQuantityTypeIdentifierHeartRateVariabilitySDNN" value="64.5"
          startDate="2026-10-11 03:00:00 -0400" endDate="2026-10-11 03:01:00 -0400"/>
  <Record type="HKQuantityTypeIdentifierRestingHeartRate" value="51"
          startDate="2026-10-11 06:30:00 -0400" endDate="2026-10-11 06:30:00 -0400"/>
  <Record type="HKQuantityTypeIdentifierRespiratoryRate" value="14.2"
          startDate="2026-10-11 03:00:00 -0400" endDate="2026-10-11 03:01:00 -0400"/>
  <Record type="HKQuantityTypeIdentifierOxygenSaturation" value="0.97"
          startDate="2026-10-11 04:00:00 -0400" endDate="2026-10-11 04:01:00 -0400"/>
  <Record type="HKQuantityTypeIdentifierStepCount" value="8420"
          startDate="2026-10-11 09:00:00 -0400" endDate="2026-10-11 18:00:00 -0400"/>
  <Workout workoutActivityType="HKWorkoutActivityTypeRunning" duration="45.0" durationUnit="min"
           totalDistance="5.0" totalDistanceUnit="mi"
           startDate="2026-10-11 07:30:00 -0400" endDate="2026-10-11 08:15:00 -0400">
    <WorkoutStatistics type="HKQuantityTypeIdentifierHeartRate" average="148" maximum="166"/>
  </Workout>
</HealthData>
"""


class TestAdapters(unittest.TestCase):
    def test_apple_health_xml_and_zip(self):
        parsed = parse_export_stream(io.BytesIO(SAMPLE_APPLE_XML.encode("utf-8")))
        self.assertEqual(len(parsed["daily"]), 1)
        row = parsed["daily"][0]
        self.assertEqual(row["date"], "2026-10-11")
        self.assertEqual(row["sleep_present"], 1.0)
        self.assertAlmostEqual(row["deep_min"], 90.0, places=1)
        self.assertAlmostEqual(row["rem_min"], 90.0, places=1)
        self.assertAlmostEqual(row["awake_min"], 15.0, places=1)
        self.assertAlmostEqual(row["hrv"], 64.5, places=1)
        self.assertAlmostEqual(row["rhr"], 51.0, places=1)
        self.assertAlmostEqual(row["spo2_avg"], 97.0, places=1)
        self.assertEqual(row["day_steps"], 8420.0)
        self.assertEqual(row["run_n"], 1)
        self.assertAlmostEqual(row["run_miles"], 5.0, places=2)
        self.assertEqual(len(parsed["activities"]), 1)
        self.assertEqual(parsed["activities"][0]["avg_hr"], 148.0)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            zip_path = td_p / "export.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("apple_health_export/export.xml", SAMPLE_APPLE_XML)
            z_parsed = parse_export_file(zip_path)
            self.assertEqual(z_parsed["daily"][0]["date"], "2026-10-11")

            raw_root = td_p / "raw"
            adapter = AppleHealthAdapter()
            adapter.pull(raw_root, export_path=zip_path)
            res = adapter.normalize(raw_root)
            self.assertEqual(len(res.daily), 1)
            self.assertEqual(len(res.activities), 1)

    def test_strava_fixtures(self):
        items = [
            {
                "activity": {
                    "id": 1001,
                    "name": "Morning Tempo",
                    "sport_type": "Run",
                    "start_date_local": "2026-10-12T07:00:00Z",
                    "moving_time": 2700,
                    "distance": 8046.72,
                    "average_heartrate": 154.0,
                    "max_heartrate": 172.0,
                    "total_elevation_gain": 65.0,
                },
                "streams": {"heartrate": {"data": [140, 155, 160]}},
            }
        ]
        per_day, acts = parse_strava_activities(items)
        self.assertIn("2026-10-12", per_day)
        self.assertAlmostEqual(per_day["2026-10-12"]["run_miles"], 5.0, places=2)
        self.assertEqual(acts[0]["has_hr_stream"], True)

        with tempfile.TemporaryDirectory() as td:
            raw_root = Path(td) / "raw"
            act_dir = raw_root / "strava" / "activities"
            act_dir.mkdir(parents=True)
            with gzip.open(act_dir / "2026-10-12_1001.json.gz", "wt", encoding="utf-8") as fh:
                json.dump(items[0], fh)
            res = StravaAdapter().normalize(raw_root)
            self.assertEqual(len(res.daily), 1)
            self.assertIn("activities and heart-rate streams only", res.notes[0].lower())

    def test_garmin_fixtures(self):
        with tempfile.TemporaryDirectory() as td:
            raw_root = Path(td) / "raw"
            # UTC epoch ms for 2026-10-14 03:00Z (local 23:00-04:00) -> 2026-10-14 11:00Z (local 07:00)
            t0 = int(dt.datetime(2026, 10, 14, 3, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
            t1 = int(dt.datetime(2026, 10, 14, 11, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
            l0 = int(dt.datetime(2026, 10, 13, 23, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
            l1 = int(dt.datetime(2026, 10, 14, 7, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)

            sleep_payload = {
                "ok": True,
                "data": {
                    "dailySleepDTO": {
                        "sleepStartTimestampGMT": t0,
                        "sleepEndTimestampGMT": t1,
                        "sleepStartTimestampLocal": l0,
                        "sleepEndTimestampLocal": l1,
                        "sleepTimeSeconds": 27000,
                        "deepSleepSeconds": 5400,
                        "lightSleepSeconds": 16200,
                        "remSleepSeconds": 5400,
                        "awakeSleepSeconds": 1800,
                        "sleepScores": {"overall": {"value": 84}},
                        "avgHeartRate": 53,
                        "avgSleepStress": 14,
                        "averageRespirationValue": 14.5,
                    },
                    "restingHeartRate": 50,
                    "avgOvernightHrv": 62,
                    "bodyBatteryChange": 48,
                    "sleepLevels": [
                        {"startGMT": "2026-10-14T03:00:00.0", "endGMT": "2026-10-14T04:30:00.0", "activityLevel": 0.0},
                        {"startGMT": "2026-10-14T04:30:00.0", "endGMT": "2026-10-14T09:00:00.0", "activityLevel": 1.0},
                        {"startGMT": "2026-10-14T09:00:00.0", "endGMT": "2026-10-14T09:30:00.0", "activityLevel": 3.0},
                        {"startGMT": "2026-10-14T09:30:00.0", "endGMT": "2026-10-14T11:00:00.0", "activityLevel": 2.0},
                    ],
                },
            }
            save_garmin_raw(raw_root, "sleep", "2026-10-14", sleep_payload)
            save_garmin_raw(raw_root, "stats", "2026-10-14", {"ok": True, "data": {"totalSteps": 9500, "averageStressLevel": 25}})
            save_garmin_raw(raw_root, "hrv", "2026-10-14", {"ok": True, "data": {"hrvSummary": {"lastNightAvg": 62}}})
            save_garmin_raw(raw_root, "activities", "index", {
                "ok": True,
                "data": [{
                    "activityId": 99,
                    "startTimeLocal": "2026-10-14 07:30:00",
                    "activityType": {"typeKey": "running"},
                    "duration": 2400,
                    "distance": 6437.376,
                    "averageHR": 145,
                    "activityTrainingLoad": 95,
                }],
            })

            res = GarminAdapter().normalize(raw_root)
            self.assertEqual(len(res.daily), 1)
            r = res.daily.iloc[0]
            self.assertEqual(r["score"], 84.0)
            self.assertEqual(r["hrv"], 62.0)
            self.assertEqual(r["day_steps"], 9500.0)
            self.assertAlmostEqual(r["run_miles"], 4.0, places=2)
            self.assertIn("2026-10-14", res.nights_detail)

    def test_health_connect_csv_and_zip(self):
        csv_text = (
            "date,asleep_h,hrv_ms,rhr_bpm,steps,run_miles,run_min,bedtime,waketime\n"
            "2026-10-01,7.5,58,52,8200,4.2,37,22:45,06:30\n"
            "2026-10-02,6.8,51,54,10400,0,0,23:50,06:45\n"
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            csv_path = td_p / "hc.csv"
            csv_path.write_text(csv_text, encoding="utf-8")
            parsed = parse_hc_export(csv_path)
            self.assertEqual(len(parsed["daily"]), 2)
            self.assertEqual(parsed["daily"][0]["hrv"], 58.0)
            self.assertEqual(len(parsed["activities"]), 1)

            # Google Takeout Fit alias test
            fit_csv = td_p / "Daily activity metrics.csv"
            fit_csv.write_text(
                "Date,Step count,Resting heart rate (bpm),Sleep duration (ms)\n"
                "2026-10-03,7100,53,27000000\n",
                encoding="utf-8",
            )
            fit_zip = td_p / "takeout.zip"
            with zipfile.ZipFile(fit_zip, "w") as zf:
                zf.write(fit_csv, arcname="Takeout/Fit/Daily activity metrics.csv")

            raw_root = td_p / "raw"
            adapter = HealthConnectAdapter()
            adapter.pull(raw_root, export_path=fit_zip)
            res = adapter.normalize(raw_root)
            self.assertEqual(len(res.daily), 1)
            self.assertAlmostEqual(res.daily.iloc[0]["asleep_h"], 7.5, places=2)

            # Unsupported binary .db should raise an honest, clear ValueError
            db_zip = td_p / "backup.zip"
            with zipfile.ZipFile(db_zip, "w") as zf:
                zf.writestr("health_connect_export.db", b"SQLite format 3\x00")
            with self.assertRaises(ValueError):
                parse_hc_export(db_zip)


if __name__ == "__main__":
    unittest.main()

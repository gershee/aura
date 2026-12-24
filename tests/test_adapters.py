"""Unit tests for all source adapters (Apple Health, Strava, Garmin, Health Connect)."""
from __future__ import annotations

import datetime as dt
import gzip
import io
import json
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from aura_health.sources import apple_health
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

    def test_apple_health_steps_deduplicates_sources(self):
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<HealthData locale="en_US">
  <Record type="HKQuantityTypeIdentifierStepCount" sourceName="iPhone" value="3000"
          startDate="2026-10-11 08:00:00 -0400" endDate="2026-10-11 12:00:00 -0400"/>
  <Record type="HKQuantityTypeIdentifierStepCount" sourceName="iPhone" value="4000"
          startDate="2026-10-11 13:00:00 -0400" endDate="2026-10-11 19:00:00 -0400"/>
  <Record type="HKQuantityTypeIdentifierStepCount" sourceName="Apple Watch" value="5000"
          startDate="2026-10-11 08:00:00 -0400" endDate="2026-10-11 12:00:00 -0400"/>
  <Record type="HKQuantityTypeIdentifierStepCount" sourceName="Apple Watch" value="4000"
          startDate="2026-10-11 13:00:00 -0400" endDate="2026-10-11 19:00:00 -0400"/>
  <Record type="HKQuantityTypeIdentifierStepCount" sourceName="iPhone" value="4200"
          startDate="2026-10-12 09:00:00 -0400" endDate="2026-10-12 12:00:00 -0400"/>
  <Record type="HKQuantityTypeIdentifierStepCount" sourceName="iPhone" value="2300"
          startDate="2026-10-12 14:00:00 -0400" endDate="2026-10-12 18:00:00 -0400"/>
</HealthData>
"""
        parsed = parse_export_stream(io.BytesIO(xml.encode("utf-8")))
        by_date = {r["date"]: r for r in parsed["daily"]}
        self.assertEqual(by_date["2026-10-11"]["day_steps"], 9000.0)
        self.assertEqual(by_date["2026-10-12"]["day_steps"], 6500.0)

    def test_apple_health_sleep_identical_stages_two_sources(self):
        def _night_records(src: str) -> str:
            return (
                f'  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="{src}"'
                ' value="HKCategoryValueSleepAnalysisAsleepDeep"'
                ' startDate="2026-10-10 23:00:00 -0400" endDate="2026-10-11 00:30:00 -0400"/>\n'
                f'  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="{src}"'
                ' value="HKCategoryValueSleepAnalysisAsleepCore"'
                ' startDate="2026-10-11 00:30:00 -0400" endDate="2026-10-11 02:00:00 -0400"/>\n'
                f'  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="{src}"'
                ' value="HKCategoryValueSleepAnalysisAwake"'
                ' startDate="2026-10-11 02:00:00 -0400" endDate="2026-10-11 02:15:00 -0400"/>\n'
                f'  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="{src}"'
                ' value="HKCategoryValueSleepAnalysisAsleepCore"'
                ' startDate="2026-10-11 02:15:00 -0400" endDate="2026-10-11 04:45:00 -0400"/>\n'
                f'  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="{src}"'
                ' value="HKCategoryValueSleepAnalysisAsleepREM"'
                ' startDate="2026-10-11 04:45:00 -0400" endDate="2026-10-11 06:15:00 -0400"/>\n'
            )

        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n<HealthData locale="en_US">\n'
            + _night_records("Apple Watch")
            + _night_records("AutoSleep")
            + "</HealthData>\n"
        )
        parsed = parse_export_stream(io.BytesIO(xml.encode("utf-8")))
        self.assertEqual(len(parsed["daily"]), 1)
        row = parsed["daily"][0]
        self.assertAlmostEqual(row["asleep_h"], 7.0, places=3)
        self.assertAlmostEqual(row["in_bed_h"], 7.25, places=3)
        self.assertAlmostEqual(row["rem_min"], 90.0, places=1)
        self.assertAlmostEqual(row["deep_min"], 90.0, places=1)
        self.assertAlmostEqual(row["light_min"], 240.0, places=1)
        self.assertAlmostEqual(row["awake_min"], 15.0, places=1)
        self.assertAlmostEqual(row["rem_pct"], round(100.0 * 90.0 / 420.0, 1), places=1)
        self.assertAlmostEqual(row["deep_pct"], round(100.0 * 90.0 / 420.0, 1), places=1)

    def test_apple_health_sleep_only_one_source_has_stages(self):
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<HealthData locale="en_US">
  <!-- Night 1: iPhone has InBed/AsleepUnspecified/Awake only; Watch has stages -->
  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="iPhone"
          value="HKCategoryValueSleepAnalysisInBed"
          startDate="2026-10-10 23:00:00 -0400" endDate="2026-10-11 06:30:00 -0400"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="iPhone"
          value="HKCategoryValueSleepAnalysisAsleepUnspecified"
          startDate="2026-10-10 23:00:00 -0400" endDate="2026-10-11 06:00:00 -0400"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="iPhone"
          value="HKCategoryValueSleepAnalysisAwake"
          startDate="2026-10-11 06:00:00 -0400" endDate="2026-10-11 06:30:00 -0400"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="Apple Watch"
          value="HKCategoryValueSleepAnalysisAsleepDeep"
          startDate="2026-10-10 23:00:00 -0400" endDate="2026-10-11 00:30:00 -0400"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="Apple Watch"
          value="HKCategoryValueSleepAnalysisAsleepCore"
          startDate="2026-10-11 00:30:00 -0400" endDate="2026-10-11 04:30:00 -0400"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="Apple Watch"
          value="HKCategoryValueSleepAnalysisAsleepREM"
          startDate="2026-10-11 04:30:00 -0400" endDate="2026-10-11 06:00:00 -0400"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="Apple Watch"
          value="HKCategoryValueSleepAnalysisAwake"
          startDate="2026-10-11 06:00:00 -0400" endDate="2026-10-11 06:10:00 -0400"/>
  <!-- Night 2: neither source has stages; pick the largest awake total -->
  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="iPhone"
          value="HKCategoryValueSleepAnalysisAsleepUnspecified"
          startDate="2026-10-11 23:00:00 -0400" endDate="2026-10-12 06:00:00 -0400"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="iPhone"
          value="HKCategoryValueSleepAnalysisAwake"
          startDate="2026-10-12 06:00:00 -0400" endDate="2026-10-12 06:25:00 -0400"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="SleepTracker"
          value="HKCategoryValueSleepAnalysisAsleepUnspecified"
          startDate="2026-10-11 23:00:00 -0400" endDate="2026-10-12 06:00:00 -0400"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="SleepTracker"
          value="HKCategoryValueSleepAnalysisAwake"
          startDate="2026-10-12 06:00:00 -0400" endDate="2026-10-12 06:15:00 -0400"/>
</HealthData>
"""
        parsed = parse_export_stream(io.BytesIO(xml.encode("utf-8")))
        by_date = {r["date"]: r for r in parsed["daily"]}

        n1 = by_date["2026-10-11"]
        self.assertAlmostEqual(n1["deep_min"], 90.0, places=1)
        self.assertAlmostEqual(n1["light_min"], 240.0, places=1)
        self.assertAlmostEqual(n1["rem_min"], 90.0, places=1)
        self.assertAlmostEqual(n1["awake_min"], 10.0, places=1)
        self.assertAlmostEqual(n1["asleep_h"], 7.0, places=3)
        self.assertAlmostEqual(n1["in_bed_h"], 7.5, places=3)

        n2 = by_date["2026-10-12"]
        self.assertNotIn("deep_min", n2)
        self.assertNotIn("rem_min", n2)
        self.assertNotIn("light_min", n2)
        self.assertAlmostEqual(n2["awake_min"], 25.0, places=1)
        self.assertAlmostEqual(n2["asleep_h"], 7.0, places=3)

    def test_apple_health_parse_export_stream_clears_root_memory(self):
        hr_rec = (
            b'  <Record type="HKQuantityTypeIdentifierHeartRate" value="72"'
            b' startDate="2026-10-11 08:00:00 -0400" endDate="2026-10-11 08:00:00 -0400"/>\n'
        )
        workout_and_routes = (
            b'  <Workout workoutActivityType="HKWorkoutActivityTypeRunning" duration="45.0" durationUnit="min"'
            b' totalDistance="5.0" totalDistanceUnit="mi"'
            b' startDate="2026-10-11 07:30:00 -0400" endDate="2026-10-11 08:15:00 -0400">\n'
            b'    <WorkoutStatistics type="HKQuantityTypeIdentifierHeartRate" average="152" maximum="171"/>\n'
            b'    <WorkoutRoute startDate="2026-10-11 07:30:00 -0400" endDate="2026-10-11 08:15:00 -0400">\n'
            b'      <FileReference path="/workout-routes/route_nested.gpx"/>\n'
            b'    </WorkoutRoute>\n'
            b'  </Workout>\n'
            b'  <WorkoutRoute startDate="2026-10-12 07:30:00 -0400" endDate="2026-10-12 08:00:00 -0400">\n'
            b'    <FileReference path="/workout-routes/route_top.gpx"/>\n'
            b'  </WorkoutRoute>\n'
        )
        payload = (
            b'<?xml version="1.0" encoding="UTF-8"?>\n<HealthData locale="en_US">\n'
            + hr_rec * 200_000
            + workout_and_routes
            + b"</HealthData>\n"
        )

        real_iterparse = ET.iterparse
        root_elem = None
        max_root_children = 0
        end_root_children = None

        def spy_iterparse(source, events=None, *args, **kwargs):
            nonlocal root_elem, max_root_children, end_root_children
            for event, elem in real_iterparse(source, events=events, *args, **kwargs):
                if elem.tag == "HealthData":
                    root_elem = elem
                    if event == "end":
                        end_root_children = len(elem)
                if root_elem is not None:
                    n_children = len(root_elem)
                    if n_children > max_root_children:
                        max_root_children = n_children
                yield event, elem

        with mock.patch.object(apple_health.ET, "iterparse", side_effect=spy_iterparse):
            parsed = parse_export_stream(io.BytesIO(payload))

        self.assertEqual(end_root_children, 0)
        self.assertLess(max_root_children, 1000)
        self.assertEqual(len(parsed["activities"]), 1)
        self.assertEqual(parsed["activities"][0]["avg_hr"], 152.0)
        self.assertEqual(parsed["activities"][0]["max_hr"], 171.0)
        refs = [wr["file_ref"] for wr in parsed["workout_routes"]]
        self.assertEqual(refs, ["/workout-routes/route_nested.gpx", "/workout-routes/route_top.gpx"])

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

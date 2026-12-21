"""Unit tests for Universe visuals, polyline codec, privacy zones, eras, GPX routes, and report rendering."""
from __future__ import annotations

import datetime as dt
import os
import tempfile
import unittest
import zipfile
from pathlib import Path

from aura_health.cli import main as cli_main
from aura_health.config import AuraConfig, PrivacyConfig, load_config, save_config
from aura_health.geo import (
    apply_privacy_zones,
    decode_polyline,
    encode_polyline,
    haversine_m,
    trim_polyline_ends,
)
from aura_health.modules import run_all_modules
from aura_health.normalize import merge_sources
from aura_health.report import render_report_html
from aura_health.sources.apple_health import parse_export_file
from aura_health.sources.synthetic import generate_synthetic_data
from aura_health.universe import build_universe_payload, detect_eras, render_universe_standalone_html


class TestUniverse(unittest.TestCase):
    def test_polyline_encode_decode_roundtrip(self):
        pts = [(42.35550, -71.07400), (42.35820, -71.06810), (42.36110, -71.06230), (42.35900, -71.05500)]
        enc = encode_polyline(pts, precision=5)
        self.assertTrue(len(enc) > 5)
        dec = decode_polyline(enc, precision=5)
        self.assertEqual(len(dec), len(pts))
        for (la0, ln0), (la1, ln1) in zip(pts, dec):
            self.assertAlmostEqual(la0, la1, places=4)
            self.assertAlmostEqual(ln0, ln1, places=4)

    def test_privacy_zone_trimming_and_home_masking(self):
        # Build a ~2 km straight east-west run starting from a repeated home point (42.35, -71.08)
        home = (42.35000, -71.08000)
        away = (42.36500, -71.06000)
        # ~2.0 km east from home
        pts_home = [(home[0], home[1] + 0.002 * i) for i in range(13)]  # ~0.024 deg lng ~= 1.97 km
        pts_away = [(away[0], away[1] + 0.002 * i) for i in range(13)]
        acts = []
        for k in range(5):
            acts.append({
                "id": f"h{k}",
                "date": f"2026-10-0{k+1}",
                "start": f"2026-10-0{k+1}T07:00:00",
                "type": "running",
                "is_run": True,
                "miles": 1.2,
                "min": 10.0,
                "polyline": encode_polyline(pts_home, 5),
                "start_latlng": list(home),
            })
        acts.append({
            "id": "away1",
            "date": "2026-10-09",
            "start": "2026-10-09T08:00:00",
            "type": "running",
            "is_run": True,
            "miles": 1.2,
            "min": 10.0,
            "polyline": encode_polyline(pts_away, 5),
            "start_latlng": list(away),
        })

        san_on, meta_on = apply_privacy_zones(acts, enabled=True, trim_m=300.0, privacy_radius_m=500.0)
        self.assertTrue(meta_on["enabled"])
        self.assertEqual(meta_on["home_clusters_count"], 1)
        self.assertEqual(meta_on["starts_hidden"], 5)
        # Home starts hidden, away start kept
        for a in san_on[:5]:
            self.assertIsNone(a["start_latlng"])
            for seg in a["route_segments"]:
                for la, ln in decode_polyline(seg, 5):
                    self.assertGreater(haversine_m(la, ln, home[0], home[1]), 490.0)
        self.assertIsNotNone(san_on[-1]["start_latlng"])
        # Away route should still have first/last 300 m trimmed
        away_dec = decode_polyline(san_on[-1]["route_segments"][0], 5)
        self.assertGreaterEqual(haversine_m(away_dec[0][0], away_dec[0][1], pts_away[0][0], pts_away[0][1]), 280.0)
        self.assertGreaterEqual(haversine_m(away_dec[-1][0], away_dec[-1][1], pts_away[-1][0], pts_away[-1][1]), 280.0)

        # Direct trim_polyline_ends short route check
        self.assertEqual(trim_polyline_ends([(42.0, -71.0), (42.001, -71.0)], trim_m=300.0), [])

        # Off switch preserves everything
        san_off, meta_off = apply_privacy_zones(acts, enabled=False)
        self.assertFalse(meta_off["enabled"])
        self.assertEqual(meta_off["starts_hidden"], 0)
        self.assertIsNotNone(san_off[0]["start_latlng"])

    def test_era_detection_on_synthetic_data(self):
        res = generate_synthetic_data(days=120, end_date=dt.date(2026, 11, 15), seed=202601)
        payload = build_universe_payload(res.daily, res.activities)
        eras = payload["eras"]
        self.assertGreaterEqual(len(eras), 3)
        labels = " | ".join(e["name"] for e in eras)
        self.assertIn("Chicago", labels)
        self.assertIn("Seattle", labels)
        self.assertIn("Boston", labels)
        self.assertTrue(payload["flags"]["has_race"])
        self.assertTrue(payload["flags"]["has_body"])

    def test_apple_health_gpx_route_fixture(self):
        xml_body = """<?xml version="1.0" encoding="UTF-8"?>
<HealthData locale="en_US">
  <Workout workoutActivityType="HKWorkoutActivityTypeRunning" duration="32.0" durationUnit="min"
           totalDistance="4.0" totalDistanceUnit="mi"
           startDate="2026-10-12 07:30:00 -0400" endDate="2026-10-12 08:02:00 -0400">
    <WorkoutStatistics type="HKQuantityTypeIdentifierHeartRate" average="150" maximum="168"/>
    <WorkoutRoute startDate="2026-10-12 07:30:00 -0400" endDate="2026-10-12 08:02:00 -0400">
      <FileReference path="/workout-routes/route_2026-10-12.gpx"/>
    </WorkoutRoute>
  </Workout>
</HealthData>"""
        gpx_body = """<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="Test" xmlns="http://www.topografix.com/GPX/1/1">
  <trk><name>Morning Route</name><trkseg>
    <trkpt lat="42.35500" lon="-71.07400"><time>2026-10-12T11:30:05Z</time></trkpt>
    <trkpt lat="42.35750" lon="-71.07000"><time>2026-10-12T11:36:00Z</time></trkpt>
    <trkpt lat="42.36000" lon="-71.06600"><time>2026-10-12T11:42:00Z</time></trkpt>
    <trkpt lat="42.36200" lon="-71.06100"><time>2026-10-12T11:50:00Z</time></trkpt>
  </trkseg></trk>
</gpx>"""
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "export.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("apple_health_export/export.xml", xml_body)
                zf.writestr("apple_health_export/workout-routes/route_2026-10-12.gpx", gpx_body)
            parsed = parse_export_file(zpath)
            self.assertEqual(len(parsed["activities"]), 1)
            act = parsed["activities"][0]
            self.assertIn("polyline", act)
            self.assertTrue(len(decode_polyline(act["polyline"], 5)) >= 2)
            self.assertEqual(act["start_latlng"], [42.355, -71.074])

    def test_report_renders_with_and_without_gps(self):
        res = generate_synthetic_data(days=90, end_date=dt.date(2026, 11, 15), seed=7)
        df, det, acts = merge_sources([res])
        findings, ctx, skipped = run_all_modules(df, det, acts)

        html_with_gps = render_report_html(df, findings, ctx, skipped=skipped, activities=acts)
        self.assertIn("window.__AURA_UNIVERSE__", html_with_gps)
        self.assertIn('id="globe-canvas"', html_with_gps)
        self.assertIn('id="map-canvas"', html_with_gps)
        self.assertIn('id="replay-canvas"', html_with_gps)
        self.assertIn('id="open-live-wrap"', html_with_gps)
        self.assertIn('id="open-title-wrap"', html_with_gps)
        self.assertIn('id="open-skip"', html_with_gps)
        self.assertIn('id="u-dot-nav"', html_with_gps)
        self.assertIn('id="u-progress-bar"', html_with_gps)
        self.assertIn("prefers-reduced-motion", html_with_gps)
        self.assertIn("window.__globeCtrl", html_with_gps)
        self.assertIn("Privacy zones ON", html_with_gps)
        self.assertNotIn("https://", html_with_gps)
        self.assertNotIn("http://", html_with_gps)

        # Strip GPS fields to verify graceful non-GPS fallback
        acts_no_gps = [
            {k: v for k, v in a.items() if k not in ("polyline", "start_latlng", "track_stream")}
            for a in acts[:20]
        ]
        html_no_gps = render_report_html(df, findings, ctx, skipped=skipped, activities=acts_no_gps)
        self.assertIn("Aura Health Report", html_no_gps)
        self.assertIn('"has_gps":false', html_no_gps)

        # Completely without activities
        html_empty_acts = render_report_html(df, findings, ctx, skipped=skipped, activities=None)
        self.assertIn("Aura Health Report", html_empty_acts)
        self.assertNotIn("window.__AURA_UNIVERSE__", html_empty_acts)

        # Standalone empty universe
        uni_empty = render_universe_standalone_html(df, [])
        self.assertIn("No activities found yet", uni_empty)

    def test_privacy_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_p = Path(td) / "config.toml"
            cfg = AuraConfig(privacy=PrivacyConfig(enabled=False, trim_m=150.0, privacy_radius_m=800.0))
            save_config(cfg, cfg_p)
            loaded = load_config(cfg_p)
            self.assertFalse(loaded.privacy.enabled)
            self.assertEqual(loaded.privacy.trim_m, 150.0)
            self.assertEqual(loaded.privacy.privacy_radius_m, 800.0)

    def test_cli_universe_subcommand(self):
        with tempfile.TemporaryDirectory() as td:
            old_env = {k: os.environ.get(k) for k in ("HOME", "AURA_HOME", "AURA_CONFIG_DIR", "AURA_CREDENTIAL_BACKEND")}
            try:
                os.environ["HOME"] = td
                os.environ["AURA_HOME"] = str(Path(td) / ".aura")
                os.environ["AURA_CONFIG_DIR"] = str(Path(td) / ".config" / "aura")
                os.environ["AURA_CREDENTIAL_BACKEND"] = "file"
                out_html = Path(td) / "uni.html"
                rc = cli_main(["universe", "--demo", "--no-open", "--out", str(out_html)])
                self.assertEqual(rc, 0)
                self.assertTrue(out_html.exists())
                txt = out_html.read_text(encoding="utf-8")
                self.assertIn("Aura Universe", txt)
                self.assertIn("Charles River Marathon", txt)
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()

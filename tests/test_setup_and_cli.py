"""Unit tests for non-interactive setup, CLI `aura demo`, and localhost `aura serve`."""
from __future__ import annotations

import datetime as dt
import json
import os
import stat
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from aura_health.cli import main as cli_main
from aura_health.config import AuraConfig, LLMConfig, load_config
from aura_health.credentials import CredentialStore
from aura_health.modules import run_all_modules
from aura_health.normalize import merge_sources
from aura_health.server import create_server, render_hub_html
from aura_health.sources.synthetic import generate_synthetic_data
from tests.test_llm_and_ask import _FakeLLMServer


class TestSetupAndCLI(unittest.TestCase):
    def test_noninteractive_setup_and_demo(self):
        with tempfile.TemporaryDirectory() as td:
            old_env = {k: os.environ.get(k) for k in ("HOME", "AURA_HOME", "AURA_CONFIG_DIR", "AURA_CREDENTIAL_BACKEND")}
            try:
                os.environ["HOME"] = td
                os.environ["AURA_HOME"] = str(Path(td) / ".aura")
                os.environ["AURA_CONFIG_DIR"] = str(Path(td) / ".config" / "aura")
                os.environ["AURA_CREDENTIAL_BACKEND"] = "file"

                rc = cli_main([
                    "setup", "--non-interactive", "--no-verify",
                    "--llm", "gemini", "--llm-key", "AIzaDummySecretKeyForTest1234",
                    "--source", "demo",
                ])
                self.assertEqual(rc, 0)

                cfg = load_config()
                self.assertEqual(cfg.llm.provider, "gemini")
                self.assertEqual(cfg.sources.enabled, ["demo"])

                cred_file = Path(td) / ".config" / "aura" / "credentials.json"
                self.assertTrue(cred_file.exists())
                mode = stat.S_IMODE(cred_file.stat().st_mode)
                self.assertEqual(mode, 0o600)

                out_dir = Path(td) / "demo_out"
                rc_demo = cli_main(["demo", "--days", "120", "--no-open", "--out", str(out_dir)])
                self.assertEqual(rc_demo, 0)

                html_file = out_dir / "aura-demo-report.html"
                md_file = out_dir / "FINDINGS-demo.md"
                self.assertTrue(html_file.exists())
                self.assertTrue(md_file.exists())
                html_txt = html_file.read_text(encoding="utf-8")
                self.assertIn("Aura", html_txt)
                self.assertIn("Not a medical device", html_txt.replace("not a medical device", "Not a medical device"))
                self.assertNotIn(">nan<", html_txt.lower())
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_serve_endpoints_localhost(self):
        res = generate_synthetic_data(days=90, end_date=dt.date(2026, 11, 15), seed=123)
        df, det, acts = merge_sources([res])
        findings, ctx, skipped = run_all_modules(df, det, acts)

        with _FakeLLMServer() as llm_srv, tempfile.TemporaryDirectory() as td:
            creds = CredentialStore(path=Path(td) / "creds.json", force_file=True)
            creds.set("llm_openai_key", "sk-test-serve")
            cfg = AuraConfig(llm=LLMConfig(provider="openai", model="gpt-test", base_url=llm_srv.base_url))

            srv = create_server(cfg, creds, df, findings, ctx, skipped, acts, sources_used=["demo"], port=0)
            host, port = srv.server_address
            self.assertEqual(host, "127.0.0.1")
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(f"http://127.0.0.1:{port}/api/health") as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(health["ok"])
                    self.assertEqual(health["data_rows"], 90)
                    self.assertTrue(health["llm_configured"])

                with opener.open(f"http://127.0.0.1:{port}/") as resp:
                    page = resp.read().decode("utf-8")
                    self.assertIn("Explore", page)
                    self.assertIn("Globe &amp; Story", page)
                    self.assertIn("Maps &amp; Replay", page)
                    self.assertIn("Crunch", page)
                    self.assertIn("Data &amp; refresh", page)
                    self.assertNotIn("http://", page)
                    self.assertNotIn("https://", page)

                with opener.open(f"http://127.0.0.1:{port}/report") as resp:
                    rep_page = resp.read().decode("utf-8")
                    self.assertIn("Aura Health Report", rep_page)
                    self.assertNotIn("http://", rep_page)
                    self.assertNotIn("https://", rep_page)

                with opener.open(f"http://127.0.0.1:{port}/universe") as resp:
                    uni_page = resp.read().decode("utf-8")
                    self.assertIn("Aura Universe", uni_page)
                    self.assertNotIn("http://", uni_page)
                    self.assertNotIn("https://", uni_page)

                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/ask",
                    data=json.dumps({"mode": "recent"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req) as resp:
                    ans = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(ans["ok"])
                    self.assertIn("OpenAI fake reply", ans["answer"])

                crunch_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/ask",
                    data=json.dumps({"mode": "crunch", "preset": "7d", "metrics": ["sleep", "heart"]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(crunch_req) as resp:
                    c_ans = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(c_ans["ok"])
                    self.assertEqual(c_ans["mode"], "crunch")
                    self.assertEqual(c_ans["metrics"], ["sleep", "heart"])

                with opener.open(f"http://127.0.0.1:{port}/api/ask/history") as resp:
                    hist = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(hist["ok"])
                    self.assertGreaterEqual(len(hist["items"]), 2)

                ref_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/refresh",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(ref_req) as resp:
                    ref = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(ref["ok"])
                    self.assertEqual(ref["data_rows"], 90)

                bad_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/ask",
                    data=json.dumps({"mode": "bad_mode"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                    opener.open(bad_req)
                self.assertEqual(ctx_err.exception.code, 400)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_hub_offline_state_llm_none(self):
        res = generate_synthetic_data(days=60, end_date=dt.date(2026, 11, 15), seed=42)
        df, det, acts = merge_sources([res])
        _findings, ctx, _skipped = run_all_modules(df, det, acts)
        cfg = AuraConfig(llm=LLMConfig(provider="none"))
        hub = render_hub_html(cfg, df, ctx, activities=acts, sources_used=["demo"])
        self.assertIn("aura setup", hub)
        self.assertIn("aura-offline-banner", hub)
        self.assertIn("Offline", hub)
        self.assertNotIn("http://", hub)
        self.assertNotIn("https://", hub)
        self.assertNotIn("NaN", hub)
        self.assertNotIn("undefined", hub)
        # Ensure clean offline /api/ask response without HTTP error
        with tempfile.TemporaryDirectory() as td:
            creds = CredentialStore(path=Path(td) / "creds.json", force_file=True)
            srv = create_server(cfg, creds, df, _findings, ctx, _skipped, acts, sources_used=["demo"], port=0)
            _host, port = srv.server_address
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/ask",
                    data=json.dumps({"mode": "recent"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertFalse(payload["ok"])
                    self.assertTrue(payload["offline"])
                    self.assertIn("aura setup", payload["error"])
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()

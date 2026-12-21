"""Unit tests for LLM HTTP client (fake local server), fact pack, and Ask Aura."""
from __future__ import annotations

import datetime as dt
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from aura_health.ask import ask_aura, sanitize_answer
from aura_health.config import AuraConfig, LLMConfig
from aura_health.credentials import CredentialStore
from aura_health.factpack import build_fact_pack
from aura_health.llm import LLMError, complete, verify_connection
from aura_health.normalize import merge_sources
from aura_health.sources.synthetic import generate_synthetic_data


class _FakeLLMServer:
    def __init__(self):
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.requests.append({
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                })
                if self.path == "/v1/messages":
                    resp = {"content": [{"type": "text", "text": "Anthropic fake reply: HRV averaged 58 ms."}]}
                elif self.path.startswith("/v1beta/models/") and self.path.endswith(":generateContent"):
                    resp = {"candidates": [{"content": {"parts": [{"text": "Gemini fake reply: OK"}]}}]}
                elif self.path == "/chat/completions":
                    resp = {"choices": [{"message": {"content": "OpenAI fake reply: looks steady."}}]}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, fmt, *args):
                return

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()


class TestLLMAndAsk(unittest.TestCase):
    def test_llm_providers_against_fake_server(self):
        with _FakeLLMServer() as srv:
            # Anthropic
            out_a = complete(
                LLMConfig(provider="anthropic", model="claude-test", base_url=srv.base_url),
                "sk-ant-test-key",
                "sys",
                "hi",
            )
            self.assertIn("Anthropic fake reply", out_a)
            self.assertEqual(srv.requests[-1]["headers"]["x-api-key"], "sk-ant-test-key")

            # Gemini (header auth, NOT query param)
            out_g = complete(
                LLMConfig(provider="gemini", model="gemini-test", base_url=srv.base_url),
                "AIzaFakeTestKey123",
                "sys",
                "hi",
            )
            self.assertIn("Gemini fake reply", out_g)
            self.assertEqual(srv.requests[-1]["headers"]["x-goog-api-key"], "AIzaFakeTestKey123")
            self.assertNotIn("key=", srv.requests[-1]["path"])

            # OpenAI-compatible
            ok, msg = verify_connection(
                LLMConfig(provider="openai", model="gpt-test", base_url=srv.base_url),
                "sk-openai-test",
            )
            self.assertTrue(ok)
            self.assertIn("Connected", msg)
            self.assertEqual(srv.requests[-1]["headers"]["authorization"], "Bearer sk-openai-test")

        with self.assertRaises(LLMError):
            complete(LLMConfig(provider="none"), None, "sys", "hi")

    def test_fact_pack_and_ask_aura(self):
        res = generate_synthetic_data(days=90, end_date=dt.date(2026, 11, 15), seed=99)
        df, _det, acts = merge_sources([res])

        pack_recent = build_fact_pack(df, acts, mode="recent")
        self.assertLessEqual(len(pack_recent["markdown"].encode("utf-8")), 60_000)
        self.assertEqual(pack_recent["n_rows"], 7)
        # Ensure human-readable labels and no internal column names
        self.assertIn("Overnight HRV (ms)", pack_recent["markdown"])
        self.assertNotIn("day_bb_wake", pack_recent["markdown"])
        self.assertNotIn("bed_h18", pack_recent["markdown"])

        pack_range = build_fact_pack(df, acts, mode="range", date_from="2026-10-01", date_to="2026-10-15")
        self.assertEqual(pack_range["n_rows"], 15)

        pack_crunch_24h = build_fact_pack(df, acts, mode="crunch", preset="24h", metrics=["sleep", "heart"])
        self.assertEqual(pack_crunch_24h["n_rows"], 2)
        self.assertEqual(pack_crunch_24h["metrics"], ["sleep", "heart"])
        self.assertIn("Selected data types: Sleep, Heart & HRV", pack_crunch_24h["markdown"])
        self.assertNotIn("## Activities (", pack_crunch_24h["markdown"])

        pack_crunch_30d = build_fact_pack(df, acts, mode="crunch", preset="30d", metrics=["activities", "steps"])
        self.assertEqual(pack_crunch_30d["n_rows"], 30)
        self.assertNotIn("## Best & Worst Nights", pack_crunch_30d["markdown"])

        pack_crunch_custom = build_fact_pack(
            df, acts, mode="crunch", preset="custom",
            date_from="2026-10-01", date_to="2026-10-10", metrics=["recovery"],
        )
        self.assertEqual(pack_crunch_custom["n_rows"], 10)

        with self.assertRaises(ValueError):
            build_fact_pack(df, acts, mode="crunch", preset="7d", metrics=[])
        with self.assertRaises(ValueError):
            build_fact_pack(df, acts, mode="crunch", preset="bogus", metrics=["sleep"])

        with self.assertRaises(ValueError):
            build_fact_pack(df, acts, mode="range", date_from="2026-10-15", date_to="2026-10-01")
        with self.assertRaises(ValueError):
            build_fact_pack(df, acts, mode="range", date_from="2020-01-01", date_to="2026-10-01")

        self.assertEqual(sanitize_answer("\x1b[31mHello\x1b[0m\x07 world"), "Hello world")

        with _FakeLLMServer() as srv:
            import tempfile
            from pathlib import Path
            with tempfile.TemporaryDirectory() as td:
                creds = CredentialStore(path=Path(td) / "creds.json", force_file=True)
                creds.set("llm_openai_key", "sk-test-12345")
                cfg = AuraConfig(llm=LLMConfig(provider="openai", model="gpt-test", base_url=srv.base_url))
                ans = ask_aura(cfg, creds, df, acts, [], question="How was my HRV last week?", mode="ask")
                self.assertIn("OpenAI fake reply", ans["answer"])
                self.assertEqual(ans["n_rows"], 7)


if __name__ == "__main__":
    unittest.main()

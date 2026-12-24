"""Garmin sign-in against both token APIs: garminconnect 0.2 (garth) and 0.3 (its own client)."""
from __future__ import annotations

import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from aura_health.sources.garmin import _resume_garmin, login_garmin


def _fake_garminconnect(attr: str, filename: str) -> types.ModuleType:
    class Tokens:
        def dump(self, path: str) -> None:
            (Path(path) / filename).write_text("{}")

    class Garmin:
        def __init__(self, email=None, password=None, prompt_mfa=None):
            setattr(self, attr, Tokens())
            self.logins: list = []

        def login(self, tokenstore=None):
            self.logins.append(tokenstore)

    module = types.ModuleType("garminconnect")
    module.Garmin = Garmin  # type: ignore[attr-defined]
    return module


class GarminLoginTest(unittest.TestCase):
    def test_sign_in_then_resume(self):
        for attr, filename in (("garth", "oauth1_token.json"), ("client", "garmin_tokens.json")):
            with self.subTest(api=attr), tempfile.TemporaryDirectory() as tmp:
                token_dir = Path(tmp) / "garmin"
                fake = _fake_garminconnect(attr, filename)
                with mock.patch.dict(sys.modules, {"garminconnect": fake}):
                    with self.assertRaisesRegex(RuntimeError, "aura setup"):
                        _resume_garmin(token_dir)
                    login_garmin("a@example.com", "pw", token_dir)
                    mode = stat.S_IMODE((token_dir / filename).stat().st_mode)
                    self.assertEqual(mode, 0o600)
                    self.assertEqual(_resume_garmin(token_dir).logins, [str(token_dir)])


if __name__ == "__main__":
    unittest.main()

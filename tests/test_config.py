"""Tests for aura.config: env overrides, timezone offset derivation, .env parsing, and lazy dirs."""
from __future__ import annotations

import os
from pathlib import Path

from aura import config


def test_env_overrides_and_lazy_dirs(tmp_path, monkeypatch):
    home = tmp_path / "aura_home"
    monkeypatch.setenv("AURA_HOME", str(home))
    monkeypatch.setenv("AURA_TZ", "America/Chicago")
    monkeypatch.setenv("AURA_LAT", "41.88")
    monkeypatch.setenv("AURA_LON", "-87.63")
    monkeypatch.setenv("AURA_BOOT_N", "150")

    config.reload(dotenv_path=tmp_path / "missing.env")

    assert config.HOME == home
    assert config.RAW == home / "raw"
    assert config.DATA == home / "data"
    assert config.OUT == home / "out"
    assert config.LOGS == home / "logs"
    assert config.WORK == home / "work"
    assert config.TZ_NAME == "America/Chicago"
    assert config.TZ_UNSET is False
    assert config.HOME_OFFSET_HOURS == {-6.0, -5.0}
    assert config.LAT == 41.88
    assert config.LON == -87.63
    assert config.BOOT_N == 150

    # Directories must NOT be created lazily at reload/import time
    assert not home.exists()

    config.ensure_dirs()
    for d in (config.RAW, config.DATA, config.OUT, config.LOGS, config.WORK):
        assert d.is_dir()
        assert (d.stat().st_mode & 0o777) == 0o700


def test_timezone_offset_derivation(tmp_path, monkeypatch):
    monkeypatch.delenv("AURA_TZ", raising=False)
    config.reload(dotenv_path=tmp_path / "missing.env")
    assert config.TZ_NAME == "UTC"
    assert config.TZ_UNSET is True
    assert config.HOME_OFFSET_HOURS == {0.0}

    monkeypatch.setenv("AURA_TZ", "Asia/Kolkata")
    config.reload(dotenv_path=tmp_path / "missing.env")
    assert config.HOME_OFFSET_HOURS == {5.5}

    monkeypatch.setenv("AURA_TZ", "Europe/London")
    config.reload(dotenv_path=tmp_path / "missing.env")
    assert config.HOME_OFFSET_HOURS == {0.0, 1.0}


def test_dotenv_parsing_and_env_precedence(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment line\n"
        "AURA_HOME=" + str(tmp_path / "from_dotenv") + "\n"
        "export AURA_TZ='America/Denver'\n"
        "AURA_LAT=39.74 # inline comment\n"
        "AURA_LON=-104.99\n"
        "AURA_BOOT_N=250\n",
        encoding="utf-8",
    )
    # Real env variable must win over .env
    monkeypatch.setenv("AURA_TZ", "America/Los_Angeles")
    monkeypatch.delenv("AURA_HOME", raising=False)
    monkeypatch.delenv("AURA_LAT", raising=False)
    monkeypatch.delenv("AURA_LON", raising=False)
    monkeypatch.delenv("AURA_BOOT_N", raising=False)

    config.reload(dotenv_path=env_file)

    assert config.HOME == tmp_path / "from_dotenv"
    assert config.TZ_NAME == "America/Los_Angeles"
    assert config.HOME_OFFSET_HOURS == {-8.0, -7.0}
    assert config.LAT == 39.74
    assert config.LON == -104.99
    assert config.BOOT_N == 250

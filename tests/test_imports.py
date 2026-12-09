"""Smoke tests importing every module under aura and checking CLI entrypoints."""
from __future__ import annotations

import importlib
import pkgutil
import subprocess
import sys

import aura
from aura import cli


def test_import_all_aura_modules():
    imported = []
    for modinfo in pkgutil.walk_packages(aura.__path__, prefix=aura.__name__ + "."):
        if modinfo.name.endswith(".__main__"):
            continue
        mod = importlib.import_module(modinfo.name)
        assert mod is not None
        imported.append(modinfo.name)
    assert "aura.cli" in imported
    assert "aura.config" in imported
    assert "aura.ics" in imported
    assert "aura.sick_check" in imported
    assert "aura.modules.training" in imported
    assert len(imported) >= 20


def test_cli_version_and_demo_missing(capsys):
    res = subprocess.run(
        [sys.executable, "-m", "aura", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert aura.__version__ in res.stdout

    # Demo module is added in Job B; when missing, `aura run --demo` exits 2 with a clear message
    try:
        importlib.import_module("aura.demo")
        has_demo = True
    except ImportError:
        has_demo = False
    if not has_demo:
        rc = cli.main(["run", "--demo"])
        assert rc == 2
        captured = capsys.readouterr()
        assert "demo data generator not installed" in captured.err

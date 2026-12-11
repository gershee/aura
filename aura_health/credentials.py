"""Credential storage (OS keychain when available, mode-0600 JSON fallback)."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .config import credentials_path, ensure_private_dir

SERVICE_NAME = "aura-health"

_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"AIza[A-Za-z0-9_\-]{10,}"),
    re.compile(r"ghp_[A-Za-z0-9]{10,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
)


def redact_secrets(text: str) -> str:
    """Strip common API key / bearer token patterns from error messages."""
    out = text
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


class CredentialStore:
    """Stores secrets in the OS keychain via `keyring` if usable, else ~/.config/aura/credentials.json (0600)."""

    def __init__(self, path: Path | None = None, force_file: bool | None = None):
        self.path = path or credentials_path()
        if force_file is None:
            force_file = os.environ.get("AURA_CREDENTIAL_BACKEND", "").lower() == "file"
        self._keyring = None if force_file else self._probe_keyring()

    @staticmethod
    def _probe_keyring():
        try:
            import keyring  # type: ignore[import-not-found]
            from keyring.errors import NoKeyringError  # type: ignore[import-not-found]
        except Exception:
            return None
        try:
            bk = keyring.get_keyring()
            if bk is None:
                return None
            name = type(bk).__name__.lower()
            if "fail" in name or "null" in name:
                return None
            # Quick non-destructive read check
            try:
                keyring.get_password(SERVICE_NAME, "__probe__")
            except NoKeyringError:
                return None
            except Exception:
                return None
            return keyring
        except Exception:
            return None

    def backend_name(self) -> str:
        return "keyring" if self._keyring is not None else "file"

    def _read_file(self) -> dict[str, str]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_file(self, data: dict[str, str]) -> None:
        ensure_private_dir(self.path.parent)
        self.path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def get(self, key: str) -> str | None:
        if self._keyring is not None:
            try:
                val = self._keyring.get_password(SERVICE_NAME, key)
                if val is not None:
                    return val
            except Exception:
                pass
        return self._read_file().get(key)

    def set(self, key: str, value: str) -> None:
        if self._keyring is not None:
            try:
                self._keyring.set_password(SERVICE_NAME, key, value)
                return
            except Exception:
                pass
        data = self._read_file()
        data[key] = value
        self._write_file(data)

    def delete(self, key: str) -> None:
        if self._keyring is not None:
            try:
                self._keyring.delete_password(SERVICE_NAME, key)
            except Exception:
                pass
        data = self._read_file()
        if key in data:
            del data[key]
            self._write_file(data)

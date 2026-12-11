"""Configuration paths and TOML persistence for Aura."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]


def _home_path() -> Path:
    return Path(os.environ.get("HOME") or Path.home()).expanduser()


def aura_home() -> Path:
    override = os.environ.get("AURA_HOME")
    return Path(override).expanduser() if override else _home_path() / ".aura"


def config_dir() -> Path:
    override = os.environ.get("AURA_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg).expanduser() / "aura"
    return _home_path() / ".config" / "aura"


def config_path() -> Path:
    return config_dir() / "config.toml"


def credentials_path() -> Path:
    return config_dir() / "credentials.json"


def raw_dir(base: Path | None = None) -> Path:
    return (base or aura_home()) / "raw"


def data_dir(base: Path | None = None) -> Path:
    return (base or aura_home()) / "data"


def out_dir(base: Path | None = None) -> Path:
    return (base or aura_home()) / "out"


def demo_dir() -> Path:
    return aura_home() / "demo"


def ensure_private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


DEFAULT_LLM_MODELS = {
    "anthropic": "claude-sonnet-4-5",
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "none": "",
}

DEFAULT_BASE_URLS = {
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com",
    "openai": "https://api.openai.com/v1",
    "none": "",
}


@dataclass
class LLMConfig:
    provider: str = "none"  # "none" | "anthropic" | "gemini" | "openai"
    model: str = ""
    base_url: str = ""


@dataclass
class SourceConfig:
    enabled: list[str] = field(default_factory=list)
    garmin_email: str = ""
    strava_client_id: str = ""
    apple_health_path: str = ""
    health_connect_path: str = ""
    home_tz_offset: float | None = None


@dataclass
class PrivacyConfig:
    enabled: bool = True
    trim_m: float = 300.0
    privacy_radius_m: float = 500.0


@dataclass
class ContextConfig:
    lat: float | None = None
    lon: float | None = None
    tz_name: str = ""
    calendar_ics: list[str] = field(default_factory=list)


@dataclass
class AuraConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    sources: SourceConfig = field(default_factory=SourceConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    context: ContextConfig = field(default_factory=ContextConfig)


def _parse_toml_fallback(text: str) -> dict[str, Any]:
    """Minimal TOML reader for Python 3.10 when tomllib is unavailable."""
    out: dict[str, Any] = {}
    section: dict[str, Any] = out
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1].strip()
            section = out.setdefault(name, {})
            continue
        if "=" not in line:
            continue
        k, v = [p.strip() for p in line.split("=", 1)]
        if v.startswith('"') and v.endswith('"'):
            section[k] = bytes(v[1:-1], "utf-8").decode("unicode_escape")
        elif v.startswith("[") and v.endswith("]"):
            inner = v[1:-1].strip()
            if not inner:
                section[k] = []
            else:
                items = []
                for part in inner.split(","):
                    p = part.strip()
                    if (p.startswith('"') and p.endswith('"')) or (p.startswith("'") and p.endswith("'")):
                        items.append(p[1:-1])
                    else:
                        items.append(p)
                section[k] = items
        elif v.lower() in ("true", "false"):
            section[k] = v.lower() == "true"
        else:
            try:
                section[k] = int(v) if "." not in v else float(v)
            except ValueError:
                section[k] = v
    return out


def load_config(path: Path | None = None) -> AuraConfig:
    p = path or config_path()
    if not p.exists():
        return AuraConfig()
    raw_text = p.read_text(encoding="utf-8")
    if tomllib is not None:
        data = tomllib.loads(raw_text)
    else:  # pragma: no cover
        data = _parse_toml_fallback(raw_text)

    llm_raw = data.get("llm") or {}
    src_raw = data.get("sources") or {}
    priv_raw = data.get("privacy") or {}
    ctx_raw = data.get("context") or {}

    def _opt_float(val: Any) -> float | None:
        try:
            return float(val) if val is not None and val != "" else None
        except (TypeError, ValueError):
            return None

    tz_offset = _opt_float(src_raw.get("home_tz_offset"))

    def _priv_float(key: str, default: float) -> float:
        try:
            v = priv_raw.get(key)
            return float(v) if v is not None and v != "" else default
        except (TypeError, ValueError):
            return default

    priv_enabled_raw = priv_raw.get("enabled", True)
    if isinstance(priv_enabled_raw, str):
        priv_enabled = priv_enabled_raw.strip().lower() not in ("false", "0", "no", "off")
    else:
        priv_enabled = bool(priv_enabled_raw)

    return AuraConfig(
        llm=LLMConfig(
            provider=str(llm_raw.get("provider", "none") or "none").lower(),
            model=str(llm_raw.get("model", "") or ""),
            base_url=str(llm_raw.get("base_url", "") or ""),
        ),
        sources=SourceConfig(
            enabled=[str(s) for s in (src_raw.get("enabled") or []) if str(s).strip()],
            garmin_email=str(src_raw.get("garmin_email", "") or ""),
            strava_client_id=str(src_raw.get("strava_client_id", "") or ""),
            apple_health_path=str(src_raw.get("apple_health_path", "") or ""),
            health_connect_path=str(src_raw.get("health_connect_path", "") or ""),
            home_tz_offset=tz_offset,
        ),
        privacy=PrivacyConfig(
            enabled=priv_enabled,
            trim_m=max(0.0, _priv_float("trim_m", 300.0)),
            privacy_radius_m=max(0.0, _priv_float("privacy_radius_m", 500.0)),
        ),
        context=ContextConfig(
            lat=_opt_float(ctx_raw.get("lat")),
            lon=_opt_float(ctx_raw.get("lon")),
            tz_name=str(ctx_raw.get("tz_name", "") or ""),
            calendar_ics=[str(s) for s in (ctx_raw.get("calendar_ics") or []) if str(s).strip()],
        ),
    )


def _toml_str(s: str) -> str:
    escaped = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def save_config(cfg: AuraConfig, path: Path | None = None) -> Path:
    p = path or config_path()
    ensure_private_dir(p.parent)
    enabled_items = ", ".join(_toml_str(s) for s in cfg.sources.enabled)
    lines = [
        "# Aura configuration (generated by aura setup)",
        "",
        "[llm]",
        f"provider = {_toml_str(cfg.llm.provider)}",
        f"model = {_toml_str(cfg.llm.model)}",
        f"base_url = {_toml_str(cfg.llm.base_url)}",
        "",
        "[sources]",
        f"enabled = [{enabled_items}]",
        f"garmin_email = {_toml_str(cfg.sources.garmin_email)}",
        f"strava_client_id = {_toml_str(cfg.sources.strava_client_id)}",
        f"apple_health_path = {_toml_str(cfg.sources.apple_health_path)}",
        f"health_connect_path = {_toml_str(cfg.sources.health_connect_path)}",
    ]
    if cfg.sources.home_tz_offset is not None:
        lines.append(f"home_tz_offset = {cfg.sources.home_tz_offset}")
    lines.extend([
        "",
        "[privacy]",
        f"enabled = {'true' if cfg.privacy.enabled else 'false'}",
        f"trim_m = {cfg.privacy.trim_m:g}",
        f"privacy_radius_m = {cfg.privacy.privacy_radius_m:g}",
    ])
    if cfg.context.lat is not None or cfg.context.lon is not None or cfg.context.tz_name or cfg.context.calendar_ics:
        cal_items = ", ".join(_toml_str(s) for s in cfg.context.calendar_ics)
        lines.extend([
            "",
            "[context]",
            f"tz_name = {_toml_str(cfg.context.tz_name)}",
            f"calendar_ics = [{cal_items}]",
        ])
        if cfg.context.lat is not None:
            lines.append(f"lat = {cfg.context.lat}")
        if cfg.context.lon is not None:
            lines.append(f"lon = {cfg.context.lon}")
    lines.append("")
    p.write_text("\n".join(lines), encoding="utf-8")
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass
    return p

"""Interactive and non-interactive setup wizard for Aura."""
from __future__ import annotations

import getpass
import os
from pathlib import Path
from typing import Any, Callable

from .config import (
    DEFAULT_BASE_URLS,
    DEFAULT_LLM_MODELS,
    AuraConfig,
    LLMConfig,
    SourceConfig,
    aura_home,
    config_path,
    load_config,
    save_config,
)
from .credentials import CredentialStore
from .llm import verify_connection
from .sources.garmin import login_garmin
from .sources.strava import run_local_oauth

SOURCE_HELP = [
    (
        "1",
        "garmin",
        "Garmin Connect",
        "Best overall: sleep, HRV, resting HR, stress, Body Battery, steps, and activities. (Uses an unofficial community API; supports MFA.)",
    ),
    (
        "2",
        "strava",
        "Strava API",
        "Activities + heart-rate streams ONLY. Sleep and overnight HRV insights require another source.",
    ),
    (
        "3",
        "apple_health",
        "Apple Health export",
        "Import export.zip / export.xml from the iPhone Health app (sleep stages, HRV SDNN, resting HR, steps, workouts).",
    ),
    (
        "4",
        "health_connect",
        "Android Health Connect / Google Fit",
        "Import a CSV or Takeout ZIP export (no cloud API exists for Health Connect).",
    ),
    (
        "5",
        "demo",
        "Demo mode (synthetic data)",
        "Explore the full report and Ask Aura with synthetic sample data — no accounts needed.",
    ),
]


def _prompt(msg: str, default: str = "", input_fn: Callable[[str], str] = input) -> str:
    suffix = f" [{default}]" if default else ""
    val = input_fn(f"{msg}{suffix}: ").strip()
    return val if val else default


def _prompt_secret(msg: str) -> str:
    try:
        return getpass.getpass(f"{msg}: ").strip()
    except Exception:
        return input(f"{msg}: ").strip()


def run_setup(
    non_interactive: bool = False,
    llm_provider: str | None = None,
    llm_key: str | None = None,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    sources: list[str] | None = None,
    garmin_email: str | None = None,
    strava_client_id: str | None = None,
    import_path: str | None = None,
    home_tz_offset: float | None = None,
    no_verify: bool = False,
    creds: CredentialStore | None = None,
    cfg_path: Path | None = None,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = _prompt_secret,
    print_fn: Callable[[str], None] = print,
) -> AuraConfig:
    """Configure LLM provider, credentials, and health data sources."""
    store = creds or CredentialStore()
    existing = load_config(cfg_path)

    # Environment fallbacks for non-interactive automation
    env_provider = os.environ.get("AURA_LLM_PROVIDER")
    env_key = os.environ.get("AURA_LLM_KEY")
    env_model = os.environ.get("AURA_LLM_MODEL")
    env_base = os.environ.get("AURA_LLM_BASE_URL")
    env_sources = os.environ.get("AURA_SOURCES")
    env_import = os.environ.get("AURA_IMPORT_PATH")

    if non_interactive:
        prov = (llm_provider or env_provider or existing.llm.provider or "none").strip().lower()
        if prov not in ("none", "anthropic", "gemini", "openai"):
            raise ValueError(f"Unsupported LLM provider: {prov!r}")
        model = llm_model or env_model or DEFAULT_LLM_MODELS.get(prov, "")
        base_url = llm_base_url or env_base or DEFAULT_BASE_URLS.get(prov, "")
        key_val = llm_key if llm_key is not None else env_key
        if key_val and prov != "none":
            store.set(f"llm_{prov}_key", key_val)

        llm_cfg = LLMConfig(provider=prov, model=model, base_url=base_url)
        if not no_verify and prov != "none":
            ok, msg = verify_connection(llm_cfg, key_val or store.get(f"llm_{prov}_key"))
            if not ok:
                raise RuntimeError(f"LLM verification failed: {msg}")

        if sources is not None:
            enabled = [s.strip().lower() for s in sources if s.strip()]
        elif env_sources:
            enabled = [s.strip().lower() for s in env_sources.split(",") if s.strip()]
        else:
            enabled = existing.sources.enabled or ["demo"]

        imp = import_path or env_import or ""
        src_cfg = SourceConfig(
            enabled=enabled,
            garmin_email=garmin_email or existing.sources.garmin_email,
            strava_client_id=strava_client_id or existing.sources.strava_client_id,
            apple_health_path=(imp if "apple_health" in enabled else existing.sources.apple_health_path),
            health_connect_path=(imp if "health_connect" in enabled else existing.sources.health_connect_path),
            home_tz_offset=home_tz_offset if home_tz_offset is not None else existing.sources.home_tz_offset,
        )
        cfg = AuraConfig(llm=llm_cfg, sources=src_cfg)
        written = save_config(cfg, cfg_path)
        print_fn(f"Saved config to {written} (credentials backend: {store.backend_name()})")
        return cfg

    # Interactive plain-English wizard
    print_fn("=== Aura Setup Wizard ===")
    print_fn("Your health data stays local on this machine.\n")

    print_fn("Step 1: Choose an AI model for 'Ask Aura' (optional)")
    print_fn("  1) Anthropic (Claude)")
    print_fn("  2) Google Gemini")
    print_fn("  3) OpenAI-compatible (OpenAI, OpenRouter, Ollama, LM Studio)")
    print_fn("  4) None (report only — no external LLM calls)")
    choice = _prompt("Select 1-4", default="4", input_fn=input_fn)
    prov_map = {"1": "anthropic", "2": "gemini", "3": "openai", "4": "none",
                "anthropic": "anthropic", "gemini": "gemini", "openai": "openai", "none": "none"}
    prov = prov_map.get(choice.lower(), "none")

    model = DEFAULT_LLM_MODELS[prov]
    base_url = DEFAULT_BASE_URLS[prov]
    if prov != "none":
        if prov == "openai":
            base_url = _prompt("Base URL (e.g. https://api.openai.com/v1 or http://127.0.0.1:11434/v1)", default=base_url, input_fn=input_fn)
        model = _prompt("Model name", default=model, input_fn=input_fn)
        key_val = secret_fn(f"API key for {prov} (leave blank for local Ollama/LM Studio)")
        if key_val:
            store.set(f"llm_{prov}_key", key_val)
        llm_cfg = LLMConfig(provider=prov, model=model, base_url=base_url)
        if not no_verify:
            print_fn("Testing LLM connection...")
            ok, msg = verify_connection(llm_cfg, key_val or store.get(f"llm_{prov}_key"))
            print_fn(f"  {msg}" if ok else f"  Warning: {msg}")
    else:
        llm_cfg = LLMConfig(provider="none", model="", base_url="")

    print_fn("\nStep 2: Choose one or more data sources (comma-separated numbers, e.g. 1 or 1,2)")
    for num, _key, title, desc in SOURCE_HELP:
        print_fn(f"  {num}) {title}\n     {desc}")
    raw_sel = _prompt("Sources", default="5", input_fn=input_fn)
    num_to_key = {num: key for num, key, _, _ in SOURCE_HELP}
    enabled: list[str] = []
    for tok in raw_sel.replace(" ", "").split(","):
        if not tok:
            continue
        k = num_to_key.get(tok, tok.lower())
        if k in num_to_key.values() and k not in enabled:
            enabled.append(k)
    if not enabled:
        enabled = ["demo"]

    src_cfg = SourceConfig(enabled=enabled, home_tz_offset=existing.sources.home_tz_offset)

    if "garmin" in enabled:
        print_fn("\n--- Garmin Connect ---")
        print_fn("Note: Uses an unofficial community library. Credentials generate local OAuth tokens.")
        src_cfg.garmin_email = _prompt("Garmin email", default=existing.sources.garmin_email, input_fn=input_fn)
        pw = secret_fn("Garmin password (leave blank to configure later)")
        if src_cfg.garmin_email and pw:
            try:
                login_garmin(
                    src_cfg.garmin_email,
                    pw,
                    aura_home() / "tokens" / "garmin",
                    prompt_mfa=lambda: _prompt("Garmin MFA code", input_fn=input_fn),
                )
                print_fn("  Garmin login succeeded and tokens cached.")
            except Exception as exc:
                print_fn(f"  Garmin login skipped/failed: {exc}")

    if "strava" in enabled:
        print_fn("\n--- Strava API ---")
        print_fn("Note: Strava provides activities + HR streams ONLY (no sleep/HRV).")
        print_fn("Create a free API app at https://www.strava.com/settings/api with callback domain '127.0.0.1'.")
        src_cfg.strava_client_id = _prompt("Strava Client ID", default=existing.sources.strava_client_id, input_fn=input_fn)
        if src_cfg.strava_client_id:
            c_sec = secret_fn("Strava Client Secret (leave blank to authorize later)")
            if c_sec:
                try:
                    run_local_oauth(src_cfg.strava_client_id, c_sec, store)
                    print_fn("  Strava connected.")
                except Exception as exc:
                    print_fn(f"  Strava OAuth skipped/failed: {exc}")

    if "apple_health" in enabled:
        print_fn("\n--- Apple Health ---")
        print_fn("In the iPhone Health app, tap your profile -> Export All Health Data -> transfer export.zip here.")
        src_cfg.apple_health_path = _prompt("Path to export.zip or export.xml", default=existing.sources.apple_health_path, input_fn=input_fn)

    if "health_connect" in enabled:
        print_fn("\n--- Android Health Connect / Google Fit ---")
        print_fn("Health Connect has no cloud API. Export to CSV or Google Takeout Fit ZIP (see docs/sources.md).")
        src_cfg.health_connect_path = _prompt("Path to CSV or ZIP export", default=existing.sources.health_connect_path, input_fn=input_fn)

    cfg = AuraConfig(llm=llm_cfg, sources=src_cfg)
    written = save_config(cfg, cfg_path)
    print_fn(f"\nSetup complete! Config saved to {written} (credentials backend: {store.backend_name()}).")
    if enabled == ["demo"]:
        print_fn("Next step: run 'aura demo' to generate your sample report.")
    else:
        print_fn("Next steps:\n  aura pull\n  aura report\n  aura serve")
    return cfg

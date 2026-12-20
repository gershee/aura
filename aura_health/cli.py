"""Command-line interface for Aura (`aura`)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import webbrowser
from pathlib import Path
from typing import Sequence

from . import __version__
from .ask import ask_aura
from .config import AuraConfig, PrivacyConfig, aura_home, config_path, demo_dir, load_config, raw_dir
from .context import load_calendar_days, load_weather
from .credentials import CredentialStore
from .modules import run_all_modules
from .normalize import load_normalized, merge_sources, save_normalized
from .report import findings_to_json, write_report_bundle
from .server import create_server
from .setup_wizard import run_setup
from .sources import SourceResult, get_adapter
from .sources.synthetic import DEFAULT_DEMO_DAYS
from .universe import write_universe_html


def _open_file(path: Path) -> None:
    try:
        webbrowser.open(path.resolve().as_uri())
    except Exception:
        pass


def _cmd_setup(args: argparse.Namespace) -> int:
    sources = [s.strip() for s in args.source.split(",")] if args.source else None
    run_setup(
        non_interactive=args.non_interactive,
        llm_provider=args.llm,
        llm_key=args.llm_key,
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
        sources=sources,
        garmin_email=args.garmin_email,
        strava_client_id=args.strava_client_id,
        import_path=args.import_path,
        no_verify=args.no_verify,
    )
    return 0


def _cmd_pull(args: argparse.Namespace) -> int:
    cfg = load_config()
    creds = CredentialStore()
    enabled = [s.strip() for s in args.source.split(",")] if args.source else cfg.sources.enabled
    if not enabled:
        print("No sources configured. Run 'aura setup' first.", file=sys.stderr)
        return 1

    since = dt.date.fromisoformat(args.since) if args.since else None
    until = dt.date.fromisoformat(args.until) if args.until else dt.date.today()
    r_root = raw_dir()
    results: list[SourceResult] = []

    for name in enabled:
        adapter = get_adapter(name)
        kwargs: dict = {}
        if name == "garmin":
            kwargs["token_dir"] = aura_home() / "tokens" / "garmin"
        elif name == "strava":
            kwargs["client_id"] = cfg.sources.strava_client_id
            kwargs["creds"] = creds
        elif name == "apple_health":
            kwargs["export_path"] = args.import_path or cfg.sources.apple_health_path
        elif name == "health_connect":
            kwargs["export_path"] = args.import_path or cfg.sources.health_connect_path

        summary = adapter.pull(r_root, since=since, until=until, **kwargs)
        print(f"Pulled {name}: {json.dumps(summary)}")
        results.append(adapter.normalize(r_root, home_tz_offset=cfg.sources.home_tz_offset))

    df, details, acts = merge_sources(results, home_tz_offset=cfg.sources.home_tz_offset)
    if df.empty:
        print("Warning: no daily records produced.", file=sys.stderr)
        return 1
    out_csv = save_normalized(df, details, acts)
    print(f"Normalized {len(df)} days and {len(acts)} activities -> {out_csv}")
    return 0


def _load_or_normalize(base_dir: Path | None = None):
    try:
        return load_normalized(base_dir)
    except FileNotFoundError:
        cfg = load_config()
        r_root = raw_dir(base_dir)
        results = [get_adapter(s).normalize(r_root, home_tz_offset=cfg.sources.home_tz_offset) for s in cfg.sources.enabled]
        df, details, acts = merge_sources(results, home_tz_offset=cfg.sources.home_tz_offset)
        if df.empty:
            raise
        save_normalized(df, details, acts, base_dir)
        return df, details, acts


def _ensure_demo_data(days: int = DEFAULT_DEMO_DAYS, force_refresh: bool = False):
    base = demo_dir()
    if not force_refresh:
        try:
            df, details, acts = load_normalized(base)
            if len(df) == days and acts:
                return base, df, details, acts
        except FileNotFoundError:
            pass
    adapter = get_adapter("demo")
    adapter.pull(raw_dir(base), days=days)
    res = adapter.normalize(raw_dir(base))
    df, details, acts = merge_sources([res])
    save_normalized(df, details, acts, base_dir=base)
    return base, df, details, acts


def _load_optional_context(cfg: AuraConfig, df, is_demo: bool = False) -> dict:
    """Load offline-cached weather & local .ics calendar context when configured (no-op in demo)."""
    if is_demo or df is None or df.empty:
        return {}
    d_start = df["date"].min().date()
    d_end = df["date"].max().date()
    out: dict = {}
    ctx_cfg = cfg.context
    if ctx_cfg.lat is not None:
        out["lat"] = ctx_cfg.lat
    try:
        wx_d, wx_h = load_weather(
            d_start,
            d_end,
            lat=ctx_cfg.lat,
            lon=ctx_cfg.lon,
            tz_name=ctx_cfg.tz_name or "UTC",
            refresh=False,
        )
        if not wx_d.empty:
            out["wx_daily"] = wx_d
        if not wx_h.empty:
            out["wx_hourly"] = wx_h
    except Exception:
        pass
    if ctx_cfg.calendar_ics:
        try:
            cal_paths = [Path(p).expanduser() for p in ctx_cfg.calendar_ics if p]
            cal_df = load_calendar_days(d_start, d_end, ics_paths=cal_paths, tz_name=ctx_cfg.tz_name or "UTC")
            if not cal_df.empty:
                out["cal_days"] = cal_df
        except Exception:
            pass
    return out


def _cmd_report(args: argparse.Namespace) -> int:
    cfg = load_config()
    df, details, acts = _load_or_normalize()
    opt_ctx = _load_optional_context(cfg, df, is_demo=False)
    findings, ctx, skipped = run_all_modules(df, details, acts, **opt_ctx)
    bundle = write_report_bundle(
        df,
        findings,
        ctx,
        skipped=skipped,
        sources_used=cfg.sources.enabled,
        activities=acts,
        privacy_cfg=cfg.privacy,
    )
    print(f"Report written: {bundle['html']}")
    print(f"Findings written: {bundle['markdown']}")
    if not args.no_open:
        _open_file(bundle["html"])
    return 0


def _cmd_universe(args: argparse.Namespace) -> int:
    cfg = load_config()
    base = demo_dir() if args.demo else None
    if args.demo:
        base, df, _details, acts = _ensure_demo_data(days=DEFAULT_DEMO_DAYS, force_refresh=False)
    else:
        df, _details, acts = _load_or_normalize()

    priv = PrivacyConfig(enabled=False) if args.no_privacy else cfg.privacy
    out_p = Path(args.out).expanduser() if args.out else None
    dest = write_universe_html(
        df,
        acts,
        privacy_cfg=priv,
        sources_used=["demo"] if args.demo else cfg.sources.enabled,
        base_dir=base,
        out_path=out_p,
    )
    print(f"Universe written: {dest}")
    if not args.no_open:
        _open_file(dest)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    cfg = load_config()
    base, df, details, acts = _ensure_demo_data(days=args.days, force_refresh=True)
    findings, ctx, skipped = run_all_modules(df, details, acts)

    if args.out:
        out_base = Path(args.out).expanduser()
        if out_base.suffix.lower() == ".html":
            bundle = write_report_bundle(
                df, findings, ctx, skipped=skipped, sources_used=["demo"],
                base_dir=out_base.parent, html_filename=out_base.name,
                activities=acts, privacy_cfg=cfg.privacy,
            )
        else:
            # Treat as output root where out/ lives or write directly into args.out
            target_dir = out_base
            target_dir.mkdir(parents=True, exist_ok=True)
            from .report import render_findings_markdown, render_report_html
            html_path = target_dir / "aura-demo-report.html"
            md_path = target_dir / "FINDINGS-demo.md"
            html_path.write_text(
                render_report_html(
                    df,
                    findings,
                    ctx,
                    skipped=skipped,
                    sources_used=["demo"],
                    activities=acts,
                    privacy_cfg=cfg.privacy,
                ),
                encoding="utf-8",
            )
            md_path.write_text(render_findings_markdown(df, findings, skipped=skipped), encoding="utf-8")
            bundle = {"html": html_path, "markdown": md_path}
    else:
        bundle = write_report_bundle(
            df, findings, ctx, skipped=skipped, sources_used=["demo"],
            base_dir=base, html_filename="aura-demo-report.html",
            activities=acts, privacy_cfg=cfg.privacy,
        )

    top = [f for f in sorted(findings, key=lambda x: -x.rank) if f.confidence in ("high", "medium", "lead")][:3]
    print(f"Demo report generated ({len(df)} days, {len(acts)} activities):")
    print(f"  HTML: {bundle['html']}")
    print(f"  Markdown: {bundle['markdown']}")
    for f in top:
        print(f"  - [{f.confidence}] {f.title}")
    if not args.no_open:
        _open_file(bundle["html"])
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    cfg = load_config()
    creds = CredentialStore()
    if args.demo:
        _base, df, details, acts = _ensure_demo_data(days=DEFAULT_DEMO_DAYS, force_refresh=False)
    else:
        try:
            df, details, acts = load_normalized(None)
        except FileNotFoundError:
            print("No normalized data found. Run 'aura pull' or 'aura demo' first.", file=sys.stderr)
            return 1

    opt_ctx = _load_optional_context(cfg, df, is_demo=args.demo)
    findings, _, _ = run_all_modules(df, details, acts, **opt_ctx)
    f_json = findings_to_json(findings)
    res = ask_aura(
        cfg=cfg,
        creds=creds,
        df=df,
        activities=acts,
        findings=f_json,
        question=args.question or "",
        mode=args.mode,
        date_from=args.date_from,
        date_to=args.date_to,
        fact_pack_only=args.show_pack,
    )
    if args.show_pack:
        print(res["pack"]["markdown"])
    else:
        print(res["answer"])
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.llm is not None:
        cfg.llm.provider = args.llm
    creds = CredentialStore()
    if args.demo:
        _base, df, details, acts = _ensure_demo_data(days=DEFAULT_DEMO_DAYS, force_refresh=False)
    else:
        df, details, acts = _load_or_normalize(None)
    opt_ctx = _load_optional_context(cfg, df, is_demo=args.demo)
    findings, ctx, skipped = run_all_modules(df, details, acts, **opt_ctx)
    sources_used = ["demo"] if args.demo else cfg.sources.enabled
    srv = create_server(
        cfg=cfg,
        creds=creds,
        df=df,
        findings=findings,
        ctx=ctx,
        skipped=skipped,
        activities=acts,
        sources_used=sources_used,
        port=args.port,
    )
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"Aura local UI running at {url} (Ctrl+C to stop)")
    if not args.no_open:
        _open_file(Path(url)) if False else webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        srv.server_close()
    return 0


def _cmd_status(_args: argparse.Namespace) -> int:
    cfg = load_config()
    creds = CredentialStore()
    print(f"Aura v{__version__}")
    print(f"  Config: {config_path()} ({'exists' if config_path().exists() else 'not created'})")
    print(f"  LLM provider: {cfg.llm.provider} ({cfg.llm.model or 'none'})")
    print(f"  Sources: {', '.join(cfg.sources.enabled) if cfg.sources.enabled else 'none'}")
    print(f"  Credentials backend: {creds.backend_name()}")
    try:
        df, _, acts = load_normalized()
        print(f"  Data: {len(df)} days ({df['date'].min().date()} to {df['date'].max().date()}), {len(acts)} activities")
    except FileNotFoundError:
        print("  Data: none yet (run 'aura pull' or 'aura demo')")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="aura", description="Aura personal health insight engine")
    ap.add_argument("--version", action="version", version=f"aura {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    sp_setup = sub.add_parser("setup", help="Run the setup wizard")
    sp_setup.add_argument("--non-interactive", action="store_true")
    sp_setup.add_argument("--llm", choices=["none", "anthropic", "gemini", "openai"], default=None)
    sp_setup.add_argument("--llm-key", default=None)
    sp_setup.add_argument("--llm-model", default=None)
    sp_setup.add_argument("--llm-base-url", default=None)
    sp_setup.add_argument("--source", default=None, help="Comma-separated source names")
    sp_setup.add_argument("--garmin-email", default=None)
    sp_setup.add_argument("--strava-client-id", default=None)
    sp_setup.add_argument("--import-path", default=None)
    sp_setup.add_argument("--no-verify", action="store_true")
    sp_setup.set_defaults(func=_cmd_setup)

    sp_pull = sub.add_parser("pull", help="Fetch/import and normalize configured health data")
    sp_pull.add_argument("--source", default=None)
    sp_pull.add_argument("--since", default=None)
    sp_pull.add_argument("--until", default=None)
    sp_pull.add_argument("--import-path", default=None)
    sp_pull.set_defaults(func=_cmd_pull)

    sp_rep = sub.add_parser("report", help="Generate HTML report and FINDINGS markdown")
    sp_rep.add_argument("--no-open", action="store_true")
    sp_rep.set_defaults(func=_cmd_report)

    sp_uni = sub.add_parser("universe", help="Generate standalone Universe globe, maps, and race replay HTML")
    sp_uni.add_argument("--demo", action="store_true")
    sp_uni.add_argument("--out", default=None)
    sp_uni.add_argument("--no-open", action="store_true")
    sp_uni.add_argument("--no-privacy", action="store_true", help="Disable home privacy-zone masking and route trimming")
    sp_uni.set_defaults(func=_cmd_universe)

    sp_demo = sub.add_parser("demo", help="Generate synthetic demo data and open a sample report")
    sp_demo.add_argument("--days", type=int, default=DEFAULT_DEMO_DAYS)
    sp_demo.add_argument("--out", default=None)
    sp_demo.add_argument("--no-open", action="store_true")
    sp_demo.set_defaults(func=_cmd_demo)

    sp_ask = sub.add_parser("ask", help="Ask Aura a question about your health data")
    sp_ask.add_argument("question", nargs="?", default="")
    sp_ask.add_argument("--mode", choices=["ask", "recent", "range"], default="ask")
    sp_ask.add_argument("--from", dest="date_from", default=None)
    sp_ask.add_argument("--to", dest="date_to", default=None)
    sp_ask.add_argument("--demo", action="store_true")
    sp_ask.add_argument("--show-pack", action="store_true")
    sp_ask.set_defaults(func=_cmd_ask)

    sp_srv = sub.add_parser("serve", help="Start local web UI on 127.0.0.1 with hub, report, universe, and Ask Aura")
    sp_srv.add_argument("--port", type=int, default=8765)
    sp_srv.add_argument("--llm", choices=["none", "anthropic", "gemini", "openai"], default=None, help="Override configured LLM provider")
    sp_srv.add_argument("--demo", action="store_true")
    sp_srv.add_argument("--no-open", action="store_true")
    sp_srv.set_defaults(func=_cmd_serve)

    sp_stat = sub.add_parser("status", help="Show Aura configuration and data summary")
    sp_stat.set_defaults(func=_cmd_status)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

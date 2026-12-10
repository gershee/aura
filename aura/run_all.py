"""Aura — one-command pipeline orchestrator.

    aura run                     # refresh pull (last 3 days + anything missing), then full analysis + report
    aura run --no-pull           # cached raw data only (report is labelled accordingly)
    aura run --demo              # run on synthetic demo data (no network)

Steps: pull -> normalize -> calendar + user events -> anomaly pass (illness-like windows) ->
re-tag with those windows -> insight modules -> HTML + FINDINGS markdown.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import os
import pickle
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

from . import config, context, events as ev, normalize, sick_check
from .modules import anomaly, calendar_load, fitness, lagged, recipes, recovery, regimes, rhythm, runfit, sleeparch, thresholds, travel, weather


def rerender(out_dir: Path | None = None, open_report: bool = False) -> int:
    """Re-render HTML + FINDINGS markdown from work/last_run.pkl without re-running modules."""
    from . import compare, ledes, report_v3

    st = config.WORK / "last_run.pkl"
    if not st.is_file():
        print(f"No cached run found at {st}; run `aura run` first.", file=sys.stderr, flush=True)
        return 1
    with open(st, "rb") as fh:
        state = pickle.load(fh)
    df = state["df"]
    details = state["details"]
    findings = state["findings"]
    ctx = state["ctx"]
    cov = state["cov"]
    prov = state["prov"]
    ledes.apply(findings, ctx)
    extra = compare.sections(df, findings, ctx)
    html_path, md_path = report_v3.write(df, details, findings, ctx, cov, prov, extra_md=extra, out_dir=out_dir)
    print(f"HTML: {html_path}\nFINDINGS: {md_path}", flush=True)
    if open_report:
        webbrowser.open(html_path.resolve().as_uri())
    return 0


def main(argv: list[str] | None = None, demo: bool = False) -> int:
    ap = argparse.ArgumentParser(description="Run the Aura health-intelligence pipeline.")
    ap.add_argument("--no-pull", action="store_true", help="use cached raw data only")
    ap.add_argument("--since", default=None, help="earliest date to pull (default: AURA_ACCOUNT_START)")
    ap.add_argument("--refresh-days", type=int, default=3)
    ap.add_argument("--no-calendar", action="store_true", help="skip calendar context")
    ap.add_argument("--no-report", action="store_true", help="print findings to stdout instead of writing HTML/MD")
    ap.add_argument("--details-since", default=None, help="run details only from this date (speeds up the first pull)")
    ap.add_argument(
        "--train-lookback",
        type=int,
        default=config.TRAIN_LOOKBACK_WEEKS,
        help="weeks of training history to analyse (default %(default)s)",
    )
    ap.add_argument(
        "--plan-weeks",
        type=int,
        default=config.PLAN_WEEKS,
        help="weeks in the coaching game plan (default %(default)s)",
    )
    ap.add_argument(
        "--goal",
        default=None,
        help='e.g. "half 1:45 on 2027-04-12" or "general fitness" (default: build durable aerobic base and stay healthy)',
    )
    ap.add_argument("--no-training", action="store_true", help="skip the Training section")
    ap.add_argument("--plan-ics", action="store_true", help="also write out/training-plan-<date>.ics")
    ap.add_argument("--open", dest="open_report", action="store_true", help="open the HTML report in a browser")
    args = ap.parse_args(argv)

    config.ensure_dirs()
    if config.TZ_UNSET:
        print("  hint: AURA_TZ is unset; defaulting home timezone to UTC (set AURA_TZ e.g. America/Chicago).", file=sys.stderr, flush=True)

    no_pull = args.no_pull or demo
    since_str = args.since or config.ACCOUNT_START.isoformat()
    t0 = time.time()
    prov = {"run_at": dt.datetime.now().isoformat(timespec="seconds"), "live_pull": False, "pull_note": ""}

    if not no_pull:
        cmd = [sys.executable, "-m", "aura.pull", "--since", since_str, "--refresh-days", str(args.refresh_days)]
        if args.details_since:
            cmd += ["--details-since", args.details_since]
        print("== pull", flush=True)
        res = subprocess.run(cmd)
        prov["live_pull"] = res.returncode == 0
        prov["pull_note"] = (
            "live Garmin pull OK"
            if res.returncode == 0
            else f"pull failed (exit {res.returncode}); report uses CACHED raw data"
        )
        print(prov["pull_note"], flush=True)
    elif demo:
        prov["pull_note"] = "synthetic demo data (offline)"
    else:
        prov["pull_note"] = "no pull requested; report uses CACHED raw data"

    print("== normalize", flush=True)
    df, details, runs = normalize.build()
    cov = normalize.coverage(df)
    print(cov.to_string(), flush=True)

    print("== events", flush=True)
    cal = None
    if not args.no_calendar:
        evs = ev.fetch_calendar(df["date"].min().date(), df["date"].max().date())
        cal = ev.classify_calendar(evs) if evs else None
        prov["calendar_events"] = len(evs)
    df = ev.tag(df, calendar=cal)

    print("== anomaly pass", flush=True)
    anom_findings, anom_ctx = anomaly.run(df)
    df = ev.tag(df, extra_windows=anom_ctx["illness_like_windows"], calendar=cal)
    ev.save_events(df)
    print(f"clean home nights: {int(df['clean_home'].sum())} of {int(df['sleep_present'].sum())} recorded nights", flush=True)

    print("== modules", flush=True)
    all_findings = list(anom_findings)
    ctx = {"anomaly": anom_ctx}
    for name, fn in (
        ("lagged", lambda: lagged.run(df)),
        ("thresholds", lambda: thresholds.run(df)),
        ("recipes", lambda: recipes.run(df)),
        ("regimes", lambda: regimes.run(df)),
        ("runfit", lambda: runfit.run(df, runs)),
        ("sleeparch", lambda: sleeparch.run(df, details)),
    ):
        t1 = time.time()
        try:
            f, c = fn()
        except Exception as exc:  # noqa: BLE001  one broken module must not kill the report
            import traceback
            traceback.print_exc()
            f, c = [], {"error": f"{type(exc).__name__}: {exc}"}
        all_findings += f
        ctx[name] = c
        print(f"  {name}: {len(f)} findings in {time.time() - t1:.0f}s", flush=True)

    # ---- context (weather: Open-Meteo archive for configured AURA_LAT/AURA_LON; local .ics calendar)
    print("== context", flush=True)
    d0, d1 = df["date"].min().date(), df["date"].max().date()
    wx_refresh = (not no_pull) and (not demo)
    if not demo and (config.LAT is None or config.LON is None):
        print("  weather skipped (set AURA_LAT and AURA_LON to enable)", flush=True)
        wx_daily, wx_hourly = None, None
    else:
        try:
            wx_daily, wx_hourly = context.load_weather(d0, d1, refresh=wx_refresh)
            if wx_daily is None or wx_daily.empty:
                print("  weather unavailable (no cached weather data)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  weather unavailable ({type(exc).__name__}: {exc})", flush=True)
            wx_daily, wx_hourly = None, None

    if args.no_calendar or not config.CALENDAR_ICS:
        cal_days = None
        if not args.no_calendar:
            print("  calendar skipped (set AURA_CALENDAR_ICS to enable)", flush=True)
    else:
        try:
            cal_days = context.load_calendar_days(d0, d1, refresh=False)
        except Exception as exc:  # noqa: BLE001
            print(f"  calendar days unavailable ({type(exc).__name__}: {exc})", flush=True)
            cal_days = None

    sick_text = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            sick_text = sick_check.build_message(d1, False)
    except Exception as exc:  # noqa: BLE001
        print(f"  sick check unavailable ({type(exc).__name__})", flush=True)

    runs_an = ctx.get("runfit", {}).get("runs")
    print("== context modules", flush=True)
    for name, fn in (
        ("calendar_load", lambda: calendar_load.run(df, cal_days=cal_days)),
        ("weather", lambda: weather.run(df, wx_daily=wx_daily, wx_hourly=wx_hourly, runs_analysed=runs_an)),
        ("travel", lambda: travel.run(df)),
        ("rhythm", lambda: rhythm.run(df, cal_days=cal_days)),
        ("fitness", lambda: fitness.run(df, runs_analysed=runs_an, wx_daily=wx_daily)),
        ("recovery", lambda: recovery.run(df, cal_days=cal_days, sick_text=sick_text)),
    ):
        t1 = time.time()
        try:
            f, c = fn()
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            f, c = [], {"error": f"{type(exc).__name__}: {exc}"}
        all_findings += f
        ctx[name] = c
        print(f"  {name}: {len(f)} findings in {time.time() - t1:.0f}s", flush=True)

    # ---- training insights + coaching game plan (needs every other module's findings/ctx)
    if not args.no_training:
        print("== training", flush=True)
        t1 = time.time()
        try:
            from .modules import training

            f, c = training.run(
                df,
                runs_analysed=runs_an,
                wx_daily=wx_daily,
                findings=all_findings,
                ctx=ctx,
                lookback_weeks=args.train_lookback,
                plan_weeks=args.plan_weeks,
                goal_text=args.goal,
                refresh_calendar=False,
            )
            try:
                _ex = training.export_plan(c, config.OUT, include_ics=args.plan_ics)
                c.setdefault("plan", {}).update({"export_md": _ex.get("markdown"), "export_ics": _ex.get("ics")})
            except Exception as exc:  # noqa: BLE001
                c.setdefault("warnings", []).append(f"plan export failed: {type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            f, c = [], {"error": f"{type(exc).__name__}: {exc}"}
        all_findings += f
        ctx["training"] = c
        print(f"  training: {len(f)} findings in {time.time() - t1:.0f}s", flush=True)

    tagged = config.DATA / "daily_tagged.csv"
    df.to_csv(tagged, index=False)
    os.chmod(tagged, 0o600)

    print("== deep insights", flush=True)
    try:
        from . import deep_insights

        cards_data = deep_insights.refresh_deep_cards()
        if isinstance(cards_data, dict) and cards_data.get("cards"):
            ctx["deep_insights"] = cards_data
            print(f"  deep insights ready ({len(cards_data['cards'])} cards)", flush=True)
        else:
            print("  deep insights: no cards met gating thresholds; using standard cards", flush=True)
    except Exception as exc:  # noqa: BLE001  fallback gracefully to standard cards
        print(f"  deep insights unavailable ({type(exc).__name__}: {exc}); falling back", flush=True)

    try:  # everything the report needs, so the report can be re-rendered without re-running modules
        st = config.WORK / "last_run.pkl"
        st.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open(st, "wb") as fh:
            pickle.dump({"df": df, "details": details, "findings": all_findings, "ctx": ctx, "cov": cov, "prov": prov}, fh)
        os.chmod(st, 0o600)
    except Exception as exc:  # noqa: BLE001
        print(f"  (state pickle skipped: {type(exc).__name__})", flush=True)

    if not args.no_report:
        from . import compare, ledes, report_v3

        print("== report", flush=True)
        ledes.apply(all_findings, ctx)
        extra = compare.sections(df, all_findings, ctx)
        html_path, md_path = report_v3.write(df, details, all_findings, ctx, cov, prov, extra_md=extra)
        print(f"HTML: {html_path}\nFINDINGS: {md_path}", flush=True)
        if args.open_report:
            webbrowser.open(html_path.resolve().as_uri())
    else:
        for f in sorted(all_findings, key=lambda f: -f.rank):
            print(f"\n[{f.confidence:6}] {f.module}/{f.id}  rank={f.rank:.2f}\n  {f.title}\n  {f.text}")
            for d in f.details[:8]:
                print(f"    {d}")
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

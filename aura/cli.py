"""Aura CLI entry point (`aura` console script and `python -m aura`)."""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

from . import __version__, config


def _activate_demo(prepare: bool = False, ensure_exists: bool = False) -> int | None:
    """Point AURA_HOME and demo env vars at the demo directory, optionally generating data.

    Returns an exit code on error, or None on success.
    """
    home = config.demo_home()
    try:
        from . import demo as demo_mod
    except ImportError:
        if prepare:
            print("demo data generator not installed", file=sys.stderr, flush=True)
            return 2
        demo_mod = None

    if demo_mod is not None:
        if prepare or (ensure_exists and not (home / ".demo-stamp").is_file()):
            demo_mod.prepare(home)
        demo_mod.apply_env(home)
    else:
        os.environ["AURA_HOME"] = str(home)
        os.environ["AURA_OFFLINE"] = "1"
        config.reload()
    return None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="aura", description="Aura — local health-intelligence engine for Garmin data.")
    ap.add_argument("--version", action="version", version=f"aura {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    # aura login
    sub.add_parser("login", help="Log in to Garmin Connect and store OAuth tokens locally.")

    # aura pull
    p_pull = sub.add_parser("pull", help="Fetch raw Garmin Connect daily and activity payloads into local cache.")
    p_pull.add_argument("--since", default=None, help="earliest date to pull (YYYY-MM-DD)")
    p_pull.add_argument("--until", default=None, help="latest date to pull (YYYY-MM-DD)")
    p_pull.add_argument("--refresh-days", type=int, default=3, help="re-pull this many most recent days")
    p_pull.add_argument("--details-since", default=None, help="only fetch 1 Hz run details from this date")
    p_pull.add_argument("--skip-activities", action="store_true", help="skip activity index and run details")
    p_pull.add_argument("--only-activities", action="store_true", help="pull activities only")
    p_pull.add_argument("--no-details", action="store_true", help="skip per-run 1 Hz details/splits")
    p_pull.add_argument("--no-retry-errors", action="store_true", help="do not retry previously failed days")

    # aura run
    p_run = sub.add_parser("run", help="Run the full Aura pipeline (pull, normalize, analyze, report).")
    p_run.add_argument("--demo", action="store_true", help="run offline on synthetic demo data")
    p_run.add_argument("--no-pull", action="store_true", help="skip Garmin pull; use cached raw data")
    p_run.add_argument("--since", default=None, help="earliest date to pull (YYYY-MM-DD)")
    p_run.add_argument("--refresh-days", type=int, default=3)
    p_run.add_argument("--details-since", default=None)
    p_run.add_argument("--no-calendar", action="store_true", help="skip calendar context")
    p_run.add_argument("--no-report", action="store_true", help="print findings instead of writing HTML/MD")
    p_run.add_argument("--no-training", action="store_true", help="skip the Training section")
    p_run.add_argument("--train-lookback", type=int, default=config.TRAIN_LOOKBACK_WEEKS)
    p_run.add_argument("--plan-weeks", type=int, default=config.PLAN_WEEKS)
    p_run.add_argument("--goal", default=None, help='e.g. "half 1:45 on 2027-04-12" or "general fitness"')
    p_run.add_argument("--plan-ics", action="store_true", help="also export training-plan-<date>.ics")
    p_run.add_argument("--open", dest="open_report", action="store_true", help="open HTML report in browser")

    # aura report
    p_rep = sub.add_parser("report", help="Re-render HTML and markdown reports from cached last_run.pkl.")
    p_rep.add_argument("--demo", action="store_true", help="re-render report from the demo directory")
    p_rep.add_argument("--open", dest="open_report", action="store_true", help="open HTML report in browser")

    # aura sick-check
    p_sick = sub.add_parser("sick-check", help="Check last night's biometrics for early illness patterns.")
    p_sick.add_argument("--date", default=None, help="replay the morning of YYYY-MM-DD (no pull)")
    p_sick.add_argument("--no-pull", action="store_true", help="use cached data only")
    p_sick.add_argument("--demo", action="store_true", help="run against the demo directory (no pull)")

    # aura demo-data
    p_demo = sub.add_parser("demo-data", help="Generate the synthetic demo dataset without running analysis.")
    p_demo.add_argument("--home", default=None, help="target demo AURA_HOME directory (default: AURA_DEMO_HOME or ~/.aura/demo)")
    p_demo.add_argument("--end", default=None, help="last date in the synthetic dataset (YYYY-MM-DD; default: yesterday)")
    p_demo.add_argument("--days", type=int, default=730, help="number of days to generate (default: 730)")
    p_demo.add_argument("--seed", type=int, default=42, help="PRNG seed (default: 42)")
    p_demo.add_argument("--force", action="store_true", help="regenerate even if .demo-stamp already matches")

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.command == "login":
        from . import pull
        return pull.interactive_login()

    if args.command == "pull":
        from . import pull
        p_argv: list[str] = ["--refresh-days", str(args.refresh_days)]
        if args.since:
            p_argv += ["--since", args.since]
        if args.until:
            p_argv += ["--until", args.until]
        if args.details_since:
            p_argv += ["--details-since", args.details_since]
        if args.skip_activities:
            p_argv.append("--skip-activities")
        if args.only_activities:
            p_argv.append("--only-activities")
        if args.no_details:
            p_argv.append("--no-details")
        if args.no_retry_errors:
            p_argv.append("--no-retry-errors")
        return pull.main(p_argv)

    if args.command == "run":
        if args.demo:
            err = _activate_demo(prepare=True)
            if err is not None:
                return err
        from . import run_all
        r_argv: list[str] = [
            "--refresh-days", str(args.refresh_days),
            "--train-lookback", str(args.train_lookback),
            "--plan-weeks", str(args.plan_weeks),
        ]
        if args.no_pull or args.demo:
            r_argv.append("--no-pull")
        if args.since:
            r_argv += ["--since", args.since]
        if args.details_since:
            r_argv += ["--details-since", args.details_since]
        if args.no_calendar:
            r_argv.append("--no-calendar")
        if args.no_report:
            r_argv.append("--no-report")
        if args.no_training:
            r_argv.append("--no-training")
        if args.goal:
            r_argv += ["--goal", args.goal]
        if args.plan_ics:
            r_argv.append("--plan-ics")
        if args.open_report:
            r_argv.append("--open")
        return run_all.main(r_argv, demo=args.demo)

    if args.command == "report":
        if args.demo:
            err = _activate_demo(prepare=False)
            if err is not None:
                return err
        from . import run_all
        return run_all.rerender(open_report=args.open_report)

    if args.command == "sick-check":
        if args.demo:
            err = _activate_demo(prepare=False, ensure_exists=True)
            if err is not None:
                return err
        from . import sick_check
        s_argv: list[str] = []
        if args.date:
            s_argv += ["--date", args.date]
        if args.no_pull or args.demo:
            s_argv.append("--no-pull")
        return sick_check.main(s_argv)

    if args.command == "demo-data":
        try:
            from . import demo as demo_mod
        except ImportError:
            print("demo data generator not installed", file=sys.stderr, flush=True)
            return 2
        target_home = Path(args.home).expanduser() if args.home else config.demo_home()
        end_date = dt.date.fromisoformat(args.end) if args.end else None
        out_home = demo_mod.prepare(target_home, end=end_date, days=args.days, seed=args.seed, force=args.force)
        print(f"DEMO_DATA_READY {out_home}", flush=True)
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Aura — resilient Garmin Connect pull with a raw per-day cache.

Everything is read-only against Garmin. Raw payloads are stored as gzip JSON, one file per
endpoint per day (mode 0600) in $AURA_HOME/raw/<endpoint>/<date>.json.gz, so a re-run
only fetches what is missing (plus a short refresh window because Garmin back-fills HRV
status / readiness / sleep edits for a day or two).

Usage:
    aura pull                                      # everything since AURA_ACCOUNT_START, newest first
    aura pull --since 2024-01-01 --refresh-days 3
    aura pull --skip-activities
Exit 3 = no tokenstore, 4 = login failed. Never prints tokens or passwords.
"""
from __future__ import annotations

import argparse
import datetime as dt
import getpass
import gzip
import json
import os
import sys
import time
from pathlib import Path

from . import config

RUN_TYPES = (
    "running",
    "trail_running",
    "treadmill_running",
    "track_running",
    "street_running",
    "indoor_running",
    "virtual_run",
    "ultra_run",
)


# ------------------------------------------------------------------ cache helpers
def _path(endpoint: str, key: str) -> Path:
    d = config.RAW / endpoint
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    return d / f"{key}.json.gz"


def save(endpoint: str, key: str, payload) -> None:
    p = _path(endpoint, key)
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, default=str)
    os.chmod(p, 0o600)


def load(endpoint: str, key: str):
    p = _path(endpoint, key)
    if not p.exists():
        return None
    try:
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:  # noqa: BLE001  corrupt file -> refetch
        return None


def cached_ok(endpoint: str, key: str) -> bool:
    rec = load(endpoint, key)
    return bool(rec) and rec.get("ok") is True


# ------------------------------------------------------------------ garmin client
def interactive_login() -> int:
    """Interactively log in to Garmin Connect and save OAuth tokens to AURA_GARMIN_TOKENS."""
    if config.is_offline():
        print("OFFLINE_MODE: Garmin login disabled while AURA_OFFLINE is set.", file=sys.stderr, flush=True)
        return 5
    try:
        from garminconnect import Garmin
    except ImportError:
        print(
            "garminconnect is not installed. Install Garmin support with: pip install -e '.[garmin]' (from your Aura checkout)",
            file=sys.stderr,
            flush=True,
        )
        return 1

    tokdir = config.TOKENS
    email = input("Garmin email: ").strip()
    password = getpass.getpass("Garmin password: ")
    if not email or not password:
        print("Email and password are required.", file=sys.stderr, flush=True)
        return 4

    def _prompt_mfa() -> str:
        return input("Garmin MFA code: ").strip()

    try:
        try:
            g = Garmin(email=email, password=password, prompt_mfa=_prompt_mfa)
        except TypeError:
            g = Garmin(email, password)
        g.login()
        tokdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(tokdir, 0o700)
        g.garth.dump(str(tokdir))
        for f in tokdir.glob("*.json"):
            try:
                os.chmod(f, 0o600)
            except OSError:
                pass
    except Exception as exc:  # noqa: BLE001
        print(f"LOGIN_FAILED {type(exc).__name__}: {str(exc)[:160]}", file=sys.stderr, flush=True)
        return 4
    finally:
        password = ""

    print(f"AUTH_OK display_name={getattr(g, 'display_name', 'ok')} tokens={tokdir}", flush=True)
    return 0


def login():
    if config.is_offline():
        print("OFFLINE_MODE: Garmin pull disabled while AURA_OFFLINE is set.", file=sys.stderr, flush=True)
        sys.exit(5)
    try:
        from garminconnect import Garmin  # imported here so normalize/report never need it
    except ImportError:
        print(
            "garminconnect is not installed. Install Garmin support with: pip install -e '.[garmin]' (from your Aura checkout)",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(4)

    tokdir = config.TOKENS
    if not (tokdir / "oauth1_token.json").exists():
        print("NO_TOKENSTORE: run `aura login` first", flush=True)
        sys.exit(3)
    g = Garmin()
    try:
        g.login(str(tokdir))
    except Exception as exc:  # noqa: BLE001
        print(f"LOGIN_FAILED {type(exc).__name__}: {str(exc)[:160]}", flush=True)
        sys.exit(4)
    print(f"AUTH_OK display_name={g.display_name}", flush=True)
    return g


def call(fn, *args, tries: int = 4, pause: float = 0.15):
    """Call a Garmin method with back-off on throttling / transient errors."""
    if config.is_offline():
        raise RuntimeError("Garmin network call blocked: AURA_OFFLINE is set")
    last = None
    for attempt in range(tries):
        try:
            out = fn(*args)
            time.sleep(pause)
            return {"ok": True, "data": out, "fetched": dt.datetime.now().isoformat(timespec="seconds")}
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {str(exc)[:160]}"
            msg = str(exc).lower()
            if "429" in msg or "too many" in msg or "rate" in msg:
                wait = 60 * (attempt + 1)
            elif "401" in msg or "403" in msg:
                wait = 20 * (attempt + 1)
            else:
                wait = 3 * (attempt + 1)
            print(f"    retry {attempt + 1}/{tries} after {wait}s: {last}", flush=True)
            time.sleep(wait)
    return {"ok": False, "error": last, "fetched": dt.datetime.now().isoformat(timespec="seconds")}


DAILY_FN = {
    "sleep": lambda g, d: g.get_sleep_data(d),
    "stats": lambda g, d: g.get_stats(d),
    "hrv": lambda g, d: g.get_hrv_data(d),
    "readiness": lambda g, d: g.get_training_readiness(d),
}


# ------------------------------------------------------------------ pull loops
def pull_daily(
    g,
    since: dt.date,
    until: dt.date,
    refresh_days: int,
    endpoints=config.DAILY_ENDPOINTS,
    retry_errors: bool = True,
) -> dict:
    counts = {e: {"fetched": 0, "cached": 0, "failed": 0} for e in endpoints}
    day = until
    t0 = time.time()
    n_days = (until - since).days + 1
    i = 0
    while day >= since:
        key = day.isoformat()
        fresh = (until - day).days < refresh_days
        for ep in endpoints:
            rec = load(ep, key)
            if rec and not fresh and (rec.get("ok") or not retry_errors):
                counts[ep]["cached"] += 1
                continue
            rec = call(DAILY_FN[ep], g, key)
            save(ep, key, rec)
            counts[ep]["fetched" if rec["ok"] else "failed"] += 1
        i += 1
        if i % 25 == 0 or day == since:
            el = time.time() - t0
            print(
                f"  {key}  {i}/{n_days} days  {el:5.0f}s  "
                + " ".join(f"{e}:{c['fetched']}f/{c['cached']}c/{c['failed']}x" for e, c in counts.items()),
                flush=True,
            )
        day -= dt.timedelta(days=1)
    return counts


def pull_activities(
    g,
    since: dt.date,
    until: dt.date,
    details: bool = True,
    details_since: dt.date | None = None,
) -> dict:
    """Activity index for the whole span (chunked by year), then per-run detail + splits."""
    index: dict[int, dict] = {}
    prev = load("activities", "index")
    if prev and prev.get("ok"):
        for a in prev["data"]:
            index[a["activityId"]] = a
    # refetch the last 120 days always (edits, late syncs) and anything not yet covered
    covered_from = dt.date.fromisoformat(prev["since"]) if prev and prev.get("since") else None
    spans = []
    if covered_from is None or covered_from > since:
        spans.append((since, (covered_from - dt.timedelta(days=1)) if covered_from else until))
    spans.append((max(since, until - dt.timedelta(days=120)), until))
    for a, b in spans:
        cur = a
        while cur <= b:
            nxt = min(b, dt.date(cur.year, 12, 31))
            rec = call(g.get_activities_by_date, cur.isoformat(), nxt.isoformat())
            if rec["ok"]:
                for act in rec["data"] or []:
                    index[act["activityId"]] = act
                print(f"  activities {cur}..{nxt}: {len(rec['data'] or [])}", flush=True)
            else:
                print(f"  activities {cur}..{nxt} FAILED {rec['error']}", flush=True)
            cur = nxt + dt.timedelta(days=1)
    acts = sorted(index.values(), key=lambda a: a.get("startTimeLocal") or "")
    save(
        "activities",
        "index",
        {
            "ok": True,
            "since": since.isoformat(),
            "until": until.isoformat(),
            "fetched": dt.datetime.now().isoformat(timespec="seconds"),
            "data": acts,
        },
    )
    runs = [a for a in acts if ((a.get("activityType") or {}).get("typeKey") or "") in RUN_TYPES]
    print(f"  index: {len(acts)} activities, {len(runs)} runs", flush=True)
    got = 0
    if details:
        for a in sorted(runs, key=lambda a: a.get("startTimeLocal") or "", reverse=True):   # newest first
            if details_since and (a.get("startTimeLocal") or "")[:10] < details_since.isoformat():
                continue
            aid = a["activityId"]
            if cached_ok("activity_details", str(aid)):
                continue
            det = call(g.get_activity_details, aid, 2000)
            spl = call(g.get_activity_splits, aid)
            save(
                "activity_details",
                str(aid),
                {"ok": det["ok"], "details": det, "splits": spl, "fetched": det["fetched"]},
            )
            got += 1
            if got % 20 == 0:
                print(f"  run details fetched: {got}", flush=True)
    return {"activities": len(acts), "runs": len(runs), "details_fetched": got}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default=None)
    ap.add_argument("--until", default=dt.date.today().isoformat())
    ap.add_argument("--refresh-days", type=int, default=3, help="re-pull this many most recent days")
    ap.add_argument("--endpoints", default=",".join(config.DAILY_ENDPOINTS))
    ap.add_argument("--skip-activities", action="store_true")
    ap.add_argument("--only-activities", action="store_true")
    ap.add_argument("--no-details", action="store_true", help="skip per-run detail/splits")
    ap.add_argument("--details-since", default=None, help="only fetch run details from this date")
    ap.add_argument("--no-retry-errors", action="store_true")
    args = ap.parse_args(argv)

    if config.is_offline():
        print("OFFLINE_MODE: Garmin pull disabled while AURA_OFFLINE is set.", file=sys.stderr, flush=True)
        return 5

    config.ensure_dirs()
    since = dt.date.fromisoformat(args.since) if args.since else config.ACCOUNT_START
    until = dt.date.fromisoformat(args.until)
    g = login()
    t0 = time.time()
    if not args.only_activities:
        eps = tuple(e for e in args.endpoints.split(",") if e in DAILY_FN)
        counts = pull_daily(g, since, until, args.refresh_days, eps, retry_errors=not args.no_retry_errors)
        print("DAILY_DONE", json.dumps(counts), flush=True)
    if not args.skip_activities:
        ds = dt.date.fromisoformat(args.details_since) if args.details_since else None
        summ = pull_activities(g, since, until, details=not args.no_details, details_since=ds)
        print("ACTIVITIES_DONE", json.dumps(summ), flush=True)
    print(f"PULL_COMPLETE {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

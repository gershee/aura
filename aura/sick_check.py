"""Aura morning sick check — short plain-English readiness/illness-signal verdict on stdout.

Usage:
    aura sick-check                     # pull last 10 days, check last night
    aura sick-check --date 2024-06-15   # replay any past morning (no pull)
    aura sick-check --no-pull           # today, cached data only

Silent-safe: always exits 0, never prints credentials or tracebacks; pull output goes to logs/.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import json
import subprocess
import sys

import numpy as np

from . import config, normalize, sick

VERDICT = {
    0: "CLEAR - last night looks like your normal.",
    1: "WATCH - something is a bit off, but not your full sick pattern.",
    2: "LIKELY FIGHTING SOMETHING - several of your sick signals are off at once.",
}
ADVICE = {
    0: "If you feel bad anyway, trust that over the watch: it often only shows illness from the first bad night.",
    1: "Go easy today (no hard run) and see what tonight shows.",
    2: "Take it easy: skip hard training, sleep early, hydrate. Re-check tomorrow.",
}


def pull(since: dt.date) -> None:
    config.ensure_dirs()
    log = config.LOGS / f"sick-check-pull-{dt.date.today():%Y%m%d}.log"
    with open(log, "w", encoding="utf-8") as fh:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "aura.pull",
                "--since",
                since.isoformat(),
                "--refresh-days",
                "3",
                "--skip-activities",
            ],
            stdout=fh,
            stderr=subprocess.STDOUT,
            timeout=240,
            check=False,
        )


def fmt_val(col: str, v) -> str:
    return sick.METRICS[col][4].format(v)


def build_message(target: dt.date, do_pull: bool) -> str:
    notes = []
    if do_pull and config.is_offline():
        do_pull = False
        notes.append("(Offline mode; using cached data.)")
    if do_pull:
        try:
            pull(target - dt.timedelta(days=10))
        except Exception:  # noqa: BLE001
            notes.append("(Garmin refresh failed; using cached data.)")
        with contextlib.redirect_stdout(io.StringIO()):
            daily, _, _ = normalize.build(write=True)
    else:
        if not (config.DATA / "daily.csv").is_file():
            with contextlib.redirect_stdout(io.StringIO()):
                daily, _, _ = normalize.build(write=True)
        else:
            daily = normalize.load_daily()
    tg = sick.load_tagged(daily)
    labels = sick.load_labels()
    z = sick.zscores(tg, labels)
    expl = sick.explanations(tg)
    lv = sick.chosen_levels(z, expl)
    ds = tg["date"].dt.date
    have = [
        i
        for i in range(len(tg))
        if ds.iloc[i] <= target and not np.isnan(z["n_sig"].iloc[i]) and z["n_sig"].iloc[i] >= 3
    ]
    if not have:
        return f"Sick check {target:%a %b %d}: not enough overnight data to judge."
    i = have[-1]
    night = ds.iloc[i]
    if night != target:
        notes.append(f"(No synced sleep for the night ending {target:%b %d}; showing {night:%b %d}.)")
    level = int(lv[i])
    # drivers: the worst-looking metrics vs usual
    rows = []
    for col, (label, sign, unit, _, _) in sick.METRICS.items():
        if f"z_{col}" not in z.columns:
            continue
        zz, v, u = z[f"z_{col}"].iloc[i], z[col].iloc[i], z[f"usual_{col}"].iloc[i]
        if np.isnan(zz) or np.isnan(u):
            continue
        rows.append((zz, col, label, v, u, unit))
    rows.sort(key=lambda r: (r[1] in sick.CORE5, r[0]), reverse=True)  # the rule's 5 core signals first
    off = [r for r in rows if r[0] >= 1.5][:4]
    show = off if off else [r for r in rows if r[1] in ("rhr", "hrv", "resp_avg", "sleep_stress")]
    lines = [f"Sick check, night ending {night:%a %b %d}: {VERDICT[level]}"]
    for zz, col, label, v, u, unit in show:
        mark = " (off)" if zz >= 2 else " (a bit off)" if zz >= 1.5 else ""
        lines.append(
            f"- {label[0].upper() + label[1:]}: {fmt_val(col, v)}{(' ' + unit) if unit and unit != '%' else unit}"
            f" (usual {fmt_val(col, u)}){mark}"
        )
    if expl[i] and level >= 1:
        lines.append(f"Could also be: {expl[i]}.")
    prev = [int(lv[k]) for k in range(max(0, i - 2), i)]
    if prev and max(prev) >= 1:
        names = {0: "clear", 1: "watch", 2: "likely"}
        lines.append(
            "Previous nights: "
            + ", ".join(f"{ds.iloc[k]:%b %d} {names[int(lv[k])]}" for k in range(max(0, i - 2), i))
            + "."
        )
    lines.append(ADVICE[level])
    try:
        st = json.loads((config.DATA / "sick_rule_stats.json").read_text(encoding="utf-8"))
        lines.append(
            f"How reliable: on your {st['period'][:4]}-{st['period'][-10:-6]} data this rule caught {st['detected']} of "
            f"{st['n_eps']} sick-looking episodes, usually on the first bad night rather than before, with about "
            f"{st['fa_per_month']:.0f} false alarm a month."
        )
    except Exception:  # noqa: BLE001
        pass
    lines += notes
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check overnight biometric signals for early illness patterns.")
    ap.add_argument("--date", help="replay the morning of YYYY-MM-DD (no pull)")
    ap.add_argument("--no-pull", action="store_true", help="use cached data only")
    a = ap.parse_args(argv)
    try:
        target = dt.date.fromisoformat(a.date) if a.date else dt.date.today()
        do_pull = not a.date and not a.no_pull
        print(build_message(target, do_pull))
    except Exception as exc:  # noqa: BLE001
        print(f"Sick check: couldn't run ({type(exc).__name__}). Nothing to report from the watch.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

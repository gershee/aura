"""Module: sleep architecture, awakenings and calendar patterns (weekday / season).

- stage shares now vs own clean 12-month baseline (REM %, deep %, awake min, awakenings)
- where the awake time sits by clock hour (nights that still carry timelines), home vs away
- the final-90-minutes share (lying awake before getting up is not night waking)
- day-of-week and season effects on clean home nights, FDR-controlled
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..findings import Finding, fmt_ci, fmt_q
from ..stats import bh_fdr, compare, confidence

METRICS = {"score": ("sleep score", "pts", True, 1), "in_bed_h": ("time in bed", "h", True, 2),
           "awake_min": ("awake minutes", "min", False, 0), "rem_min": ("REM", "min", True, 0),
           "deep_min": ("deep sleep", "min", True, 0), "hrv": ("overnight HRV", "ms", True, 1),
           "rhr": ("resting HR", "bpm", False, 1), "bed_h18": ("bedtime (h after 18:00)", "h", None, 2)}


def _clock(h18):
    h = (h18 + 18) % 24
    return f"{int(h):02d}:{int(round((h % 1) * 60)):02d}"


def run(df: pd.DataFrame, details: dict) -> tuple[list[Finding], dict]:
    findings: list[Finding] = []
    mask = df["clean_home"].astype(bool)
    last = df["date"].max()
    recent = mask & (df["date"] > last - pd.Timedelta(days=28))
    base = mask & (df["date"] <= last - pd.Timedelta(days=28)) & (df["date"] > last - pd.Timedelta(days=393))

    # --- now vs baseline
    lines, tests = [], []
    for col, (lab, unit, good_hi, nd) in METRICS.items():
        if col not in df or col == "bed_h18":
            continue
        y = df[col].where(recent | base)
        eff = compare(y.values, recent.where(recent | base).astype(float).values)
        if eff:
            tests.append((col, lab, unit, good_hi, nd, eff))
    qs = bh_fdr([t[5].p for t in tests])
    for t, q in zip(tests, qs):
        t[5].q = q
    for col, lab, unit, good_hi, nd, e in tests:
        flag = "*" if (e.q is not None and e.q < 0.10 and e.ci_excludes_zero()) else " "
        lines.append(f"{flag} {lab}: last 28 nights {e.mean_exp:.{nd}f}{unit} vs 12-month clean baseline {e.mean_ctl:.{nd}f}{unit} ({e.diff:+.{nd}f}, {fmt_ci(e.ci, nd, unit)}, n={e.n_exp}/{e.n_ctl}, {fmt_q(e.q)})")
    sig = [t for t in tests if t[5].q is not None and t[5].q < 0.10 and t[5].ci_excludes_zero()]
    if sig:
        parts = []
        for col, lab, unit, good_hi, nd, e in sig:
            good = (e.diff > 0) == good_hi if good_hi is not None else None
            parts.append(f"{lab} {e.diff:+.{nd}f}{unit} ({'better' if good else 'worse'})")
        txt = f"Versus your own clean 12-month baseline, the last 28 home nights differ in: {', '.join(parts)}. Everything else is within noise."
    else:
        txt = "The last 28 clean home nights are statistically indistinguishable from your own 12-month baseline on every sleep and recovery metric."
    findings.append(Finding(id="arch_now_vs_base", module="sleeparch", title="Now vs your own baseline", text=txt,
                            confidence="info", direction="neutral", details=lines))

    # --- awakenings by clock hour (timeline nights only)
    if details:
        home_h, away_h, n_home, n_away, last90_home, core_home = {}, {}, 0, 0, 0.0, 0.0
        dd = df.set_index(df["date"].dt.strftime("%Y-%m-%d"))
        for d, det in details.items():
            if d not in dd.index or not det.get("mapping_ok", True):
                continue
            row = dd.loc[d]
            tgt = away_h if row.get("away") == 1 else home_h
            if row.get("away") == 1:
                n_away += 1
            else:
                if not row.get("clean_home"):
                    continue
                n_home += 1
                last90_home += det.get("awk_last90_min") or 0
                core_home += det.get("awk_core_min") or 0
            for h, m in (det.get("awk_by_hour") or {}).items():
                tgt[h] = tgt.get(h, 0.0) + m
        order = [f"{h:02d}" for h in list(range(20, 24)) + list(range(0, 12))]
        hh = [(h, home_h.get(h, 0.0) / n_home if n_home else 0.0, away_h.get(h, 0.0) / n_away if n_away else 0.0) for h in order]
        hh = [x for x in hh if x[1] > 0 or x[2] > 0]
        if n_home >= 10:
            top = sorted(hh, key=lambda x: -x[1])[:3]
            tot = sum(x[1] for x in hh)
            share_last = 100 * last90_home / max(last90_home + core_home, 1e-9)
            txt = (f"On {n_home} clean home nights with minute-level timelines (Garmin keeps ~4 months), night waking (excluding the last 90 min in bed) "
                   f"averages {core_home / n_home:.0f} min/night and clusters at " + ", ".join(f"{h}:00 ({m:.1f} min)" for h, m, _ in top) +
                   f". A further {last90_home / n_home:.0f} min/night ({share_last:.0f}% of all awake time) is lying awake in the final 90 minutes before getting up"
                   + (f". Away nights (n={n_away}) average {sum(x[2] for x in hh):.0f} min of night waking vs {tot:.0f} at home." if n_away >= 3 else "."))
            findings.append(Finding(id="arch_awakenings", module="sleeparch", title="When you wake at night", text=txt, confidence="info",
                                    chart={"type": "hours", "hours": [x[0] for x in hh], "home": [round(x[1], 2) for x in hh], "away": [round(x[2], 2) for x in hh], "n_home": n_home, "n_away": n_away}))

    # --- weekday (wake-date day of week) on clean home nights
    tests = []
    for dow in ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"):
        is_d = (df["dow"] == dow).astype(float).where(mask)
        for col in ("score", "in_bed_h", "awake_min", "bed_h18", "hrv"):
            if col not in df:
                continue
            e = compare(df[col].where(mask).values, is_d.values)
            if e:
                tests.append((dow, col, e))
    qs = bh_fdr([t[2].p for t in tests])
    for t, q in zip(tests, qs):
        t[2].q = q
    sig = [t for t in tests if t[2].q is not None and t[2].q < 0.10 and t[2].ci_excludes_zero()]
    NIGHT = {"Mon": "Sunday night", "Tue": "Monday night", "Wed": "Tuesday night", "Thu": "Wednesday night",
             "Fri": "Thursday night", "Sat": "Friday night", "Sun": "Saturday night"}
    det_lines = []
    for dow in ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"):
        sub = df[mask & (df["dow"] == dow)]
        if len(sub):
            det_lines.append(f"{NIGHT[dow]} (wakes {dow}) n={len(sub)}: score {sub['score'].mean():.1f}, in bed {sub['in_bed_h'].mean():.2f}h, bedtime {_clock(sub['bed_h18'].median())}, awake {sub['awake_min'].mean():.0f} min, HRV {sub['hrv'].mean():.0f}")
    if sig:
        # one sentence per night with a significant difference, strongest metrics first, max 3 per night
        by_night: dict[str, list] = {}
        for dow, col, e in sorted(sig, key=lambda t: -abs(t[2].g or 0)):
            by_night.setdefault(dow, []).append((col, e))
        parts = []
        for dow, items in sorted(by_night.items(), key=lambda kv: -max(abs(e.g or 0) for _, e in kv[1])):
            bits = []
            for col, e in items[:3]:
                lab, unit, good_hi, nd = METRICS[col]
                if col == "bed_h18":
                    bits.append(f"bedtime {_clock(e.mean_exp)} vs {_clock(e.mean_ctl)}")
                else:
                    bits.append(f"{lab} {e.mean_exp:.{nd}f}{unit} vs {e.mean_ctl:.{nd}f}{unit}")
            n = items[0][1].n_exp
            parts.append(f"{NIGHT[dow]}s (n={n}): " + ", ".join(bits) + f" (all {fmt_q(max(e.q for _, e in items[:3]))})")
        txt = "Day-of-week pattern on clean home nights (vs all other nights): " + "; ".join(parts) + "."
        conf = "medium"
    else:
        txt = f"No day-of-week effect survives FDR on clean home nights (n={int(mask.sum())}); your week is flat."
        conf = "null"
    findings.append(Finding(id="arch_weekday", module="sleeparch", title="Day-of-week pattern", text=txt, confidence=conf,
                            direction="neutral", details=det_lines,
                            chart={"type": "dow", "rows": [(d, float(df[mask & (df['dow'] == d)]['score'].mean()), int((mask & (df['dow'] == d)).sum())) for d in ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")]}))

    # --- season
    tests = []
    for season in ("winter", "spring", "summer", "fall"):
        is_s = (df["season"] == season).astype(float).where(mask)
        for col in ("score", "in_bed_h", "hrv", "rhr", "awake_min"):
            e = compare(df[col].where(mask).values, is_s.values)
            if e:
                tests.append((season, col, e))
    qs = bh_fdr([t[2].p for t in tests])
    for t, q in zip(tests, qs):
        t[2].q = q
    sig = [t for t in tests if t[2].q is not None and t[2].q < 0.10 and t[2].ci_excludes_zero()]
    if sig:
        parts = []
        for season, col, e in sorted(sig, key=lambda t: -abs(t[2].g or 0))[:6]:
            lab, unit, good_hi, nd = METRICS[col]
            parts.append(f"{season}: {lab} {e.mean_exp:.{nd}f}{unit} vs {e.mean_ctl:.{nd}f}{unit} rest of year (n={e.n_exp}, {fmt_q(e.q)})")
        txt = "Seasonal pattern on clean home nights: " + "; ".join(parts) + ". Seasons mix weather, daylight, routine / season and training, so read this as context."
        conf = "medium"
    else:
        txt = "No seasonal difference survives FDR on clean home nights."
        conf = "null"
    findings.append(Finding(id="arch_season", module="sleeparch", title="Seasonal pattern", text=txt, confidence=conf, direction="neutral"))
    return findings, {}

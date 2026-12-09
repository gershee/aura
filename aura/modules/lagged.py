"""Module: lagged effects. Exposure on day D -> the nights ending D+1, D+2, D+3 (and the same
night for evening exposures such as bedtime). Clean home rows only; FDR across the module.

Two guard rails beyond the playbook's direction rule:
- Outcomes are measured as DEVIATIONS from the person's own trailing 4-week median, so that
  "periods when I run a lot are also periods when my HRV is high" cannot masquerade as a
  next-night effect of a run.
- For night-time exposures (late bedtime, short night) the same-night duration-driven outcomes
  (score, REM minutes, Body Battery) are shown but never used as the headline: less time in bed
  trivially means less sleep. The headline comes from physiology (HRV, RHR, respiration, REM %)
  or from the rebound night.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..findings import Finding, fmt_ci, fmt_q
from ..stats import bh_fdr, compare, confidence

OUTCOMES = {               # raw column: (label, unit, good_when_higher, decimals)
    "score": ("sleep score", " pts", True, 1),
    "hrv": ("overnight HRV", " ms", True, 1),
    "rhr": ("resting HR", " bpm", False, 1),
    "deep_min": ("deep sleep", " min", True, 0),
    "rem_min": ("REM sleep", " min", True, 0),
    "rem_pct": ("REM share", " %", True, 1),
    "awake_min": ("awake time", " min", False, 0),
    "sleep_stress": ("sleep stress", "", False, 1),
    "resp_avg": ("overnight respiration", " /min", False, 1),
    "bb_change": ("Body Battery recharge", " pts", True, 0),
}
TRIVIAL_SAME_NIGHT = {"score", "deep_min", "rem_min", "awake_min", "bb_change"}   # for night exposures at lag 0
WHEN = {0: "that same night", 1: "the following night", 2: "two nights later", 3: "three nights later"}


def _q(df, col, q, mask):
    v = df.loc[mask, col].dropna()
    return float(v.quantile(q)) if len(v) >= 20 else None


def build_exposures(df: pd.DataFrame, mask: pd.Series) -> dict[str, tuple[str, pd.Series, str]]:
    ex: dict[str, tuple[str, pd.Series, str]] = {}
    run = (df["run_n"] > 0).astype(float)
    ex["run"] = ("a run day (any run)", run, "day")
    rd = df["run_n"] > 0
    if rd.sum() >= 20:
        q75_mi = float(df.loc[rd & mask, "run_miles"].quantile(0.75))
        ex["long_run"] = (f"a long run day (>= {q75_mi:.1f} mi, top quarter of your runs)",
                          pd.Series(np.where(rd, (df["run_miles"] >= q75_mi).astype(float), 0.0), index=df.index), "day")
        q75_load = float(df.loc[rd & mask, "run_load"].quantile(0.75))
        if q75_load > 0:
            ex["hard_run"] = (f"a hard run day (training load >= {q75_load:.0f}, top quarter)",
                              pd.Series(np.where(rd, (df["run_load"] >= q75_load).astype(float), 0.0), index=df.index), "day")
    if (df["run_evening"] > 0).sum() >= 8:
        ex["evening_run"] = ("a run finishing after 18:00", df["run_evening"].astype(float), "day")
    q75_steps = _q(df, "day_steps", 0.75, mask)
    if q75_steps:
        ex["high_steps"] = (f"a very active day (>= {q75_steps:,.0f} steps)", (df["day_steps"] >= q75_steps).astype(float).where(df["day_steps"].notna()), "day")
    q25_steps = _q(df, "day_steps", 0.25, mask)
    if q25_steps:
        ex["low_steps"] = (f"a sedentary day (<= {q25_steps:,.0f} steps)", (df["day_steps"] <= q25_steps).astype(float).where(df["day_steps"].notna()), "day")
    q75_str = _q(df, "day_stress_avg", 0.75, mask)
    if q75_str:
        ex["high_day_stress"] = (f"a high-stress day (Garmin daytime stress >= {q75_str:.0f})",
                                 (df["day_stress_avg"] >= q75_str).astype(float).where(df["day_stress_avg"].notna()), "day")
    if "cal_late_social" in df and df["cal_late_social"].sum() >= 8:
        ex["late_social"] = ("a calendar evening out (event starting 20:00 or later)", df["cal_late_social"].astype(float), "day")
    if "nap_min" in df and (df["nap_min"] >= 20).sum() >= 8:
        ex["nap"] = ("a day with a nap (>= 20 min)", (df["nap_min"] >= 20).astype(float), "day")
    ex["late_bed"] = ("a bedtime after midnight", df["late_bed"], "night")
    if (df["very_late_bed"] == 1).sum() >= 8:
        ex["very_late_bed"] = ("a bedtime after 01:30", df["very_late_bed"], "night")
    short = (df["in_bed_h"] < 6.5).astype(float).where(df["in_bed_h"].notna())
    if (short == 1).sum() >= 8:
        ex["short_night"] = ("a short night (< 6.5 h in bed)", short, "night")
    long_ = (df["in_bed_h"] > 9.5).astype(float).where(df["in_bed_h"].notna())
    if (long_ == 1).sum() >= 8:
        ex["long_night"] = ("a long lie-in (> 9.5 h in bed)", long_, "night")
    return ex


def run(df: pd.DataFrame) -> tuple[list[Finding], dict]:
    mask = df["clean_home"].astype(bool)
    exposures = build_exposures(df, mask)
    tests = []   # (exposure, lag, outcome, Effect, raw_exp_mean, raw_ctl_mean)
    for ename, (elabel, eser, kind) in exposures.items():
        eser = pd.Series(np.asarray(eser, float), index=df.index)
        lags = (1, 2, 3) if kind == "day" else (0, 1)
        for lag in lags:
            x = eser.shift(lag)
            ok = (mask & mask.shift(lag, fill_value=False)) if lag else mask
            for ocol, (olabel, unit, good_hi, nd) in OUTCOMES.items():
                dcol = ocol + "_dev"
                if dcol not in df or ocol not in df:
                    continue
                y = df[dcol].where(ok)
                xe = x.where(ok)
                eff = compare(y.values, xe.values)
                if eff is None:
                    continue
                raw = df[ocol].where(ok)
                r_exp, r_ctl = float(raw[xe == 1].mean()), float(raw[xe == 0].mean())
                tests.append((ename, lag, ocol, eff, r_exp, r_ctl))
    qs = bh_fdr([t[3].p for t in tests])
    for t, q in zip(tests, qs):
        t[3].q = q

    # reverse-causation check: the night BEFORE a run (row D for a run on day D), raw score
    rev = compare(df["score_dev"].where(mask).values, exposures["run"][1].where(mask).values)

    findings: list[Finding] = []
    table: dict[str, dict] = {}
    for ename, (elabel, _, kind) in exposures.items():
        rows = [t for t in tests if t[0] == ename]
        if not rows:
            continue
        table[ename] = {"label": elabel, "kind": kind, "cells": {(t[1], t[2]): t[3] for t in rows}}

        def eligible(t):
            return not (kind == "night" and t[1] == 0 and t[2] in TRIVIAL_SAME_NIGHT)

        sig = [t for t in rows if t[3].q is not None and t[3].q < 0.10 and t[3].ci_excludes_zero()]
        sig_head = [t for t in sig if eligible(t)]
        pick = max(sig_head or [t for t in rows if eligible(t)] or rows, key=lambda t: abs(t[3].g or 0))
        _, lag, ocol, eff, r_exp, r_ctl = pick
        olabel, unit, good_hi, nd = OUTCOMES[ocol]
        conf = confidence(eff)
        when = WHEN[lag]
        good = (eff.diff > 0) == good_hi
        n_text = f"n={eff.n_exp} vs {eff.n_ctl} clean home nights"
        rel = f" ({eff.pct:+.0f}% of the control-night average)" if (eff.pct is not None and abs(eff.pct) >= 3 and abs(eff.pct) < 400) else ""
        if sig_head:
            txt = (f"After {elabel}, your {olabel} {when} is {eff.diff:+.{nd}f}{unit} versus nights without it, both measured against "
                   f"your own surrounding 5-week baseline (raw averages {r_exp:.{nd}f} vs {r_ctl:.{nd}f}{unit}). "
                   f"{n_text}; {fmt_ci(eff.ci, nd, unit)}; {fmt_q(eff.q)}.")
            persist = sorted({t[1] for t in sig if t[2] == ocol})
            if len(persist) > 1:
                txt += " Visible on " + ", ".join(("the same night" if p == 0 else f"night +{p}") for p in persist) + "."
            if ename == "high_day_stress":
                txt += (" Caveat: Garmin's daytime stress is itself derived from HRV, so part of this is one physiological state carrying "
                        "through the day into the night; it still means a day that reads as high stress is not a night to expect recovery from.")
            if kind == "night" and any(t[1] == 0 and t[2] in TRIVIAL_SAME_NIGHT for t in sig):
                tr = [t for t in sig if t[1] == 0 and t[2] in TRIVIAL_SAME_NIGHT]
                why = "more time in bed" if ename == "long_night" else "less time in bed"
                txt += f" (Same-night duration-driven metrics move as expected from {why}: " + \
                       "; ".join(f"{OUTCOMES[t[2]][0]} {t[3].diff:+.{OUTCOMES[t[2]][3]}f}{OUTCOMES[t[2]][1]}" for t in tr[:3]) + ".)"
        else:
            txt = (f"No reliable after-effect of {elabel} on any sleep or recovery metric {('the next three nights' if kind == 'day' else 'that night or the next')}"
                   f" once slow trends are removed (largest: {olabel} {when} {eff.diff:+.{nd}f}{unit}, {fmt_ci(eff.ci, nd, unit)}, {n_text}).")
            conf = "null"
        details = []
        for t in sorted(rows, key=lambda t: (t[1], t[2])):
            e = t[3]
            ol, un, _, d_ = OUTCOMES[t[2]]
            flag = "*" if (e.q is not None and e.q < 0.10 and e.ci_excludes_zero()) else " "
            details.append(f"{flag} lag {t[1]}: {ol} {e.diff:+.{d_}f}{un} [{e.ci[0]:+.{d_}f}, {e.ci[1]:+.{d_}f}] raw {t[4]:.{d_}f} vs {t[5]:.{d_}f} n={e.n_exp}/{e.n_ctl} {fmt_q(e.q)}")
        findings.append(Finding(
            id=f"lag_{ename}", module="lagged",
            title=f"{elabel[0].upper() + elabel[1:]} -> {olabel} {when}" if sig_head else f"{elabel[0].upper() + elabel[1:]}: no after-effect",
            text=txt, confidence=conf, effect=eff, n_text=n_text, q=eff.q,
            direction=("good" if good else "bad") if conf != "null" else "neutral",
            actionable=ename in ("late_bed", "very_late_bed", "evening_run", "late_social", "short_night", "high_day_stress", "long_run", "hard_run", "nap", "long_night"),
            details=details,
            chart={"type": "lagbars", "exposure": elabel, "kind": kind,
                   "cells": {f"{l}:{o}": (e.diff, e.ci, e.q, OUTCOMES[o][0], OUTCOMES[o][1]) for (l, o), e in table[ename]["cells"].items()}},
            extra={"lag": lag, "outcome": ocol}))

    if rev is not None:
        findings.append(Finding(
            id="lag_reverse_check", module="lagged", title="Reverse-causation check: the night BEFORE a run",
            text=(f"The night before a run day scores {rev.diff:+.1f} pts relative to the night before a rest day "
                  f"({fmt_ci(rev.ci)}, n={rev.n_exp}/{rev.n_ctl}). "
                  + ("You tend to run after good nights, so any same-day 'runs help sleep' story is reverse causation; the lag table joins runs to the NEXT night."
                     if rev.ci_excludes_zero() and rev.diff > 0 else
                     "No strong 'run after a good night' selection effect, so the next-night comparisons are not badly confounded by it.")),
            confidence="info", effect=rev, direction="neutral"))
    return findings, {"exposures": {k: v[0] for k, v in exposures.items()}, "table": table}

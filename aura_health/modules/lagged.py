"""Module: lagged exposure -> recovery effects + post-run recovery curve."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..findings import Finding, SkippedModule, fmt_ci, fmt_q
from ..stats import bh_fdr, compare, confidence

OUTCOMES: dict[str, tuple[str, str, bool, int]] = {
    "score": ("sleep score", " pts", True, 1),
    "hrv": ("overnight HRV", " ms", True, 1),
    "rhr": ("resting HR", " bpm", False, 1),
    "deep_min": ("deep sleep", " min", True, 0),
    "rem_min": ("REM sleep", " min", True, 0),
    "awake_min": ("awake time", " min", False, 0),
    "sleep_stress": ("sleep stress", "", False, 1),
    "resp_avg": ("overnight respiration", " /min", False, 1),
    "bb_change": ("Body Battery recharge", " pts", True, 0),
    "asleep_h": ("asleep time", " h", True, 2),
}

TRIVIAL_SAME_NIGHT = frozenset({"score", "deep_min", "rem_min", "awake_min", "bb_change", "asleep_h"})
WHEN = {0: "that same night", 1: "the following night", 2: "two nights later", 3: "three nights later"}


def _q(df: pd.DataFrame, col: str, q: float, mask: pd.Series) -> float | None:
    if col not in df.columns:
        return None
    v = pd.to_numeric(df.loc[mask, col], errors="coerce").dropna()
    return float(v.quantile(q)) if len(v) >= 20 else None


def build_exposures(df: pd.DataFrame, mask: pd.Series) -> dict[str, tuple[str, pd.Series, str]]:
    ex: dict[str, tuple[str, pd.Series, str]] = {}
    if "run_n" in df.columns and (df["run_n"] > 0).sum() >= 6:
        rd = df["run_n"] > 0
        ex["run"] = ("a run day", rd.astype(float), "day")
        if (rd & mask).sum() >= 15 and "run_miles" in df.columns:
            q75_mi = float(df.loc[rd & mask, "run_miles"].quantile(0.75))
            if q75_mi > 0:
                ex["long_run"] = (
                    f"a long run (>= {q75_mi:.1f} mi)",
                    pd.Series(np.where(rd, (df["run_miles"] >= q75_mi).astype(float), 0.0), index=df.index),
                    "day",
                )
        if "run_evening" in df.columns and (df["run_evening"] > 0).sum() >= 6:
            ex["evening_run"] = ("an evening run (finishing after 6 PM)", (df["run_evening"] > 0).astype(float), "day")

    q75_steps = _q(df, "day_steps", 0.75, mask)
    if q75_steps:
        ex["high_steps"] = (
            f"a high-step day (>= {q75_steps:,.0f} steps)",
            (df["day_steps"] >= q75_steps).astype(float).where(df["day_steps"].notna()),
            "day",
        )
    q75_str = _q(df, "day_stress_avg", 0.75, mask)
    if q75_str:
        ex["high_day_stress"] = (
            f"a high-stress day (daytime stress >= {q75_str:.0f})",
            (df["day_stress_avg"] >= q75_str).astype(float).where(df["day_stress_avg"].notna()),
            "day",
        )
    if "late_bed" in df.columns and (df["late_bed"] == 1).sum() >= 6:
        ex["late_bed"] = ("a bedtime after midnight", df["late_bed"], "night")
    if "very_late_bed" in df.columns and (df["very_late_bed"] == 1).sum() >= 6:
        ex["very_late_bed"] = ("a bedtime after 1:30 AM", df["very_late_bed"], "night")

    dur_col = "in_bed_h" if "in_bed_h" in df.columns else ("asleep_h" if "asleep_h" in df.columns else None)
    if dur_col and df[dur_col].notna().sum() >= 20:
        short = (df[dur_col] < 6.5).astype(float).where(df[dur_col].notna())
        if (short == 1).sum() >= 6:
            ex["short_night"] = ("a short night (< 6.5 h)", short, "night")
    return ex


def run(df: pd.DataFrame) -> tuple[list[Finding], dict]:
    if df is None or df.empty:
        return [], {"skipped": SkippedModule("lagged", "Delayed effects", "No data available.", ["sleep", "hrv"])}

    avail_outcomes = [c for c in OUTCOMES if f"{c}_dev" in df.columns and df[f"{c}_dev"].notna().sum() >= 25]
    if not avail_outcomes:
        return [], {
            "skipped": SkippedModule(
                "lagged",
                "Delayed effects",
                "Needs at least 25 nights of sleep or HRV data to test day-to-night recovery lags.",
                ["sleep or hrv"],
            )
        }

    mask = df["clean_home"].astype(bool)
    exposures = build_exposures(df, mask)
    if not exposures:
        return [], {
            "skipped": SkippedModule(
                "lagged",
                "Delayed effects",
                "No qualifying daytime or bedtime exposures with enough occurrences yet.",
                ["activities or steps or bedtime"],
            )
        }

    tests = []
    for ename, (elabel, eser, kind) in exposures.items():
        eser = pd.Series(np.asarray(eser, float), index=df.index)
        lags = (1, 2, 3) if kind == "day" else (0, 1)
        for lag in lags:
            x = eser.shift(lag)
            ok = (mask & mask.shift(lag, fill_value=False)) if lag else mask
            for ocol in avail_outcomes:
                dcol = ocol + "_dev"
                y = df[dcol].where(ok)
                xe = x.where(ok)
                eff = compare(y.to_numpy(dtype=float), xe.to_numpy(dtype=float))
                if eff is None:
                    continue
                raw = pd.to_numeric(df[ocol], errors="coerce").where(ok)
                tests.append((ename, lag, ocol, eff, float(raw[xe == 1].mean()), float(raw[xe == 0].mean())))

    qs = bh_fdr([t[3].p for t in tests])
    for t, q in zip(tests, qs):
        t[3].q = q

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
        pick = max(sig_head or [t for t in rows if eligible(t)] or rows, key=lambda t: abs(t[3].g or 0.0))
        _, lag, ocol, eff, r_exp, r_ctl = pick
        olabel, unit, good_hi, nd = OUTCOMES[ocol]
        conf = confidence(eff) if sig_head else "null"
        when = WHEN[lag]
        good = (eff.diff > 0) == good_hi
        n_text = f"n={eff.n_exp} vs {eff.n_ctl} clean home nights"

        if sig_head:
            txt = (
                f"After {elabel}, your {olabel} {when} is {eff.diff:+.{nd}f}{unit} versus nights without it "
                f"(baseline-adjusted; raw averages {r_exp:.{nd}f} vs {r_ctl:.{nd}f}{unit}). "
                f"{n_text}; {fmt_ci(eff.ci, nd, unit)}; {fmt_q(eff.q)}."
            )
        else:
            txt = (
                f"No reliable after-effect of {elabel} on recovery {('over the next 3 nights' if kind == 'day' else 'that night or the next')} "
                f"(largest: {olabel} {when} {eff.diff:+.{nd}f}{unit}, {fmt_ci(eff.ci, nd, unit)}, {n_text})."
            )

        details = [
            f"{'*' if (t[3].q is not None and t[3].q < 0.10 and t[3].ci_excludes_zero()) else ' '} "
            f"lag {t[1]}: {OUTCOMES[t[2]][0]} {t[3].diff:+.{OUTCOMES[t[2]][3]}f}{OUTCOMES[t[2]][1]} "
            f"[{t[3].ci[0]:+.{OUTCOMES[t[2]][3]}f}, {t[3].ci[1]:+.{OUTCOMES[t[2]][3]}f}] {fmt_q(t[3].q)}"
            for t in sorted(rows, key=lambda t: (t[1], t[2]))
        ]
        findings.append(
            Finding(
                id=f"lag_{ename}",
                module="lagged",
                title=f"{elabel[0].upper() + elabel[1:]} -> {olabel} {when}" if sig_head else f"{elabel[0].upper() + elabel[1:]}: no after-effect",
                text=txt,
                confidence=conf,
                effect=eff,
                n_text=n_text,
                q=eff.q,
                direction=("good" if good else "bad") if conf != "null" else "neutral",
                actionable=ename in ("late_bed", "very_late_bed", "evening_run", "short_night", "high_day_stress", "long_run"),
                details=details,
                chart={
                    "type": "lagbars",
                    "exposure": elabel,
                    "kind": kind,
                    "cells": {f"{l}:{o}": (e.diff, e.ci, e.q, OUTCOMES[o][0], OUTCOMES[o][1]) for (l, o), e in table[ename]["cells"].items()},
                },
                extra={"lag": lag, "outcome": ocol},
            )
        )

    # Post-run recovery curve summary (long_run or run across nights +1..+3)
    curve_key = "long_run" if "long_run" in table else ("run" if "run" in table else None)
    if curve_key:
        rec_metric = "hrv" if "hrv_dev" in df.columns else ("rhr" if "rhr_dev" in df.columns else avail_outcomes[0])
        cells = table[curve_key]["cells"]
        pts = [(lag, cells[(lag, rec_metric)]) for lag in (1, 2, 3) if (lag, rec_metric) in cells]
        if len(pts) >= 2:
            ol, unit, good_hi, nd = OUTCOMES[rec_metric]
            peak_lag, peak_eff = max(pts, key=lambda kv: kv[1].diff if good_hi else -kv[1].diff)
            dip_lag, dip_eff = min(pts, key=lambda kv: kv[1].diff if good_hi else -kv[1].diff)
            summary = "; ".join(f"night +{l}: {e.diff:+.{nd}f}{unit}" for l, e in pts)
            findings.append(
                Finding(
                    id="lag_run_recovery_curve",
                    module="lagged",
                    title="Post-run recovery curve",
                    text=(
                        f"After {table[curve_key]['label']}, your {ol} trajectory is {summary}. "
                        f"Biggest dip sits on night +{dip_lag} ({dip_eff.diff:+.{nd}f}{unit}) and rebound peaks at night +{peak_lag} ({peak_eff.diff:+.{nd}f}{unit})."
                    ),
                    confidence="info",
                    direction="neutral",
                    actionable=True,
                    details=[f"Night +{l}: {e.diff:+.{nd}f}{unit} ({fmt_ci(e.ci, nd, unit)}, {fmt_q(e.q)})" for l, e in pts],
                )
            )

    return findings, {"exposures": {k: v[0] for k, v in exposures.items()}, "table": table}

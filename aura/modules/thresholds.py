"""Module: personal thresholds via one-breakpoint (hinge) fits + binned tables.

Each pair is (x, y, when): same-night pairs (time in bed -> score) or lagged pairs (weekly mileage
through day D -> HRV on the night ending D+1). Clean home rows only. A threshold is only
reported when the bend beats a straight line by BIC and the slopes differ in a way that matters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..findings import Finding
from ..stats import bh_fdr, binned, hinge_fit, spearman_block

PAIRS = [
    # x col, x label, unit, y col, y label, y unit, lag (0 same night; 1 = x on day D -> y on night D+1), good_hi
    ("in_bed_h", "time in bed", "h", "score", "sleep score", "pts", 0, True),
    ("in_bed_h", "time in bed", "h", "awake_min", "awake minutes", "min", 0, False),
    ("in_bed_h", "time in bed", "h", "rem_min", "REM", "min", 0, True),
    ("in_bed_h", "time in bed", "h", "hrv", "overnight HRV", "ms", 0, True),
    ("bed_h18", "bedtime", "h after 18:00", "score", "sleep score", "pts", 0, True),
    ("bed_h18", "bedtime", "h after 18:00", "hrv", "overnight HRV", "ms", 0, True),
    ("bed_h18", "bedtime", "h after 18:00", "rem_min", "REM", "min", 0, True),
    # lagged pairs use the *_dev outcome (deviation from own trailing 4-week median) so slow regime
    # drift ("fit months have high HRV and high mileage") cannot pose as a dose-response
    ("run_miles_7d", "7-day running mileage", "mi", "hrv_dev", "next-night HRV (vs 4-wk baseline)", "ms", 1, True),
    ("run_miles_7d", "7-day running mileage", "mi", "rhr_dev", "next-night resting HR (vs 4-wk baseline)", "bpm", 1, False),
    ("run_miles_7d", "7-day running mileage", "mi", "score_dev", "next-night sleep score (vs 4-wk baseline)", "pts", 1, True),
    ("day_steps", "daily steps", "steps", "score_dev", "next-night sleep score (vs 4-wk baseline)", "pts", 1, True),
    ("day_steps", "daily steps", "steps", "deep_min_dev", "next-night deep sleep (vs 4-wk baseline)", "min", 1, True),
    ("day_stress_avg", "daytime stress", "", "hrv_dev", "next-night HRV (vs 4-wk baseline)", "ms", 1, True),
]

BINS = {
    "in_bed_h": ([0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 24], ["<6.5h", "6.5-7", "7-7.5", "7.5-8", "8-8.5", "8.5-9", "9-9.5", ">9.5h"]),
    "bed_h18": ([0, 4, 4.5, 5, 5.5, 6, 6.5, 7, 24], ["<22:00", "22:00", "22:30", "23:00", "23:30", "00:00", "00:30", ">01:00"]),
    "run_miles_7d": ([0, 0.1, 10, 15, 20, 25, 30, 200], ["0", "<10", "10-15", "15-20", "20-25", "25-30", "30+"]),
    "day_steps": ([0, 5000, 8000, 11000, 14000, 18000, 100000], ["<5k", "5-8k", "8-11k", "11-14k", "14-18k", "18k+"]),
    "day_stress_avg": ([0, 20, 25, 30, 35, 40, 100], ["<20", "20-25", "25-30", "30-35", "35-40", "40+"]),
}


def _clock(h18: float) -> str:
    h = (h18 + 18) % 24
    return f"{int(h):02d}:{int(round((h % 1) * 60)):02d}"


def run(df: pd.DataFrame) -> tuple[list[Finding], dict]:
    mask = df["clean_home"].astype(bool)
    findings, charts = [], {}
    pvals, items = [], []
    for xcol, xlab, xunit, ycol, ylab, yunit, lag, good_hi in PAIRS:
        if xcol not in df or ycol not in df:
            continue
        x = df[xcol].where(mask)
        y = df[ycol].where(mask)
        if lag:
            x = x.shift(lag)              # x on day D sits next to y on night D+1
            x = x.where(mask.shift(lag, fill_value=False))
        if xcol == "run_miles_7d":
            x = x.where(x > 0)            # zero-mileage weeks are a different regime (not running at all)
        fit = hinge_fit(x.values, y.values)
        rho = spearman_block(x.values, y.values)
        if rho is None:
            continue
        edges, labels = BINS[xcol]
        bins = binned(x.values, y.values, edges, labels)
        items.append((xcol, xlab, xunit, ycol, ylab, yunit, lag, good_hi, fit, rho, bins))
        pvals.append(rho["p"])
    qs = bh_fdr(pvals)
    for (xcol, xlab, xunit, ycol, ylab, yunit, lag, good_hi, fit, rho, bins), q in zip(items, qs):
        n = rho["n"]
        rho_txt = f"Spearman rho {rho['rho']:+.2f} (95% CI {rho['ci'][0]:+.2f} to {rho['ci'][1]:+.2f}), n={n}" if rho["ci"][0] is not None else f"rho {rho['rho']:+.2f}, n={n}"
        has_bend = fit is not None and fit["bic_gain"] > 2.0 and abs(fit["slope_below"] - fit["slope_above"]) > 0.15 * (np.nanstd(df[ycol]) / max(np.nanstd(df[xcol]), 1e-9))
        assoc = q is not None and q < 0.10 and rho["ci"][0] is not None and (rho["ci"][0] > 0 or rho["ci"][1] < 0)
        if has_bend:
            b = fit["break"]
            b_txt = _clock(b) if xcol == "bed_h18" else (f"{b:,.0f}" if xcol == "day_steps" else f"{b:.1f}")
            lo, hi = fit["break_ci"]
            ci_txt = (f"{_clock(lo)}-{_clock(hi)}" if xcol == "bed_h18" else f"{lo:,.0f}-{hi:,.0f}" if xcol == "day_steps" else f"{lo:.1f}-{hi:.1f}") if lo is not None else "n/a"
            unit_per = (f"{yunit} per hour later" if xcol == "bed_h18" else f"{yunit} per 1,000 steps" if xcol == "day_steps"
                        else f"{yunit} per {xunit}" if xunit else f"{yunit} per point")
            scale = 1000.0 if xcol == "day_steps" else 1.0
            where = f"{b_txt}" if xcol in ("bed_h18", "day_steps") else f"{b_txt} {xunit}"
            txt = (f"{ylab[0].upper() + ylab[1:]} vs {xlab}: the relationship bends at about {where} "
                   f"(90% bootstrap range {ci_txt}). Below it the slope is {fit['slope_below'] * scale:+.1f} {unit_per}; above it "
                   f"{fit['slope_above'] * scale:+.1f} {unit_per}. n={n} clean home nights; the bend beats a straight line (BIC gain {fit['bic_gain']:.1f}). {rho_txt}.")
            conf = "medium" if (n >= 60 and fit["bic_gain"] > 6) else "lead"
        elif assoc:
            s = fit["linear_slope"] if fit else np.nan
            per = ("hour later" if xcol == "bed_h18" else "1,000 steps" if xcol == "day_steps" else (xunit or "point"))
            s = s * (1000.0 if xcol == "day_steps" else 1.0)
            txt = (f"{ylab[0].upper() + ylab[1:]} changes steadily with {xlab} - no personal threshold, a slope of {s:+.2f} {yunit} per {per}. {rho_txt}; q={q:.2f}.")
            conf = "medium" if n >= 60 else "lead"
        else:
            txt = f"No threshold and no reliable association between {xlab} and {ylab} ({rho_txt}{', q=%.2f' % q if q is not None else ''})."
            conf = "null"
        # bin table in text
        bt = []
        for bn in bins:
            if bn["n"] >= 3 and bn["mean"] is not None:
                bt.append(f"{bn['bin']}: {bn['mean']:.1f}{yunit} (n={bn['n']})")
        findings.append(Finding(
            id=f"thr_{xcol}_{ycol}", module="thresholds", title=f"{xlab} -> {ylab}", text=txt, confidence=conf, q=q,
            direction="neutral", actionable=xcol in ("in_bed_h", "bed_h18", "run_miles_7d") and conf != "null",
            details=bt, chart={"type": "bins", "bins": bins, "xlab": xlab, "ylab": ylab, "yunit": yunit,
                               "break": fit["break"] if (fit and has_bend) else None},
            extra={"rho": rho, "fit": {k: v for k, v in (fit or {}).items() if k != "fit"}}))
    return findings, charts

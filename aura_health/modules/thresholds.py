"""Module: personal thresholds via one-breakpoint (hinge) fits + binned tables."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..findings import Finding, SkippedModule
from ..schema import fmt_clock
from ..stats import bh_fdr, binned, hinge_fit, spearman_block

PAIRS = [
    ("in_bed_h", "time in bed", "h", "score", "sleep score", "pts", 0),
    ("in_bed_h", "time in bed", "h", "hrv", "overnight HRV", "ms", 0),
    ("bed_h18", "bedtime", "h after 18:00", "score", "sleep score", "pts", 0),
    ("bed_h18", "bedtime", "h after 18:00", "hrv", "overnight HRV", "ms", 0),
    ("asleep_h", "asleep duration", "h", "hrv", "overnight HRV", "ms", 0),
    ("run_miles_7d", "7-day running mileage", "mi", "hrv_dev", "next-night HRV (vs baseline)", "ms", 1),
    ("run_miles_7d", "7-day running mileage", "mi", "rhr_dev", "next-night resting HR (vs baseline)", "bpm", 1),
    ("day_steps", "daily steps", "steps", "score_dev", "next-night sleep score (vs baseline)", "pts", 1),
    ("day_stress_avg", "daytime stress", "", "hrv_dev", "next-night HRV (vs baseline)", "ms", 1),
]

BINS = {
    "in_bed_h": ([0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 24], ["<6.5h", "6.5-7", "7-7.5", "7.5-8", "8-8.5", "8.5-9", "9-9.5", ">9.5h"]),
    "asleep_h": ([0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 24], ["<5.5h", "5.5-6", "6-6.5", "6.5-7", "7-7.5", "7.5-8", "8-8.5", ">8.5h"]),
    "bed_h18": ([0, 4, 4.5, 5, 5.5, 6, 6.5, 7, 24], ["<22:00", "22:00", "22:30", "23:00", "23:30", "00:00", "00:30", ">01:00"]),
    "run_miles_7d": ([0, 0.1, 10, 15, 20, 25, 30, 200], ["0", "<10", "10-15", "15-20", "20-25", "25-30", "30+"]),
    "day_steps": ([0, 5000, 8000, 11000, 14000, 18000, 100000], ["<5k", "5-8k", "8-11k", "11-14k", "14-18k", "18k+"]),
    "day_stress_avg": ([0, 20, 25, 30, 35, 40, 100], ["<20", "20-25", "25-30", "30-35", "35-40", "40+"]),
}


def run(df: pd.DataFrame) -> tuple[list[Finding], dict]:
    if df is None or df.empty:
        return [], {"skipped": SkippedModule("thresholds", "Personal thresholds", "No data available.", ["sleep", "hrv"])}

    mask = df["clean_home"].astype(bool)
    items = []
    pvals = []
    for xcol, xlab, xunit, ycol, ylab, yunit, lag in PAIRS:
        if xcol not in df.columns or ycol not in df.columns:
            continue
        x = pd.to_numeric(df[xcol], errors="coerce").where(mask)
        y = pd.to_numeric(df[ycol], errors="coerce").where(mask)
        if lag:
            x = x.shift(lag).where(mask.shift(lag, fill_value=False))
        if xcol == "run_miles_7d":
            x = x.where(x > 0)
        fit = hinge_fit(x.to_numpy(dtype=float), y.to_numpy(dtype=float))
        rho = spearman_block(x.to_numpy(dtype=float), y.to_numpy(dtype=float))
        if rho is None:
            continue
        edges, labels = BINS[xcol]
        bins = binned(x.to_numpy(dtype=float), y.to_numpy(dtype=float), edges, labels)
        items.append((xcol, xlab, xunit, ycol, ylab, yunit, lag, fit, rho, bins))
        pvals.append(rho["p"])

    if not items:
        return [], {
            "skipped": SkippedModule(
                "thresholds",
                "Personal thresholds",
                "Needs at least 25 clean nights with bedtime, sleep duration, or HRV data.",
                ["sleep", "hrv"],
            )
        }

    qs = bh_fdr(pvals)
    findings: list[Finding] = []
    for (xcol, xlab, xunit, ycol, ylab, yunit, lag, fit, rho, bins), q in zip(items, qs):
        n = rho["n"]
        rho_txt = (
            f"Spearman rho {rho['rho']:+.2f} (95% CI {rho['ci'][0]:+.2f} to {rho['ci'][1]:+.2f}), n={n}"
            if rho["ci"][0] is not None
            else f"rho {rho['rho']:+.2f}, n={n}"
        )
        y_std = float(np.nanstd(pd.to_numeric(df[ycol], errors="coerce")))
        x_std = float(np.nanstd(pd.to_numeric(df[xcol], errors="coerce")))
        has_bend = fit is not None and fit["bic_gain"] > 2.0 and abs(fit["slope_below"] - fit["slope_above"]) > 0.15 * (y_std / max(x_std, 1e-9))
        assoc = q is not None and q < 0.10 and rho["ci"][0] is not None and (rho["ci"][0] > 0 or rho["ci"][1] < 0)

        if has_bend:
            b = fit["break"]
            b_txt = (fmt_clock(b) or f"{b:.1f}") if xcol == "bed_h18" else (f"{b:,.0f}" if xcol == "day_steps" else f"{b:.1f}")
            lo, hi = fit["break_ci"]
            ci_txt = (
                f"{fmt_clock(lo)}-{fmt_clock(hi)}"
                if (xcol == "bed_h18" and lo is not None)
                else (f"{lo:.1f}-{hi:.1f}" if lo is not None else "n/a")
            )
            scale = 1000.0 if xcol == "day_steps" else 1.0
            unit_per = (
                f"{yunit} per hour later"
                if xcol == "bed_h18"
                else (f"{yunit} per 1,000 steps" if xcol == "day_steps" else f"{yunit} per {xunit or 'point'}")
            )
            where = b_txt if xcol in ("bed_h18", "day_steps") else f"{b_txt} {xunit}"
            txt = (
                f"{ylab[0].upper() + ylab[1:]} vs {xlab}: the relationship bends around {where} (90% range {ci_txt}). "
                f"Below it the slope is {fit['slope_below'] * scale:+.1f} {unit_per}; above it "
                f"{fit['slope_above'] * scale:+.1f} {unit_per}. n={n} nights; BIC gain {fit['bic_gain']:.1f}. {rho_txt}."
            )
            conf = "medium" if (n >= 60 and fit["bic_gain"] > 6) else "lead"
        elif assoc:
            s = (fit["linear_slope"] if fit else 0.0) * (1000.0 if xcol == "day_steps" else 1.0)
            per = "hour later" if xcol == "bed_h18" else ("1,000 steps" if xcol == "day_steps" else (xunit or "point"))
            txt = f"{ylab[0].upper() + ylab[1:]} shifts steadily with {xlab} ({s:+.2f} {yunit} per {per}). {rho_txt}; q={q:.2f}."
            conf = "medium" if n >= 60 else "lead"
        else:
            txt = f"No threshold or reliable association between {xlab} and {ylab} ({rho_txt}{', q=%.2f' % q if q is not None else ''})."
            conf = "null"

        bt = [f"{bn['bin']}: {bn['mean']:.1f}{yunit} (n={bn['n']})" for bn in bins if bn["n"] >= 3 and bn["mean"] is not None]
        findings.append(
            Finding(
                id=f"thr_{xcol}_{ycol}",
                module="thresholds",
                title=f"{xlab} -> {ylab}",
                text=txt,
                confidence=conf,
                q=q,
                direction="neutral",
                actionable=xcol in ("in_bed_h", "bed_h18", "run_miles_7d") and conf != "null",
                details=bt,
                chart={
                    "type": "bins",
                    "bins": bins,
                    "xlab": xlab,
                    "ylab": ylab,
                    "yunit": yunit,
                    "break": fit["break"] if (fit and has_bend) else None,
                },
                extra={"rho": rho},
            )
        )
    return findings, {}

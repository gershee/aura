"""Module: sleep architecture, awakenings by hour, and seasonal patterns."""
from __future__ import annotations

import pandas as pd

from ..findings import Finding, SkippedModule, fmt_ci, fmt_q
from ..schema import fmt_clock
from ..stats import bh_fdr, compare

METRICS = {
    "score": ("sleep score", "pts", True, 1),
    "in_bed_h": ("time in bed", "h", True, 2),
    "asleep_h": ("time asleep", "h", True, 2),
    "awake_min": ("awake minutes", "min", False, 0),
    "rem_min": ("REM", "min", True, 0),
    "deep_min": ("deep sleep", "min", True, 0),
    "hrv": ("overnight HRV", "ms", True, 1),
    "rhr": ("resting HR", "bpm", False, 1),
}


def run(df: pd.DataFrame, details: dict) -> tuple[list[Finding], dict]:
    if df is None or df.empty:
        return [], {"skipped": SkippedModule("sleeparch", "Sleep architecture", "No data available.", ["sleep"])}

    avail = [c for c in METRICS if c in df.columns and df[c].notna().sum() >= 35]
    if not avail:
        return [], {
            "skipped": SkippedModule(
                "sleeparch",
                "Sleep architecture",
                "Needs at least 35 nights of sleep metrics — connect Garmin Connect or import Apple Health / Health Connect.",
                ["sleep"],
            )
        }

    findings: list[Finding] = []
    mask = df["clean_home"].astype(bool)
    last = df["date"].max()
    recent = mask & (df["date"] > last - pd.Timedelta(days=28))
    base = mask & (df["date"] <= last - pd.Timedelta(days=28)) & (df["date"] > last - pd.Timedelta(days=393))

    if recent.sum() >= 7 and base.sum() >= 14:
        tests = []
        for col in avail:
            lab, unit, good_hi, nd = METRICS[col]
            y = pd.to_numeric(df[col], errors="coerce").where(recent | base)
            eff = compare(y.to_numpy(dtype=float), recent.where(recent | base).astype(float).to_numpy(dtype=float))
            if eff:
                tests.append((col, lab, unit, good_hi, nd, eff))
        qs = bh_fdr([t[5].p for t in tests])
        for t, q in zip(tests, qs):
            t[5].q = q
        sig = [t for t in tests if t[5].q is not None and t[5].q < 0.10 and t[5].ci_excludes_zero()]
        lines = [
            f"{'*' if (t[5].q is not None and t[5].q < 0.10 and t[5].ci_excludes_zero()) else ' '} "
            f"{t[1]}: last 28d {t[5].mean_exp:.{t[4]}f}{t[2]} vs prior baseline {t[5].mean_ctl:.{t[4]}f}{t[2]} "
            f"({t[5].diff:+.{t[4]}f}, {fmt_ci(t[5].ci, t[4], t[2])}, {fmt_q(t[5].q)})"
            for t in tests
        ]
        if sig:
            parts = [
                f"{t[1]} {t[5].diff:+.{t[4]}f}{t[2]} ({'better' if (t[5].diff > 0) == t[3] else 'worse'})"
                for t in sig
            ]
            txt = f"Versus your prior 12-month clean baseline, the last 28 nights differ in: {', '.join(parts)}."
        else:
            txt = "The last 28 clean home nights sit within noise of your prior baseline across sleep and recovery metrics."
        findings.append(
            Finding(
                id="arch_now_vs_base",
                module="sleeparch",
                title="Now vs your own baseline",
                text=txt,
                confidence="info",
                direction="neutral",
                details=lines,
            )
        )

    # Awakenings by clock hour (when timeline details exist)
    if details:
        home_h: dict[str, float] = {}
        n_home, last90_home, core_home = 0, 0.0, 0.0
        dd = df.set_index(df["date"].dt.strftime("%Y-%m-%d"))
        for d, det in details.items():
            if d not in dd.index or not det.get("mapping_ok", True):
                continue
            row = dd.loc[d]
            if row.get("away") == 1 or not row.get("clean_home"):
                continue
            n_home += 1
            last90_home += float(det.get("awk_last90_min") or 0.0)
            core_home += float(det.get("awk_core_min") or 0.0)
            for h, m in (det.get("awk_by_hour") or {}).items():
                home_h[h] = home_h.get(h, 0.0) + float(m)
        if n_home >= 10:
            order = [f"{h:02d}" for h in list(range(20, 24)) + list(range(0, 12))]
            hh = [(h, home_h.get(h, 0.0) / n_home) for h in order if home_h.get(h, 0.0) > 0]
            top = sorted(hh, key=lambda x: -x[1])[:3]
            share_last = 100.0 * last90_home / max(last90_home + core_home, 1e-9)
            top_txt = ", ".join(f"{h}:00 ({m:.1f} min)" for h, m in top) if top else "no clear clock peak"
            txt = (
                f"Across {n_home} clean home nights with minute-level timelines, mid-night waking averages "
                f"{core_home / n_home:.0f} min/night (clustering around {top_txt}). "
                f"Another {last90_home / n_home:.0f} min/night ({share_last:.0f}%) occurs in the final 90 minutes before waking."
            )
            findings.append(
                Finding(
                    id="arch_awakenings",
                    module="sleeparch",
                    title="When you wake at night",
                    text=txt,
                    confidence="info",
                    chart={"type": "hours", "hours": [x[0] for x in hh], "home": [round(x[1], 2) for x in hh], "n_home": n_home},
                )
            )

    # Seasonal check (when multiple seasons exist)
    seasons_present = [s for s in ("winter", "spring", "summer", "fall") if (mask & (df["season"] == s)).sum() >= 10]
    if len(seasons_present) >= 2:
        s_tests = []
        for season in seasons_present:
            is_s = (df["season"] == season).astype(float).where(mask)
            for col in ("score", "in_bed_h", "asleep_h", "hrv", "rhr"):
                if col not in avail:
                    continue
                eff = compare(pd.to_numeric(df[col], errors="coerce").where(mask).to_numpy(dtype=float), is_s.to_numpy(dtype=float))
                if eff:
                    s_tests.append((season, col, eff))
        qs = bh_fdr([t[2].p for t in s_tests])
        for t, q in zip(s_tests, qs):
            t[2].q = q
        sig = [t for t in s_tests if t[2].q is not None and t[2].q < 0.10 and t[2].ci_excludes_zero()]
        if sig:
            parts = [
                f"{season}: {METRICS[col][0]} {e.mean_exp:.{METRICS[col][3]}f}{METRICS[col][1]} vs {e.mean_ctl:.{METRICS[col][3]}f}{METRICS[col][1]} ({fmt_q(e.q)})"
                for season, col, e in sorted(sig, key=lambda t: -abs(t[2].g or 0))[:4]
            ]
            txt = "Seasonal pattern on clean home nights: " + "; ".join(parts) + "."
            conf = "medium"
        else:
            txt = "No seasonal difference survives FDR across your recorded seasons."
            conf = "null"
        findings.append(
            Finding(
                id="arch_season",
                module="sleeparch",
                title="Seasonal pattern",
                text=txt,
                confidence=conf,
                direction="neutral",
            )
        )

    return findings, {}

"""Module: regime shifts / changepoints across the whole record.

Binary segmentation on the 7-day rolling median of resting HR, overnight HRV, sleep score, time
in bed and weekly running mileage. Segments shorter than 28 days are not allowed. Every
changepoint is annotated with the event windows within a week of it, so a "shift" that is just a
trip or an illness is labelled as such instead of being sold as a new baseline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..findings import Finding
from ..stats import changepoints

SERIES = {  # col: (label, unit, good_hi)
    "rhr": ("resting HR", "bpm", False),
    "hrv": ("overnight HRV", "ms", True),
    "score": ("sleep score", "pts", True),
    "in_bed_h": ("time in bed", "h", True),
    "run_miles_7d": ("weekly running mileage", "mi", True),
    "day_steps": ("daily steps", "", True),
}


def _events_near(df: pd.DataFrame, i: int, days: int = 7) -> str:
    lo, hi = max(0, i - days), min(len(df) - 1, i + days)
    seg = df.iloc[lo:hi + 1]
    tags = set()
    for t in seg["ev_tags"].fillna(""):
        tags |= set(t.split(";")) - {""}
    if (seg["away"].fillna(0) == 1).any():
        tags.add("away")
    return ", ".join(sorted(tags))


def run(df: pd.DataFrame) -> tuple[list[Finding], dict]:
    findings, charts = [], {}
    for col, (lab, unit, good_hi) in SERIES.items():
        if col not in df:
            continue
        s = df[col].astype(float)
        if col == "run_miles_7d":
            roll = s
        else:
            roll = s.rolling(7, min_periods=4, center=True).median()
        filled = roll.interpolate(limit=10, limit_area="inside")
        ok = filled.notna().values
        if ok.sum() < 120:
            continue
        idx_map = np.where(ok)[0]
        y = filled.values[ok]
        cps = changepoints(y, min_seg=28, max_cp=8, penalty_mult=4.0)
        bounds = [0] + cps + [len(y)]
        segs = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            seg_vals = y[a:b]
            segs.append({"start": df["date"].iloc[idx_map[a]].date().isoformat(),
                         "end": df["date"].iloc[idx_map[b - 1]].date().isoformat(),
                         "mean": float(np.nanmean(seg_vals)), "n": int(b - a),
                         "raw_mean": float(df[col].iloc[idx_map[a]:idx_map[b - 1] + 1].mean())})
        shifts = []
        for k, cp in enumerate(cps):
            before, after = segs[k], segs[k + 1]
            d = after["mean"] - before["mean"]
            shifts.append({"date": df["date"].iloc[idx_map[cp]].date().isoformat(), "diff": d,
                           "before": before["mean"], "after": after["mean"],
                           "events": _events_near(df, int(idx_map[cp]))})
        charts[col] = {"type": "regimes", "label": lab, "unit": unit,
                       "dates": df["date"].iloc[idx_map].dt.strftime("%Y-%m-%d").tolist(),
                       "values": [round(float(v), 2) for v in y], "segments": segs, "shifts": shifts}
        if not shifts:
            txt = f"No sustained regime shift in {lab} over {len(y)} days - the long-run level is stable once trips and events are smoothed."
        else:
            cur = segs[-1]
            best = max(segs, key=lambda s: s["mean"] if good_hi else -s["mean"])
            parts = []
            for sh in shifts:
                arrow = "up" if sh["diff"] > 0 else "down"
                ev = f" (around: {sh['events']})" if sh["events"] else ""
                parts.append(f"{sh['date']}: {arrow} {abs(sh['diff']):.1f} {unit} to {sh['after']:.1f}{ev}")
            txt = (f"{lab[0].upper() + lab[1:]} has {len(shifts)} regime shift(s): " + "; ".join(parts) +
                   f". Current regime since {cur['start']}: {cur['mean']:.1f} {unit} (n={cur['n']} days). "
                   f"Best regime on record: {best['mean']:.1f} {unit} ({best['start']} to {best['end']}).")
        findings.append(Finding(id=f"reg_{col}", module="regimes", title=f"Regimes: {lab}", text=txt,
                                confidence="info", direction="neutral",
                                details=[f"{s['start']} -> {s['end']}: {s['mean']:.1f} {unit} (n={s['n']})" for s in segs],
                                chart=charts[col], extra={"segments": segs, "shifts": shifts}))
    return findings, charts

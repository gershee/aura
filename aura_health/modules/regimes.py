"""Module: long-term regime shifts / changepoints."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..findings import Finding, SkippedModule
from ..stats import changepoints

SERIES = {
    "rhr": ("resting HR", "bpm", False),
    "hrv": ("overnight HRV", "ms", True),
    "score": ("sleep score", "pts", True),
    "in_bed_h": ("time in bed", "h", True),
    "asleep_h": ("time asleep", "h", True),
    "run_miles_7d": ("weekly running mileage", "mi", True),
    "day_steps": ("daily steps", "", True),
}


def _events_near(df: pd.DataFrame, i: int, days: int = 7) -> str:
    lo, hi = max(0, i - days), min(len(df) - 1, i + days)
    seg = df.iloc[lo : hi + 1]
    tags = set()
    if "ev_tags" in seg:
        for t in seg["ev_tags"].fillna(""):
            tags |= set(str(t).split(";")) - {""}
    if "away" in seg and (seg["away"].fillna(0) == 1).any():
        tags.add("away")
    return ", ".join(sorted(tags))


def run(df: pd.DataFrame) -> tuple[list[Finding], dict]:
    if df is None or df.empty or len(df) < 80:
        return [], {
            "skipped": SkippedModule(
                "regimes",
                "Long-term regimes",
                "Needs at least 80 days of history to detect multi-week regime shifts.",
                ["80+ days of history"],
            )
        }

    findings: list[Finding] = []
    charts: dict = {}
    for col, (lab, unit, good_hi) in SERIES.items():
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().sum() < 80:
            continue
        roll = s if col == "run_miles_7d" else s.rolling(7, min_periods=4, center=True).median()
        filled = roll.interpolate(limit=10, limit_area="inside")
        ok = filled.notna().to_numpy()
        if ok.sum() < 75:
            continue
        idx_map = np.where(ok)[0]
        y = filled.to_numpy()[ok]
        cps = changepoints(y, min_seg=28, max_cp=6, penalty_mult=4.0)
        bounds = [0] + cps + [len(y)]
        segs = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            seg_vals = y[a:b]
            segs.append({
                "start": df["date"].iloc[idx_map[a]].date().isoformat(),
                "end": df["date"].iloc[idx_map[b - 1]].date().isoformat(),
                "mean": float(np.nanmean(seg_vals)),
                "n": int(b - a),
            })
        shifts = []
        for k, cp in enumerate(cps):
            before, after = segs[k], segs[k + 1]
            shifts.append({
                "date": df["date"].iloc[idx_map[cp]].date().isoformat(),
                "diff": after["mean"] - before["mean"],
                "before": before["mean"],
                "after": after["mean"],
                "events": _events_near(df, int(idx_map[cp])),
            })
        charts[col] = {
            "type": "regimes",
            "label": lab,
            "unit": unit,
            "dates": df["date"].iloc[idx_map].dt.strftime("%Y-%m-%d").tolist(),
            "values": [round(float(v), 2) for v in y],
            "segments": segs,
            "shifts": shifts,
        }
        if not shifts:
            txt = f"No sustained regime shift in {lab} over {len(y)} days — long-run baseline is steady."
        else:
            cur = segs[-1]
            best = max(segs, key=lambda s_item: s_item["mean"] if good_hi else -s_item["mean"])
            parts = [
                f"{sh['date']}: {'up' if sh['diff'] > 0 else 'down'} {abs(sh['diff']):.1f} {unit} to {sh['after']:.1f}"
                + (f" (around: {sh['events']})" if sh["events"] else "")
                for sh in shifts
            ]
            txt = (
                f"{lab[0].upper() + lab[1:]} shows {len(shifts)} regime {'shift' if len(shifts) == 1 else 'shifts'}: "
                + "; ".join(parts)
                + f". Current since {cur['start']}: {cur['mean']:.1f} {unit}; best segment: {best['mean']:.1f} {unit} ({best['start']}..{best['end']})."
            )
        findings.append(
            Finding(
                id=f"reg_{col}",
                module="regimes",
                title=f"Regimes: {lab}",
                text=txt,
                confidence="info",
                direction="neutral",
                details=[f"{s_item['start']} -> {s_item['end']}: {s_item['mean']:.1f} {unit} (n={s_item['n']})" for s_item in segs],
                chart=charts[col],
                extra={"segments": segs, "shifts": shifts},
            )
        )

    if not findings:
        return [], {
            "skipped": SkippedModule("regimes", "Long-term regimes", "Not enough continuous data for changepoint detection.", ["80+ days of metrics"])
        }
    return findings, charts

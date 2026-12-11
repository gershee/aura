"""Generalized autonomic early-warning score ("am I getting sick?").

Compares each night t against the user's own trailing clean-home baseline (t-45..t-3,
excluding travel/tagged windows with a 2-night gap so a slowly building illness cannot sit
inside its own baseline). Positive z = worse / more strained.
Not a medical device.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

# col: (label, sign (+1 = higher is worse), unit, MAD floor, fmt)
METRICS: dict[str, tuple[str, int, str, float, str]] = {
    "rhr": ("resting heart rate", +1, "bpm", 1.5, "{:.0f}"),
    "hrv": ("overnight HRV", -1, "ms", 4.0, "{:.0f}"),
    "resp_avg": ("breathing rate asleep", +1, "/min", 1.0, "{:.1f}"),
    "sleep_avg_hr": ("heart rate asleep", +1, "bpm", 1.5, "{:.0f}"),
    "sleep_stress": ("stress while asleep", +1, "", 3.0, "{:.0f}"),
    "score": ("sleep score", -1, "", 8.0, "{:.0f}"),
    "bb_change": ("overnight Body Battery charge", -1, "", 8.0, "{:+.0f}"),
}

CORE_SIGNALS = ("rhr", "hrv", "resp_avg", "sleep_avg_hr", "sleep_stress")
BASE_DAYS = 45
GAP_DAYS = 2
MIN_BASE = 14
EXCLUDE_TAGS = frozenset({"illness", "illness_like", "festival", "substance", "aftermath", "travel"})


def _usable_mask(df: pd.DataFrame) -> np.ndarray:
    tags = df["ev_tags"].fillna("").astype(str).str.split(";") if "ev_tags" in df else pd.Series([[] for _ in range(len(df))])
    bad_tag = tags.map(lambda ts: bool({t.strip() for t in ts if t.strip()} & EXCLUDE_TAGS)).to_numpy(dtype=bool)
    away = df["away"].fillna(0).to_numpy(dtype=bool) if "away" in df else np.zeros(len(df), dtype=bool)
    return ~(bad_tag | away)


def compute_zscores(df: pd.DataFrame, base_days: int = BASE_DAYS) -> pd.DataFrame:
    ok = _usable_mask(df)
    out = pd.DataFrame({"date": df["date"].values})
    for col, (_, sign, _, floor, _) in METRICS.items():
        if col not in df.columns:
            continue
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        z = np.full(len(v), np.nan)
        med = np.full(len(v), np.nan)
        for i in range(len(v)):
            lo, hi = max(0, i - base_days), i - GAP_DAYS
            if hi <= lo:
                continue
            b = v[lo:hi][ok[lo:hi]]
            b = b[~np.isnan(b)]
            if len(b) < MIN_BASE:
                continue
            m = float(np.median(b))
            med[i] = m
            if np.isnan(v[i]):
                continue
            s = max(float(1.4826 * np.median(np.abs(b - m))), floor)
            z[i] = sign * (v[i] - m) / s
        out[f"z_{col}"] = z
        out[f"usual_{col}"] = med
        out[col] = v

    core_cols = [f"z_{c}" for c in CORE_SIGNALS if f"z_{c}" in out.columns]
    if core_cols:
        zc = out[core_cols]
        out["n_strong"] = (zc >= 2.0).sum(axis=1)
        out["n_mod"] = (zc >= 1.5).sum(axis=1)
        out["n_sig"] = zc.notna().sum(axis=1)
    else:
        out["n_strong"] = 0
        out["n_mod"] = 0
        out["n_sig"] = 0
    return out


def non_illness_explanations(df: pd.DataFrame) -> list[str]:
    bed = pd.to_numeric(df["bed_h18"], errors="coerce").to_numpy(dtype=float) if "bed_h18" in df else np.full(len(df), np.nan)
    inbed = pd.to_numeric(df["in_bed_h"], errors="coerce").to_numpy(dtype=float) if "in_bed_h" in df else np.full(len(df), np.nan)
    prev_mi = pd.to_numeric(df["run_miles"], errors="coerce").shift(1).fillna(0.0).to_numpy(dtype=float) if "run_miles" in df else np.zeros(len(df))
    away = df["away"].fillna(0).to_numpy(dtype=bool) if "away" in df else np.zeros(len(df), dtype=bool)

    out: list[str] = []
    for i in range(len(df)):
        why: list[str] = []
        if not np.isnan(bed[i]) and bed[i] >= 7.0:
            why.append("late bedtime (1 AM+)")
        elif not np.isnan(inbed[i]) and inbed[i] < 5.0:
            why.append(f"short night ({inbed[i]:.1f} h in bed)")
        if prev_mi[i] >= 10.0:
            why.append(f"big run the day before ({prev_mi[i]:.0f} mi)")
        if away[i]:
            why.append("travel / different time zone")
        out.append("; ".join(why))
    return out


def assess_latest(df: pd.DataFrame) -> dict[str, Any]:
    """Assess the latest night with sleep/vitals data."""
    if df is None or df.empty:
        return {"level": "unavailable", "headline": "No data available", "text": "", "signals": []}

    available_core = [c for c in CORE_SIGNALS if c in df.columns and df[c].notna().sum() >= MIN_BASE + 3]
    if len(available_core) < 2:
        return {
            "level": "unavailable",
            "headline": "Health watch unavailable",
            "text": "Needs at least two overnight signals (e.g. resting HR + HRV) with 17+ nights of history.",
            "signals": [],
        }

    z = compute_zscores(df)
    expl = non_illness_explanations(df)

    valid_idx = np.where(z["n_sig"].to_numpy() >= 2)[0]
    if len(valid_idx) == 0:
        return {
            "level": "unavailable",
            "headline": "Building baseline",
            "text": "Need at least 14 clean nights before overnight health watch activates.",
            "signals": [],
        }

    idx = int(valid_idx[-1])
    n_strong = int(z.loc[idx, "n_strong"])
    n_mod = int(z.loc[idx, "n_mod"])
    prev_strong = int(z.loc[idx - 1, "n_strong"]) if idx > 0 else 0
    prev_mod = int(z.loc[idx - 1, "n_mod"]) if idx > 0 else 0
    has_ctx = bool(expl[idx])

    if n_strong >= 3 or (n_strong >= 2 and prev_strong >= 2):
        level = "likely"
    elif n_strong >= 2 and not has_ctx:
        level = "watch"
    elif n_strong >= 1 and n_mod >= 2:
        level = "watch"
    elif n_strong >= 2 and has_ctx:
        level = "watch"
    else:
        level = "clear"

    # Build signal summary list
    sig_details: list[str] = []
    for col in CORE_SIGNALS:
        zcol = f"z_{col}"
        if zcol not in z.columns:
            continue
        zv = z.loc[idx, zcol]
        if pd.isna(zv):
            continue
        label, _, unit, _, fmt = METRICS[col]
        val = z.loc[idx, col]
        med = z.loc[idx, f"usual_{col}"]
        if float(zv) >= 1.5:
            sig_details.append(f"{label} {fmt.format(val)}{unit} vs usual {fmt.format(med)}{unit} (z={zv:+.1f})")

    date_str = pd.Timestamp(df.loc[idx, "date"]).strftime("%Y-%m-%d")
    if level == "likely":
        headline = f"Likely fighting something ({date_str})"
        advice = "Take an easy rest day, hydrate, and protect tonight's sleep. Not a medical diagnosis."
    elif level == "watch":
        headline = f"Watch — a bit off your normal ({date_str})"
        advice = (
            f"Note: {expl[idx]}. Keep today lighter and re-check tomorrow morning."
            if has_ctx
            else "Keep training easy today and re-check tomorrow morning."
        )
    else:
        headline = f"Clear — overnight signals look normal ({date_str})"
        advice = "Your overnight vitals sit within your normal range."

    # Check if yesterday had a "watch" signal when today is likely
    if level == "likely" and prev_mod >= 1 and not sig_details:
        advice += " Elevated strain was already visible the night before."

    txt = headline + ". " + ("; ".join(sig_details) + ". " if sig_details else "") + advice
    return {
        "level": level,
        "date": date_str,
        "headline": headline,
        "text": txt,
        "signals": sig_details,
        "explanation": expl[idx],
        "advice": advice,
    }

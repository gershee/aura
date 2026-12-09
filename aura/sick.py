"""Aura — personal "am I getting sick?" score.

Per night t (wake date), every metric is compared with your own trailing baseline:
nights t-BASE..t-GAP-1 (a 2-night gap so a slowly building illness cannot sit inside its own
baseline), using only clean nights (not away, not a travel edge day, no festival / alcohol /
substance / aftermath / illness tag, not inside a labelled sick episode). Robust z = (x - median) / scale,
scale = max(1.4826 * MAD, FLOOR) so a quiet stretch cannot turn a 1-bpm wobble into z=5.
All z's are signed so that positive = "worse / more like being sick".

Rules are small and explainable; see rule_levels(). No fitting beyond picking a threshold from a short grid.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config

# col: (label, sign (+1 = higher is worse), unit, floor of the scale, fmt)
METRICS = {
    "rhr":               ("resting heart rate", +1, "bpm", 1.5, "{:.0f}"),
    "hrv":               ("overnight HRV", -1, "ms", 4.0, "{:.0f}"),
    "resp_avg":          ("breathing rate asleep", +1, "/min", 1.0, "{:.0f}"),
    "sleep_avg_hr":      ("heart rate asleep", +1, "bpm", 1.5, "{:.0f}"),
    "sleep_stress":      ("stress while asleep", +1, "", 3.0, "{:.0f}"),
    "score":             ("sleep score", -1, "", 8.0, "{:.0f}"),
    "bb_change":         ("overnight Body Battery charge", -1, "", 8.0, "{:+.0f}"),
    "spo2_below90_pct":  ("time with blood oxygen < 90%", +1, "%", 3.0, "{:.0f}"),
}
CORE5 = ["rhr", "hrv", "resp_avg", "sleep_avg_hr", "sleep_stress"]      # the v2 anomaly signals
V2_W = {"rhr": 1.0, "hrv": 1.0, "resp_avg": 0.8, "sleep_avg_hr": 0.8, "sleep_stress": 0.6}
BROAD = list(METRICS)
BASE = 45
GAP = 2
MIN_BASE = 14
EXCLUDE_TAGS = {"illness", "festival", "alcohol", "substance", "aftermath", "travel", "social_night", "illness_like"}


def load_labels() -> list[dict]:
    p = config.SICK_LABELS_PATH
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:  # noqa: BLE001
            return []
    return []


def load_tagged(daily: pd.DataFrame | None = None) -> pd.DataFrame:
    """daily.csv + event tags, using configured local .ics calendar only (no network)."""
    from . import events
    from .normalize import load_daily

    df = load_daily() if daily is None else daily
    evs = []
    if len(df):
        d0 = pd.to_datetime(df["date"]).min().date()
        d1 = pd.to_datetime(df["date"]).max().date()
        evs = events.fetch_calendar(d0, d1)
    cal = events.classify_calendar(evs) if evs else None
    tg = events.tag(df, calendar=cal)
    tg["ev_tags"] = tg["ev_tags"].fillna("")
    tg["cal_text"] = tg["cal_text"].fillna("") if "cal_text" in tg else ""
    return tg.sort_values("date").reset_index(drop=True)


def usable_mask(df: pd.DataFrame, labels: list[dict]) -> np.ndarray:
    tags = df["ev_tags"].fillna("").str.split(";")
    bad_tag = tags.map(lambda t: bool(set(t) & EXCLUDE_TAGS)).values
    away = df["away"].fillna(0).values.astype(bool)
    edge = df.get("travel_edge", pd.Series(0, index=df.index)).fillna(0).values.astype(bool)
    ds = df["date"].dt.strftime("%Y-%m-%d")
    in_lab = np.zeros(len(df), bool)
    for e in labels:
        in_lab |= ((ds >= e["start"]) & (ds <= e["end"])).values
    return ~(bad_tag | away | edge | in_lab)


def zscores(df: pd.DataFrame, labels: list[dict] | None = None, base: int = BASE) -> pd.DataFrame:
    labels = load_labels() if labels is None else labels
    ok = usable_mask(df, labels)
    out = pd.DataFrame({"date": df["date"].values})
    for col, (_, sign, _, floor, _) in METRICS.items():
        if col not in df:
            continue
        v = df[col].values.astype(float)
        z = np.full(len(v), np.nan)
        med = np.full(len(v), np.nan)
        for i in range(len(v)):
            lo, hi = max(0, i - base), i - GAP
            if hi <= lo:
                continue
            b = v[lo:hi][ok[lo:hi]]
            b = b[~np.isnan(b)]
            if len(b) < MIN_BASE:
                continue
            m = np.median(b)
            med[i] = m
            if np.isnan(v[i]):
                continue
            s = max(1.4826 * np.median(np.abs(b - m)), floor)
            z[i] = sign * (v[i] - m) / s
        out[f"z_{col}"] = z
        out[f"usual_{col}"] = med
        out[col] = v
    # composites
    zc = lambda cols: out[[f"z_{c}" for c in cols if f"z_{c}" in out]]
    z5 = zc(CORE5)
    w = np.array([V2_W[c[2:]] for c in z5.columns])
    m5 = ~np.isnan(z5.values)
    num = np.nansum(z5.values * w, axis=1)
    den = (m5 * w).sum(axis=1)
    out["v2comp"] = np.where(den >= 1.6, num / np.where(den == 0, np.nan, den), np.nan)
    zb = zc(BROAD).clip(-2, 5)
    out["broad"] = np.where(zb.notna().sum(axis=1) >= 3, zb.mean(axis=1), np.nan)
    out["n_strong"] = (zc(CORE5) >= 2.0).sum(axis=1)
    out["n_mod"] = (zc(CORE5) >= 1.5).sum(axis=1)
    out["n_sig"] = zc(CORE5).notna().sum(axis=1)
    # 2-night trends
    out["broad_2n"] = out["broad"].rolling(2, min_periods=2).mean()
    out["v2comp_2n"] = out["v2comp"].rolling(2, min_periods=2).mean()
    out["rhrhrv"] = zc(["rhr", "hrv"]).mean(axis=1)            # the two signals Garmin gets most right
    out["rhrhrv_2n"] = out["rhrhrv"].rolling(2, min_periods=2).mean()
    return out


# ---------------------------------------------------------------- rules
# each rule: name -> (description, fn(z_row_frame) -> level array 0 clear / 1 watch / 2 likely)
def _lvl(likely, watch):
    likely = np.asarray(likely, bool)
    watch = np.asarray(watch, bool)
    return np.where(likely, 2, np.where(watch, 1, 0))


def rule_levels(z: pd.DataFrame, name: str, t: float) -> np.ndarray:
    g = lambda c: z[c].fillna(-9).values
    if name == "R0_fixed_flags":      # fixed-threshold flag rule vs rolling median
        d = lambda c: (z[c] - z[f"usual_{c}"]).values
        f = ((d("rhr") >= 3).astype(int) + (d("hrv") <= -10) + (d("resp_avg") >= 2)
             + (d("sleep_stress") >= 12) + (d("score") <= -25))
        return _lvl(f >= t, f >= 1)
    if name == "R1_v2comp":           # v2 anomaly composite (the thing that produced the labels)
        return _lvl(g("v2comp") >= t, g("v2comp") >= t - 0.5)
    if name == "R2_count_strong":     # how many of the 5 core signals are >= 2 MADs off
        return _lvl(g("n_strong") >= t, g("n_mod") >= 1)
    if name == "R2w_count_strong":    # same 'likely' as R2, stricter 'watch' (1 strong + 1 moderate)
        return _lvl(g("n_strong") >= t, (g("n_strong") >= 1) & (g("n_mod") >= 2))
    if name == "R3_broad":            # mean of 8 clipped z's incl. sleep score, Body Battery, SpO2
        return _lvl(g("broad") >= t, g("broad") >= t - 0.5)
    if name == "R4_broad_or_trend":   # broad today, OR broad held >= t-0.5 two nights running
        return _lvl((g("broad") >= t) | (g("broad_2n") >= t - 0.5), g("broad") >= t - 0.75)
    if name == "R5_rhr_hrv":          # resting HR + HRV only (mean z), today or 2-night trend
        return _lvl((g("rhrhrv") >= t) | (g("rhrhrv_2n") >= t - 0.5), g("rhrhrv") >= t - 0.75)
    raise KeyError(name)


def explanations(df: pd.DataFrame) -> list[str]:
    """Non-illness reasons a night can look 'sick', using only what is known by that morning:
    last night's bedtime / time in bed, and the PREVIOUS day's run / late calendar evening / trip."""
    bed = df["bed_h18"].values if "bed_h18" in df else np.full(len(df), np.nan)
    inbed = df["in_bed_h"].values if "in_bed_h" in df else np.full(len(df), np.nan)
    prev_mi = df["run_miles"].shift(1).fillna(0).values
    prev_load = df["run_load"].shift(1).fillna(0).values
    prev_social = df["cal_late_social"].shift(1).fillna(0).values if "cal_late_social" in df else np.zeros(len(df))
    away = df["away"].fillna(0).values.astype(bool)
    edge = df.get("travel_edge", pd.Series(0, index=df.index)).fillna(0).values.astype(bool)
    tags = df["ev_tags"].fillna("").values
    out = []
    for i in range(len(df)):
        why = []
        if not np.isnan(bed[i]) and bed[i] >= 7.0:
            why.append("bedtime after 1 am")
        elif not np.isnan(inbed[i]) and inbed[i] < 5.0:
            why.append(f"short night ({inbed[i]:.1f} h in bed)")
        if prev_mi[i] >= 10:
            why.append(f"big run the day before ({prev_mi[i]:.0f} mi)")
        if prev_social[i]:
            why.append("late evening out the day before")
        if away[i] or edge[i]:
            why.append("travel / different time zone")
        t = set(tags[i].split(";")) & {"festival", "alcohol", "substance", "aftermath"}
        if t:
            why.append("tagged event (" + ", ".join(sorted(t)) + ")")
        out.append("; ".join(why))
    return out


def apply_context(lv: np.ndarray, expl: list[str], high: np.ndarray | None = None) -> np.ndarray:
    """An explained 'likely' night is downgraded to 'watch', unless it clears the high bar too
    (a late night alone rarely pushes every core signal far off at once)."""
    lv = lv.copy()
    has = np.array([bool(e) for e in expl])
    if high is not None:
        has &= ~high
    lv[(lv == 2) & has] = 1
    return lv


def persist2(lv: np.ndarray, high: np.ndarray) -> np.ndarray:
    """'likely' only if two 'likely' nights in a row, or one night above the high bar."""
    lv = lv.copy()
    prev = np.r_[0, lv[:-1]]
    single = (lv == 2) & (prev < 2) & ~high
    lv[single] = 1
    return lv


GRID = {
    "R0_fixed_flags": [2, 3],
    "R1_v2comp": [1.0, 1.25, 1.5, 2.0],
    "R2_count_strong": [2, 3],
    "R2w_count_strong": [2],
    "R3_broad": [0.75, 1.0, 1.25, 1.5, 2.0],
    "R4_broad_or_trend": [1.0, 1.25, 1.5, 2.0],
    "R5_rhr_hrv": [1.0, 1.5, 2.0, 2.5],
}


# ---------------------------------------------------------------- the chosen rule
CHOSEN = ("R2w_count_strong", 2, "ctx+2n")


def chosen_levels(z: pd.DataFrame, expl: list[str]) -> np.ndarray:
    """'Likely fighting something' = 3+ of the 5 core signals at least 2 MADs off your baseline,
    or 2+ of them on two nights in a row. A late night / big run / trip downgrades it to 'watch'
    unless 3+ are off. 'Watch' = 1 signal 2 MADs off plus another 1.5 MADs off."""
    name, t, _ = CHOSEN
    lv = rule_levels(z, name, t)
    high = rule_levels(z, name, t + 1) == 2
    lv = apply_context(lv, expl, high)
    return persist2(lv, high)

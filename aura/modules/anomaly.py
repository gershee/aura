"""Module: anomaly / illness-like detector.

Per night: robust z-scores of resting HR (up), overnight HRV (down), respiration (up), sleeping
HR (up), sleep stress (up) against the trailing 28 nights (that night excluded). Composite =
weighted mean of the available z's. Episodes = runs of composite >= 1.5 (2+ nights) or a single
night >= 2.5. Each episode is classified by what else was going on that night, in this order:
clock shift / travel, tagged event (festival, substance), late night or very short sleep, heavy
training the day before, otherwise "illness-like" (pattern consistent with the body fighting
something; NOT a diagnosis).

If confirmed illness windows are present in the user's events file, they are used as a
validation check to describe the illness fingerprint.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..findings import Finding

SIGNALS = {   # col: (label, sign (+1 means higher = worse), weight)
    "rhr": ("resting HR", +1, 1.0),
    "hrv": ("overnight HRV", -1, 1.0),
    "resp_avg": ("respiration", +1, 0.8),
    "sleep_avg_hr": ("sleeping HR", +1, 0.8),
    "sleep_stress": ("sleep stress", +1, 0.6),
}
BASE = 28
MIN_BASE = 14


def _trailing_z(s: pd.Series) -> pd.Series:
    vals = s.values.astype(float)
    out = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        if np.isnan(vals[i]):
            continue
        lo = max(0, i - BASE)
        b = vals[lo:i]
        b = b[~np.isnan(b)]
        if len(b) < MIN_BASE:
            continue
        med = np.median(b)
        mad = np.median(np.abs(b - med)) * 1.4826
        if mad == 0:
            mad = b.std() or 1.0
        out[i] = (vals[i] - med) / mad
    return pd.Series(out, index=s.index)


def composite(df: pd.DataFrame) -> pd.DataFrame:
    z = pd.DataFrame(index=df.index)
    for col, (lab, sign, w) in SIGNALS.items():
        if col in df:
            z[f"z_{col}"] = _trailing_z(df[col]) * sign
    cols = [c for c in z.columns]
    wts = np.array([SIGNALS[c[2:]][2] for c in cols])
    zv = z[cols].values
    m = ~np.isnan(zv)
    num = np.nansum(zv * wts, axis=1)
    den = (m * wts).sum(axis=1)
    z["composite"] = np.where(den >= 1.6, num / np.where(den == 0, np.nan, den), np.nan)   # need >= 2 signals
    z["n_signals"] = m.sum(axis=1)
    return z


def classify(row: pd.Series, prev: pd.Series | None) -> str:
    tags = set((row.get("ev_tags") or "").split(";")) - {""}
    if "illness" in tags:
        return "illness (confirmed)"
    if tags & {"festival", "alcohol", "substance"}:
        return "tagged event (" + ", ".join(sorted(tags & {"festival", "alcohol", "substance"})) + ")"
    if row.get("away") == 1 or row.get("travel_edge") == 1 or "travel" in tags:
        return "clock shift / travel"
    if (row.get("bed_h18") or 0) >= 7.0 or (row.get("in_bed_h") or 9) < 5.0:
        return "late night / very short sleep"
    if prev is not None and (prev.get("run_load") or 0) >= 300:
        return "heavy training the day before"
    return "illness-like"


def episodes(df: pd.DataFrame, z: pd.DataFrame) -> list[dict]:
    c = z["composite"].values
    eps, i, n = [], 0, len(c)
    while i < n:
        if not np.isnan(c[i]) and c[i] >= 1.5:
            j = i
            while j + 1 < n and not np.isnan(c[j + 1]) and c[j + 1] >= 1.2:
                j += 1
            peak_i = i + int(np.nanargmax(c[i:j + 1]))
            if (j - i + 1) >= 2 or c[peak_i] >= 2.5:
                row = df.iloc[peak_i]
                prev = df.iloc[peak_i - 1] if peak_i > 0 else None
                sig = []
                for col, (lab, sign, w) in SIGNALS.items():
                    zc = z.get(f"z_{col}")
                    if zc is not None and not np.isnan(zc.iloc[peak_i]):
                        base = df[col].iloc[max(0, peak_i - BASE):peak_i].median()
                        sig.append((lab, float(df[col].iloc[peak_i]), float(base), float(zc.iloc[peak_i])))
                # lead: first night of the run where composite >= 1.0
                k = i
                while k - 1 >= 0 and not np.isnan(c[k - 1]) and c[k - 1] >= 1.0:
                    k -= 1
                eps.append({"start": df["date"].iloc[k].date().isoformat(), "end": df["date"].iloc[j].date().isoformat(),
                            "peak": df["date"].iloc[peak_i].date().isoformat(), "peak_z": float(c[peak_i]),
                            "nights": int(j - k + 1), "class": classify(row, prev), "signals": sig,
                            "tags": _s(row.get("ev_tags")), "cal": _s(row.get("cal_text"))[:80]})
            i = j + 1
        else:
            i += 1
    return eps


def run(df: pd.DataFrame) -> tuple[list[Finding], dict]:
    z = composite(df)
    eps = episodes(df, z)
    illness_like = [e for e in eps if e["class"] == "illness-like"]
    findings = []
    # validation on any user-confirmed illness windows in events
    from .. import events as ev_mod
    illness_events = [w for w in ev_mod.load_events() if w.get("kind") == "illness" and w.get("start") and w.get("end")]
    v_txt = ""
    if illness_events:
        matched = []
        for w in illness_events:
            hit = [e for e in eps if e["start"] <= w["end"] and e["end"] >= w["start"]]
            if hit:
                matched.append((w, hit[0]))
        if matched:
            w, e = matched[-1]
            sig_txt = "; ".join(f"{lab} {v:.0f} vs {b:.0f} baseline (z {zz:+.1f})" for lab, v, b, zz in e["signals"])
            v_txt = (
                f"Validation: {len(matched)} of {len(illness_events)} confirmed illness window(s) were flagged "
                f"(latest: {w['start']} to {w['end']}, peak z {e['peak_z']:.1f} on {e['peak']}, first elevated night {e['start']}). "
                f"Fingerprint: {sig_txt}. "
            )
        else:
            v_txt = (
                f"Validation: none of the {len(illness_events)} confirmed illness window(s) in events.json "
                f"cleared the composite threshold — detector may need tuning. "
            )
    # current status
    last = z["composite"].dropna()
    cur = last.iloc[-3:] if len(last) else pd.Series(dtype=float)
    cur_txt = ""
    if len(cur):
        dates = df.loc[cur.index, "date"].dt.strftime("%b %d").tolist()
        cur_txt = "Last three nights: composite " + ", ".join(f"{d} {v:+.1f}" for d, v in zip(dates, cur.values)) + \
                  (" - nothing unusual." if cur.max() < 1.0 else " - elevated; watch the next night." if cur.max() < 1.5 else " - flagged.")
    n_ill = len(illness_like)
    span_days = int((df["date"].iloc[-1] - df["date"].iloc[0]).days) or 1
    years = span_days / 365.25
    recent = [e for e in illness_like if e["start"] >= (df["date"].iloc[-1] - pd.Timedelta(days=365)).strftime("%Y-%m-%d")]
    txt = (f"Over {years:.1f} years the detector found {len(eps)} autonomic-stress episodes; {n_ill} look illness-like "
           f"(resting HR up, HRV down, respiration/sleeping HR up, with no travel, late night, tagged event or hard run to explain them), "
           f"{len(recent)} in the last 12 months. Each is a pattern consistent with the body fighting something - not a diagnosis. {v_txt}{cur_txt}").strip()
    details = []
    for e in sorted(eps, key=lambda e: e["start"], reverse=True)[:40]:
        s = "; ".join(f"{lab} {v:.0f} (z{zz:+.1f})" for lab, v, b, zz in e["signals"][:4])
        details.append(f"{e['start']} -> {e['end']} ({e['nights']} n, peak z {e['peak_z']:.1f}) {e['class']}: {s}"
                       + (f" | cal: {e['cal']}" if e["cal"] else "") + (f" | tags: {e['tags']}" if e["tags"] else ""))
    findings.append(Finding(id="anom_summary", module="anomaly", title="Illness-like episodes (early-warning detector)",
                            text=txt, confidence="info", direction="neutral", details=details,
                            chart={"type": "composite", "dates": df["date"].dt.strftime("%Y-%m-%d").tolist(),
                                   "values": [None if np.isnan(v) else round(float(v), 2) for v in z["composite"].values],
                                   "episodes": eps}))
    # lead time on illness-like episodes: how many nights before the peak was the composite already >= 1?
    leads = [(pd.Timestamp(e["peak"]) - pd.Timestamp(e["start"])).days for e in illness_like]
    if leads:
        early = sum(1 for l in leads if l >= 1)
        # does the simple rule (RHR >= median+4 AND HRV <= 85% of median) fire before the peak night?
        hits = 0
        for e in illness_like:
            pk = df.index[df["date"] == pd.Timestamp(e["peak"])]
            if not len(pk):
                continue
            pk = int(pk[0])
            st = int(df.index[df["date"] == pd.Timestamp(e["start"])][0])
            fired = False
            for i in range(st, pk):           # nights strictly before the peak
                b_rhr = df["rhr"].iloc[max(0, i - BASE):i].median()
                b_hrv = df["hrv"].iloc[max(0, i - BASE):i].median()
                r, h = df["rhr"].iloc[i], df["hrv"].iloc[i]
                if not np.isnan(r) and not np.isnan(h) and not np.isnan(b_rhr) and not np.isnan(b_hrv) \
                        and r >= b_rhr + 4 and h <= 0.85 * b_hrv:
                    fired = True
                    break
            hits += int(fired)
        findings.append(Finding(id="anom_lead", module="anomaly", title="How much warning do you get?",
                                text=(f"In {early} of {len(leads)} illness-like episodes the composite was already elevated at least one night "
                                      f"before the worst night (median lead {np.median(leads):.0f} night(s)). A simple watch rule - resting HR "
                                      f">= 4 bpm above its 4-week median AND HRV down >= 15% the same night - fired before the peak in "
                                      f"{hits} of {len(leads)} episodes. "
                                      + ("That is a usable early signal: treat the next day as an easy day." if hits >= max(2, 0.5 * len(leads))
                                         else "That is not reliable enough to act on alone; use the composite chart instead.")),
                                confidence="info", direction="neutral", actionable=True))
    windows = [{"start": e["start"], "end": (pd.Timestamp(e["end"]) + pd.Timedelta(days=2)).strftime("%Y-%m-%d"),
                "kind": "illness_like", "label": f"illness-like episode (peak z {e['peak_z']:.1f})", "note": e["class"]}
               for e in illness_like]
    return findings, {"z": z, "episodes": eps, "illness_like_windows": windows}


def _s(v):
    """NaN-safe string (pandas gives float nan for empty text cells)."""
    return "" if v is None or (isinstance(v, float) and v != v) else str(v)

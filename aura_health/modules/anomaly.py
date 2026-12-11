"""Module: autonomic stress / illness-like early-warning episodes (generalized)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..findings import Finding, SkippedModule

SIGNALS = {
    "rhr": ("resting HR", +1, 1.0),
    "hrv": ("overnight HRV", -1, 1.0),
    "resp_avg": ("respiration", +1, 0.8),
    "sleep_avg_hr": ("sleeping HR", +1, 0.8),
    "sleep_stress": ("sleep stress", +1, 0.6),
}
BASE = 28
MIN_BASE = 14


def _trailing_z(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        if np.isnan(vals[i]):
            continue
        b = vals[max(0, i - BASE) : i]
        b = b[~np.isnan(b)]
        if len(b) < MIN_BASE:
            continue
        med = float(np.median(b))
        mad = float(np.median(np.abs(b - med)) * 1.4826) or (float(b.std()) or 1.0)
        out[i] = (vals[i] - med) / mad
    return pd.Series(out, index=s.index)


def composite(df: pd.DataFrame) -> pd.DataFrame:
    z = pd.DataFrame(index=df.index)
    for col, (_lab, sign, _w) in SIGNALS.items():
        if col in df.columns:
            z[f"z_{col}"] = _trailing_z(df[col]) * sign
    cols = list(z.columns)
    if not cols:
        z["composite"] = np.nan
        z["n_signals"] = 0
        return z
    wts = np.array([SIGNALS[c[2:]][2] for c in cols])
    zv = z[cols].to_numpy(dtype=float)
    m = ~np.isnan(zv)
    num = np.nansum(zv * wts, axis=1)
    den = (m * wts).sum(axis=1)
    z["composite"] = np.where(den >= 1.6, num / np.where(den == 0, np.nan, den), np.nan)
    z["n_signals"] = m.sum(axis=1)
    return z


def classify_episode(row: pd.Series, prev: pd.Series | None) -> str:
    tags = set(str(row.get("ev_tags") or "").split(";")) - {""}
    if "illness" in tags:
        return "tagged illness"
    if row.get("away") == 1 or "travel" in tags:
        return "clock shift / travel"
    bed_h18 = row.get("bed_h18")
    in_bed = row.get("in_bed_h")
    if (pd.notna(bed_h18) and float(bed_h18) >= 7.0) or (pd.notna(in_bed) and float(in_bed) < 5.0):
        return "late night / very short sleep"
    if prev is not None and pd.notna(prev.get("run_load")) and float(prev.get("run_load")) >= 300:
        return "heavy training the day before"
    return "illness-like"


def detect_episodes(df: pd.DataFrame, z: pd.DataFrame) -> list[dict]:
    c = z["composite"].to_numpy(dtype=float)
    eps, i, n = [], 0, len(c)
    while i < n:
        if not np.isnan(c[i]) and c[i] >= 1.5:
            j = i
            while j + 1 < n and not np.isnan(c[j + 1]) and c[j + 1] >= 1.2:
                j += 1
            peak_i = i + int(np.nanargmax(c[i : j + 1]))
            if (j - i + 1) >= 2 or c[peak_i] >= 2.5:
                row = df.iloc[peak_i]
                prev = df.iloc[peak_i - 1] if peak_i > 0 else None
                sig = []
                for col, (lab, _sign, _w) in SIGNALS.items():
                    zc = z.get(f"z_{col}")
                    if zc is not None and not np.isnan(zc.iloc[peak_i]):
                        base = pd.to_numeric(df[col].iloc[max(0, peak_i - BASE) : peak_i], errors="coerce").median()
                        sig.append((lab, float(df[col].iloc[peak_i]), float(base), float(zc.iloc[peak_i])))
                k = i
                while k - 1 >= 0 and not np.isnan(c[k - 1]) and c[k - 1] >= 1.0:
                    k -= 1
                eps.append({
                    "start": df["date"].iloc[k].date().isoformat(),
                    "end": df["date"].iloc[j].date().isoformat(),
                    "peak": df["date"].iloc[peak_i].date().isoformat(),
                    "peak_z": float(c[peak_i]),
                    "nights": int(j - k + 1),
                    "class": classify_episode(row, prev),
                    "signals": sig,
                })
            i = j + 1
        else:
            i += 1
    return eps


def run(df: pd.DataFrame) -> tuple[list[Finding], dict]:
    if df is None or df.empty:
        return [], {"skipped": SkippedModule("anomaly", "Health watch", "No data available.", ["rhr", "hrv"])}

    avail_sig = [c for c in SIGNALS if c in df.columns and df[c].notna().sum() >= 25]
    if len(avail_sig) < 2:
        return [], {
            "skipped": SkippedModule(
                "anomaly",
                "Health watch (early warning)",
                "Needs at least two overnight signals (e.g. resting HR + HRV) with 25+ nights.",
                ["rhr", "hrv"],
            )
        }

    z = composite(df)
    eps = detect_episodes(df, z)
    illness_like = [e for e in eps if e["class"] == "illness-like"]

    last = z["composite"].dropna()
    cur = last.iloc[-3:] if len(last) else pd.Series(dtype=float)
    cur_txt = ""
    if len(cur):
        dates = df.loc[cur.index, "date"].dt.strftime("%b %d").tolist()
        cur_txt = "Last 3 nights: " + ", ".join(f"{d} {v:+.1f}" for d, v in zip(dates, cur.values)) + (
            " (normal)." if cur.max() < 1.0 else " (watch)." if cur.max() < 1.5 else " (flagged)."
        )

    span_days = max(1, int((df["date"].iloc[-1] - df["date"].iloc[0]).days))
    txt = (
        f"Across {span_days} {'day' if span_days == 1 else 'days'}, the autonomic detector flagged "
        f"{len(eps)} strain {'episode' if len(eps) == 1 else 'episodes'}; "
        f"{len(illness_like)} had no travel, late-night, or heavy-training explanation (pattern consistent with "
        f"the body fighting something — not a medical diagnosis). {cur_txt}"
    )

    details = [
        f"{e['start']} -> {e['end']} ({e['nights']}n, peak z {e['peak_z']:.1f}) {e['class']}: "
        + "; ".join(f"{lab} {v:.0f} (z{zz:+.1f})" for lab, v, _b, zz in e["signals"][:4])
        for e in sorted(eps, key=lambda e: e["start"], reverse=True)[:25]
    ]

    findings = [
        Finding(
            id="anom_summary",
            module="anomaly",
            title="Autonomic early-warning episodes",
            text=txt,
            confidence="info",
            direction="neutral",
            details=details,
            chart={
                "type": "composite",
                "dates": df["date"].dt.strftime("%Y-%m-%d").tolist(),
                "values": [None if np.isnan(v) else round(float(v), 2) for v in z["composite"].values],
                "episodes": eps,
            },
        )
    ]

    leads = [(pd.Timestamp(e["peak"]) - pd.Timestamp(e["start"])).days for e in illness_like]
    if leads and "rhr" in df.columns and "hrv" in df.columns:
        early = sum(1 for lead_d in leads if lead_d >= 1)
        hits = 0
        for e in illness_like:
            pk_arr = df.index[df["date"] == pd.Timestamp(e["peak"])]
            st_arr = df.index[df["date"] == pd.Timestamp(e["start"])]
            if not len(pk_arr) or not len(st_arr):
                continue
            pk, st = int(pk_arr[0]), int(st_arr[0])
            fired = False
            for idx_i in range(st, pk):
                b_rhr = pd.to_numeric(df["rhr"].iloc[max(0, idx_i - BASE) : idx_i], errors="coerce").median()
                b_hrv = pd.to_numeric(df["hrv"].iloc[max(0, idx_i - BASE) : idx_i], errors="coerce").median()
                r, h = df["rhr"].iloc[idx_i], df["hrv"].iloc[idx_i]
                if pd.notna(r) and pd.notna(h) and pd.notna(b_rhr) and pd.notna(b_hrv) and r >= b_rhr + 4 and h <= 0.85 * b_hrv:
                    fired = True
                    break
            hits += int(fired)
        med_lead = int(round(float(np.median(leads))))
        findings.append(
            Finding(
                id="anom_lead",
                module="anomaly",
                title="Evening-before early warning",
                text=(
                    f"In {early} of {len(leads)} illness-like episodes, overnight signals were already elevated at least "
                    f"one night before the peak (median lead {med_lead} {'night' if med_lead == 1 else 'nights'}). A simple check "
                    f"(resting HR >= +4 bpm and HRV down >= 15%) fired early in {hits} of {len(leads)} episodes."
                ),
                confidence="info",
                direction="neutral",
                actionable=True,
            )
        )

    windows = [
        {
            "start": e["start"],
            "end": (pd.Timestamp(e["end"]) + pd.Timedelta(days=2)).strftime("%Y-%m-%d"),
            "kind": "illness_like",
        }
        for e in illness_like
    ]
    return findings, {"z": z, "episodes": eps, "illness_like_windows": windows}

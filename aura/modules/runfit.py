"""Module: run fitness trend (pace at fixed HR, efficiency factor, aerobic decoupling, mileage).

Optical wrist HR is the weak link, so every run first gets an HR-reliability verdict:
  - time to 90% of the session peak < 150 s with peak >= 175 (cardiac kinetics cannot do that from rest)
  - cadence lock: HR within 6 bpm of double cadence on > 50% of hard samples
  - average HR > 172 at a pace slower than 9:30/mi
HR-based fitness numbers (EF, pace@150, decoupling) use only reliable runs; pace/mileage numbers use all.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..findings import Finding

MI = 1609.344


def _load_detail(aid) -> tuple[list[dict] | None, list[dict] | None]:
    p = config.RAW / "activity_details" / f"{aid}.json.gz"
    if not p.exists():
        return None, None
    try:
        rec = json.load(gzip.open(p, "rt"))
    except Exception:  # noqa: BLE001
        return None, None
    det = rec.get("details", {}).get("data") if rec.get("details", {}).get("ok") else None
    spl = rec.get("splits", {}).get("data") if rec.get("splits", {}).get("ok") else None
    laps = (spl or {}).get("lapDTOs") if isinstance(spl, dict) else None
    return det, laps


def _series(det: dict) -> pd.DataFrame | None:
    descs = det.get("metricDescriptors") or []
    mets = det.get("activityDetailMetrics") or []
    if not descs or not mets:
        return None
    idx = {d.get("key"): d.get("metricsIndex") for d in descs}
    need = {"t": idx.get("sumDuration"), "hr": idx.get("directHeartRate"), "spd": idx.get("directSpeed"),
            "gas": idx.get("directGradeAdjustedSpeed"), "cad": idx.get("directDoubleCadence")}
    if need["t"] is None or need["hr"] is None or need["spd"] is None:
        return None
    rows = []
    for m in mets:
        v = m.get("metrics") or []
        def g(k):
            i = need[k]
            return v[i] if (i is not None and i < len(v) and isinstance(v[i], (int, float))) else np.nan
        rows.append((g("t"), g("hr"), g("spd"), g("gas"), g("cad")))
    df = pd.DataFrame(rows, columns=["t", "hr", "spd", "gas", "cad"]).dropna(subset=["t"])
    df["speed"] = df["gas"].where(df["gas"].notna() & (df["gas"] > 0), df["spd"])
    return df


def analyse_run(run: dict) -> dict:
    out = dict(run)
    out.update({"hr_ok": None, "hr_flags": [], "ef": None, "pace150": None, "decoupling": None, "n_samples": 0})
    det, laps = _load_detail(run["id"])
    if det is None:
        return out
    s = _series(det)
    if s is None or len(s) < 120:
        return out
    out["n_samples"] = len(s)
    flags = []
    hr = s["hr"].values
    hrv = hr[~np.isnan(hr)]
    if len(hrv) < 100:
        return out
    peak = np.nanmax(hr)
    t90 = s.loc[s["hr"] >= 0.9 * peak, "t"].min()
    if peak >= 175 and t90 is not None and not np.isnan(t90) and t90 < 150:
        flags.append(f"90% of peak HR ({peak:.0f}) reached in {t90:.0f}s")
    hard = s[(s["hr"] >= 160) & s["cad"].notna()]
    if len(hard) >= 60:
        close = (np.abs(hard["hr"] - hard["cad"]) <= 6).mean()
        if close > 0.5:
            flags.append(f"HR tracks cadence ({100 * close:.0f}% of hard samples within 6 bpm)")
    pace = run.get("pace_min_mi")
    if run.get("avg_hr") and pace and run["avg_hr"] > 172 and pace > 9.5:
        flags.append(f"avg HR {run['avg_hr']:.0f} at {int(pace)}:{int((pace % 1) * 60):02d}/mi")
    out["hr_flags"] = flags
    out["hr_ok"] = not flags
    # steady portion: after 5 min, moving, HR plausible
    st = s[(s["t"] >= 300) & (s["speed"] >= 1.5) & (s["hr"] >= 95) & (s["hr"] <= 200)].copy()
    if len(st) >= 300:
        out["ef"] = float(st["speed"].mean() / st["hr"].mean())                      # m/s per bpm
        band = st[(st["hr"] >= 145) & (st["hr"] <= 155)]
        if len(band) >= 240:                                                           # >= ~4 min at 1 Hz
            sp = float(band["speed"].median())
            out["pace150"] = (MI / sp) / 60 if sp > 0 else None
        dur = st["t"].max() - st["t"].min()
        if dur >= 40 * 60:
            mid = st["t"].min() + dur / 2
            a, b = st[st["t"] < mid], st[st["t"] >= mid]
            ef1, ef2 = a["speed"].mean() / a["hr"].mean(), b["speed"].mean() / b["hr"].mean()
            out["decoupling"] = float(100 * (ef1 - ef2) / ef1)
    return out


def _pace_txt(p):
    return f"{int(p)}:{int(round((p % 1) * 60)):02d}/mi" if p else "n/a"


def run(df: pd.DataFrame, runs: list[dict]) -> tuple[list[Finding], dict]:
    findings: list[Finding] = []
    if not runs:
        return findings, {}
    rows = [analyse_run(r) for r in runs]
    R = pd.DataFrame(rows)
    R["date"] = pd.to_datetime(R["date"])
    R = R.sort_values("date")
    outdoor = R[(~R["type"].str.contains("treadmill|indoor|trail|track", regex=True)) & (R["miles"] >= 2.0)]
    with_det = outdoor[outdoor["n_samples"] > 0]
    reliable = with_det[with_det["hr_ok"] == True]  # noqa: E712
    # --- mileage by year / recent weeks
    wk = df.set_index("date")["run_miles"].resample("W-SUN").sum()
    yr = df.set_index("date")["run_miles"].resample("YE").sum()
    last8 = wk.iloc[-8:]
    peak_wk = wk.idxmax()
    mileage_txt = (f"Weekly mileage, last 8 weeks: {', '.join(f'{v:.0f}' for v in last8.values)} mi. "
                   f"By year: {', '.join(f'{d.year}: {v:,.0f}' for d, v in yr.items())}. Peak week on record {wk.max():.0f} mi ({peak_wk.date()}). "
                   f"{len(R)} runs in total, {len(outdoor)} outdoor >= 2 mi.")
    findings.append(Finding(id="run_mileage", module="runfit", title="Running volume", text=mileage_txt, confidence="info",
                            chart={"type": "weekly", "dates": wk.index.strftime("%Y-%m-%d").tolist(), "values": [round(float(v), 1) for v in wk.values]}))
    # --- HR reliability
    if len(with_det):
        bad = with_det[with_det["hr_ok"] == False]  # noqa: E712
        recent = with_det[with_det["date"] >= with_det["date"].max() - pd.Timedelta(days=90)]
        rb = recent[recent["hr_ok"] == False]  # noqa: E712
        reasons = pd.Series([f for fl in bad["hr_flags"] for f in fl]).str.split(" (", regex=False).str[0].value_counts() if len(bad) else pd.Series(dtype=int)
        txt = (f"{len(bad)} of {len(with_det)} outdoor runs with HR data fail the optical-HR reliability checks "
               f"({100 * len(bad) / len(with_det):.0f}%); last 90 days: {len(rb)} of {len(recent)}. "
               + (f"Most common reason: {reasons.index[0]} ({reasons.iloc[0]} runs). " if len(reasons) else "")
               + "HR-based fitness numbers below use only the reliable runs; pace and mileage use all runs.")
        findings.append(Finding(id="run_hr_reliability", module="runfit", title="Is your running HR trustworthy?", text=txt,
                                confidence="info", direction="neutral",
                                details=[f"{r.date.date()} {r.miles:.1f} mi {_pace_txt(r.pace_min_mi)} avgHR {r.avg_hr:.0f}: {'; '.join(r.hr_flags)}"
                                         for r in bad.sort_values('date', ascending=False).head(15).itertuples()]))
    # --- efficiency factor trend (reliable runs only)
    ef = reliable.dropna(subset=["ef"])
    charts = {}
    if len(ef) >= 12:
        ef = ef.copy()
        ef["q"] = ef["date"].dt.to_period("Q")
        byq = ef.groupby("q").agg(ef=("ef", "median"), n=("ef", "size"), pace150=("pace150", "median"), pace=("pace_min_mi", "median"), hr=("avg_hr", "median"))
        byq = byq[byq["n"] >= 3]
        charts["ef"] = {"type": "scatter", "dates": ef["date"].dt.strftime("%Y-%m-%d").tolist(),
                        "values": [round(float(v) * 100, 2) for v in ef["ef"]], "label": "efficiency factor (m/s per bpm x100)"}
        if len(byq) >= 2:
            first, last = byq.iloc[0], byq.iloc[-1]
            best = byq["ef"].idxmax()
            ch = 100 * (last["ef"] - first["ef"]) / first["ef"]
            p150 = byq["pace150"].dropna()
            p_txt = (f" Pace at HR 145-155: {_pace_txt(p150.iloc[-1])} in {p150.index[-1]} vs {_pace_txt(p150.iloc[0])} in {p150.index[0]}." if len(p150) >= 2 else "")
            txt = (f"Aerobic efficiency (speed per heartbeat, reliable-HR runs only, n={len(ef)}): {last['ef'] * 100:.2f} in {last.name} "
                   f"vs {first['ef'] * 100:.2f} in {first.name} ({ch:+.0f}%). Best quarter: {best} ({byq.loc[best, 'ef'] * 100:.2f}, n={byq.loc[best, 'n']}).{p_txt} "
                   f"Higher = more speed for the same heart rate = fitter.")
            findings.append(Finding(id="run_ef_trend", module="runfit", title="Run fitness: speed per heartbeat", text=txt, confidence="info",
                                    direction="good" if ch > 3 else "bad" if ch < -3 else "neutral",
                                    details=[f"{q}: EF {r.ef * 100:.2f}  pace@150 {_pace_txt(r.pace150)}  median pace {_pace_txt(r.pace)}  HR {r.hr:.0f}  n={r.n}" for q, r in byq.iterrows()],
                                    chart=charts["ef"]))
    # --- decoupling
    dc = reliable.dropna(subset=["decoupling"])
    if len(dc) >= 5:
        rec = dc[dc["date"] >= dc["date"].max() - pd.Timedelta(days=180)]
        med = float(dc["decoupling"].median())
        share_hi = float((dc["decoupling"] > 5).mean())
        txt = (f"Aerobic decoupling on long (>= 40 min) reliable-HR runs, n={len(dc)}: median {med:+.1f}% "
               f"({100 * share_hi:.0f}% of runs above the 5% line that signals the aerobic system fading in the second half). "
               + (f"Last 6 months (n={len(rec)}): median {rec['decoupling'].median():+.1f}%." if len(rec) >= 3 else "")
               + " Under 5% = good aerobic durability for that distance; consistently above = extend easy volume before adding intensity, or check heat/hydration.")
        findings.append(Finding(id="run_decoupling", module="runfit", title="Aerobic durability (decoupling)", text=txt, confidence="info",
                                direction="good" if med < 5 else "bad",
                                details=[f"{r.date.date()} {r.miles:.1f} mi {_pace_txt(r.pace_min_mi)} HR {r.avg_hr:.0f}: {r.decoupling:+.1f}%" for r in dc.sort_values('date', ascending=False).head(12).itertuples()]))
    # --- pace trend without HR (comparable runs 3-8 mi outdoor)
    comp = outdoor[(outdoor["miles"] >= 3) & (outdoor["miles"] <= 8) & outdoor["pace_min_mi"].notna()].copy()
    if len(comp) >= 20:
        comp["half"] = comp["date"].dt.year.astype(str) + "-H" + ((comp["date"].dt.month > 6).astype(int) + 1).astype(str)
        byh = comp.groupby("half").agg(pace=("pace_min_mi", "median"), n=("pace_min_mi", "size"), cad=("cadence", "median"), vo2=("vo2max", "median"))
        byh = byh[byh["n"] >= 4]
        if len(byh) >= 2:
            txt = (f"Median pace on comparable outdoor runs (3-8 mi), by half-year: " +
                   "; ".join(f"{h}: {_pace_txt(r.pace)} (n={r.n})" for h, r in byh.iterrows()) + ". "
                   + (f"Garmin VO2max estimate: {byh['vo2'].dropna().iloc[0]:.0f} -> {byh['vo2'].dropna().iloc[-1]:.0f}." if byh["vo2"].notna().sum() >= 2 else "")
                   + " Pace alone mixes effort and fitness - read it with the efficiency trend above.")
            findings.append(Finding(id="run_pace_trend", module="runfit", title="Pace on comparable runs", text=txt, confidence="info",
                                    chart={"type": "bars_simple", "labels": list(byh.index), "values": [round(float(v), 2) for v in byh["pace"]], "ylab": "min/mi (lower = faster)"}))
    # --- training load vs sleep next night is covered by the lagged module; here: ramp risk (ACWR)
    if "acwr" in df:
        a = df.dropna(subset=["acwr"]).set_index("date")["acwr"]
        if len(a):
            hi = a[a > 1.5]
            last = a.iloc[-14:]
            findings.append(Finding(id="run_acwr", module="runfit", title="Training ramp (acute:chronic load)",
                                    text=(f"Acute:chronic load ratio (7-day / 28-day) over the last 2 weeks: median {last.median():.2f}, max {last.max():.2f}. "
                                          f"Days above 1.5 (ramping faster than the body has adapted to) in the whole record: {len(hi)}"
                                          + (f", most recently {hi.index[-1].date()}." if len(hi) else ".")
                                          + " Keep weekly increases under ~10-15% when the ratio sits above 1.3."),
                                    confidence="info", direction="bad" if last.max() > 1.5 else "neutral"))
    R_out = R.drop(columns=[c for c in R.columns if c in ("hr_flags",)])
    return findings, {"runs": R_out, "charts": charts}

"""Module: run fitness trend (HR-reliability filter, efficiency factor, pace at fixed HR, decoupling, ACWR)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ..findings import Finding, SkippedModule

MI = 1609.344


def _pace_txt(p: float | None) -> str:
    if p is None or (isinstance(p, float) and (math.isnan(p) or math.isinf(p))):
        return "n/a"
    total_sec = int(round(float(p) * 60.0))
    return f"{total_sec // 60}:{total_sec % 60:02d}/mi"


def analyse_run(run: dict[str, Any]) -> dict[str, Any]:
    """Evaluate HR reliability, efficiency factor, pace@150 bpm, and decoupling on a single run."""
    out = dict(run)
    out.update({
        "hr_ok": None,
        "hr_flags": [],
        "ef": None,
        "pace150": None,
        "decoupling": None,
        "n_samples": 0,
    })

    miles = float(run.get("miles") or 0.0)
    mins = float(run.get("min") or 0.0)
    if miles <= 0.2 or mins <= 2.0:
        return out

    pace = run.get("pace_min_mi")
    if pace is None or (isinstance(pace, float) and math.isnan(pace)):
        pace = mins / miles
        out["pace_min_mi"] = round(pace, 3)
    else:
        pace = float(pace)

    avg_hr = run.get("avg_hr")
    avg_hr_f = float(avg_hr) if (avg_hr is not None and not (isinstance(avg_hr, float) and math.isnan(avg_hr))) else None

    hr_stream = run.get("hr_stream")
    track_stream = run.get("track_stream")

    flags: list[str] = []
    if isinstance(hr_stream, list) and len(hr_stream) >= 120:
        hr_arr = np.asarray([float(v) for v in hr_stream if v is not None], dtype=float)
        out["n_samples"] = len(hr_arr)
        if len(hr_arr) >= 100:
            peak = float(np.nanmax(hr_arr))
            hits_90 = np.where(hr_arr >= 0.9 * peak)[0]
            if peak >= 175.0 and len(hits_90) > 0:
                t90_sec = float(hits_90[0]) * (mins * 60.0 / len(hr_arr))
                if t90_sec < 150.0:
                    flags.append(f"90% of peak HR ({peak:.0f}) reached in {t90_sec:.0f}s")
            if avg_hr_f is None:
                avg_hr_f = float(np.nanmean(hr_arr))
    elif isinstance(track_stream, list) and len(track_stream) >= 20:
        hrs = [float(p[2]) for p in track_stream if isinstance(p, (list, tuple)) and len(p) >= 3 and p[2] is not None]
        if hrs:
            out["n_samples"] = len(hrs)
            if avg_hr_f is None:
                avg_hr_f = float(np.mean(hrs))

    if avg_hr_f is None:
        return out

    if avg_hr_f < 95.0 or avg_hr_f > 205.0:
        flags.append(f"implausible avg HR ({avg_hr_f:.0f} bpm)")
    if avg_hr_f > 172.0 and pace > 9.5:
        flags.append(f"avg HR {avg_hr_f:.0f} at {_pace_txt(pace)}")

    out["hr_flags"] = flags
    out["hr_ok"] = len(flags) == 0

    speed_mps = (miles * MI) / (mins * 60.0)
    if speed_mps >= 1.5 and 95.0 <= avg_hr_f <= 200.0:
        ef = speed_mps / avg_hr_f
        out["ef"] = float(ef)
        if 130.0 <= avg_hr_f <= 170.0 and ef > 0:
            out["pace150"] = float((MI / (ef * 150.0)) / 60.0)

    # Decoupling on >= 40-minute runs when stream samples exist
    if mins >= 40.0:
        if isinstance(track_stream, list) and len(track_stream) >= 40:
            pts = [p for p in track_stream if isinstance(p, (list, tuple)) and len(p) >= 4 and p[2] is not None and p[3] is not None]
            if len(pts) >= 30:
                mid = len(pts) // 2
                d1 = float(pts[mid][3]) - float(pts[0][3])
                d2 = float(pts[-1][3]) - float(pts[mid][3])
                hr1 = float(np.mean([float(p[2]) for p in pts[:mid]]))
                hr2 = float(np.mean([float(p[2]) for p in pts[mid:]]))
                if d1 > 0.1 and d2 > 0.1 and hr1 > 0 and hr2 > 0:
                    ef1 = d1 / hr1
                    ef2 = d2 / hr2
                    out["decoupling"] = float(100.0 * (ef1 - ef2) / ef1)
        elif isinstance(hr_stream, list) and len(hr_stream) >= 600:
            arr = np.asarray([float(v) for v in hr_stream if v is not None], dtype=float)
            skip = min(len(arr) // 6, 300)
            steady = arr[skip:]
            if len(steady) >= 300:
                mid = len(steady) // 2
                h1 = float(np.mean(steady[:mid]))
                h2 = float(np.mean(steady[mid:]))
                if h1 > 0:
                    out["decoupling"] = float(100.0 * (h2 - h1) / h2) if h2 > 0 else None

    return out


def run(df: pd.DataFrame, activities: list[dict[str, Any]] | None = None) -> tuple[list[Finding], dict[str, Any]]:
    """Run multi-source running fitness & HR reliability analysis."""
    runs = [a for a in (activities or []) if a.get("is_run")]
    if len(runs) < 5:
        return [], {
            "skipped": SkippedModule(
                "runfit",
                "Run fitness & economy",
                "Needs at least 5 logged runs to track efficiency and pace trends.",
                ["activities"],
            )
        }

    rows = [analyse_run(r) for r in runs]
    R = pd.DataFrame(rows)
    R["date"] = pd.to_datetime(R["date"], errors="coerce")
    R = R.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    type_s = R.get("type", pd.Series("", index=R.index)).fillna("").astype(str).str.lower()
    outdoor = R[(~type_s.str.contains("treadmill|indoor|trail|track", regex=True)) & (pd.to_numeric(R["miles"], errors="coerce") >= 2.0)].copy()
    with_hr = outdoor[outdoor["hr_ok"].notna()].copy()
    reliable = outdoor[outdoor["hr_ok"] == True].copy()  # noqa: E712

    findings: list[Finding] = []

    # Weekly mileage summary
    if df is not None and not df.empty and "run_miles" in df.columns:
        work = df.copy()
        work["date"] = pd.to_datetime(work["date"])
        wk = work.set_index("date")["run_miles"].fillna(0.0).resample("W-MON").sum()
        if len(wk) >= 4:
            last8 = wk.iloc[-8:]
            yr = work.set_index("date")["run_miles"].fillna(0.0).resample("YE").sum()
            peak_wk = wk.idxmax()
            mileage_txt = (
                f"Weekly mileage, last {len(last8)} weeks: {', '.join(f'{v:.0f}' for v in last8.values)} mi. "
                f"By year: {', '.join(f'{d.year}: {v:,.0f}' for d, v in yr.items())}. "
                f"Peak week on record: {wk.max():.0f} mi ({peak_wk.date()}). "
                f"{len(R)} runs total ({len(outdoor)} outdoor 2+ mi)."
            )
            findings.append(
                Finding(
                    id="run_mileage",
                    module="runfit",
                    title="Running volume",
                    text=mileage_txt,
                    confidence="info",
                    n_text=f"n={len(R)} runs",
                    details=[f"{d.year}: {v:,.1f} mi" for d, v in yr.items()],
                )
            )

    # HR reliability
    if len(with_hr) >= 5:
        bad = with_hr[with_hr["hr_ok"] == False]  # noqa: E712
        recent = with_hr[with_hr["date"] >= with_hr["date"].max() - pd.Timedelta(days=90)]
        rb = recent[recent["hr_ok"] == False]  # noqa: E712
        txt = (
            f"{len(bad)} of {len(with_hr)} outdoor runs with HR data fail automated optical-HR reliability checks "
            f"({100 * len(bad) / len(with_hr):.0f}%); last 90 days: {len(rb)} of {len(recent)}. "
            "HR-based fitness trends below use only the reliable runs; pace and mileage use all runs."
        )
        findings.append(
            Finding(
                id="run_hr_reliability",
                module="runfit",
                title="Running HR reliability check",
                text=txt,
                confidence="info",
                direction="neutral",
                n_text=f"n={len(with_hr)} outdoor runs",
                details=[
                    f"{r.date.date()} {float(r.miles):.1f} mi {_pace_txt(r.pace_min_mi)} avgHR {float(r.avg_hr):.0f}: {'; '.join(r.hr_flags)}"
                    for r in bad.sort_values("date", ascending=False).head(10).itertuples()
                ],
            )
        )

    # Efficiency factor trend
    ef = reliable.dropna(subset=["ef"]).copy()
    if len(ef) >= 12:
        ef["q"] = ef["date"].dt.to_period("Q")
        byq = ef.groupby("q").agg(
            ef=("ef", "median"),
            n=("ef", "size"),
            pace150=("pace150", "median"),
            pace=("pace_min_mi", "median"),
            hr=("avg_hr", "median"),
        )
        byq = byq[byq["n"] >= 3]
        if len(byq) >= 2:
            first, last = byq.iloc[0], byq.iloc[-1]
            best = byq["ef"].idxmax()
            ch = 100.0 * (last["ef"] - first["ef"]) / first["ef"]
            p150 = byq["pace150"].dropna()
            p_txt = (
                f" Pace at 150 bpm: {_pace_txt(p150.iloc[-1])} in {p150.index[-1]} vs {_pace_txt(p150.iloc[0])} in {p150.index[0]}."
                if len(p150) >= 2
                else ""
            )
            txt = (
                f"Aerobic efficiency (speed per heartbeat, reliable-HR runs only, n={len(ef)}): "
                f"{last['ef'] * 100:.2f} in {last.name} vs {first['ef'] * 100:.2f} in {first.name} ({ch:+.0f}%). "
                f"Best quarter: {best} ({byq.loc[best, 'ef'] * 100:.2f}, n={int(byq.loc[best, 'n'])}).{p_txt}"
            )
            findings.append(
                Finding(
                    id="run_ef_trend",
                    module="runfit",
                    title="Run fitness: speed per heartbeat",
                    text=txt,
                    confidence="info",
                    direction="good" if ch > 3 else ("bad" if ch < -3 else "neutral"),
                    n_text=f"n={len(ef)} reliable runs",
                    details=[
                        f"{q}: EF {r.ef * 100:.2f}, pace at 150 bpm {_pace_txt(r.pace150)}, median pace {_pace_txt(r.pace)}, HR {r.hr:.0f} (n={int(r.n)})"
                        for q, r in byq.iterrows()
                    ],
                )
            )

    # Decoupling
    dc = reliable.dropna(subset=["decoupling"])
    if len(dc) >= 3:
        med = float(dc["decoupling"].median())
        share_hi = float((dc["decoupling"] > 5.0).mean())
        txt = (
            f"Aerobic decoupling on long (40+ min) reliable-HR runs (n={len(dc)}): median {med:+.1f}% "
            f"({100 * share_hi:.0f}% above the 5% aerobic drift threshold)."
        )
        findings.append(
            Finding(
                id="run_decoupling",
                module="runfit",
                title="Aerobic durability (HR drift)",
                text=txt,
                confidence="info",
                direction="good" if med < 5.0 else "bad",
                n_text=f"n={len(dc)} long runs",
            )
        )

    # ACWR ramp
    if df is not None and not df.empty and "acwr" in df.columns:
        a = pd.to_numeric(df["acwr"], errors="coerce").dropna()
        if len(a) >= 14:
            hi = a[a > 1.5]
            last = a.iloc[-14:]
            findings.append(
                Finding(
                    id="run_acwr",
                    module="runfit",
                    title="Training ramp (acute to chronic load)",
                    text=(
                        f"Acute-to-chronic load ratio over the last 2 weeks: median {last.median():.2f}, peak {last.max():.2f}. "
                        f"Days above 1.5 in history: {len(hi)}."
                    ),
                    confidence="info",
                    direction="bad" if last.max() > 1.5 else "neutral",
                    n_text="last 14 days",
                )
            )

    R_out = R.drop(columns=[c for c in ("hr_flags",) if c in R.columns])
    return findings, {"runs": R_out}

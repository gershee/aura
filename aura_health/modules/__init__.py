"""Orchestrator for Aura insight modules."""
from __future__ import annotations

from typing import Any

import pandas as pd

from ..findings import Finding, SkippedModule
from . import anomaly, lagged, recipes, recovery, regimes, rhythm, sleeparch, thresholds


def run_all_modules(
    df: pd.DataFrame,
    details: dict[str, dict[str, Any]] | None = None,
    activities: list[dict[str, Any]] | None = None,
) -> tuple[list[Finding], dict[str, Any], list[SkippedModule]]:
    """Run all generalized insight modules safely; return findings, context dict, and skipped modules."""
    details = details or {}
    findings: list[Finding] = []
    ctx: dict[str, Any] = {}
    skipped: list[SkippedModule] = []

    work = df.copy()
    if "date" in work.columns:
        work["date"] = pd.to_datetime(work["date"])
        work = work.sort_values("date").reset_index(drop=True)

    # 1. Anomaly / illness-like episodes first so clean_home can exclude detected illness windows in memory
    try:
        anom_f, anom_ctx = anomaly.run(work)
        findings.extend(anom_f)
        ctx["anomaly"] = anom_ctx
        if "skipped" in anom_ctx:
            skipped.append(anom_ctx["skipped"])
        elif anom_ctx.get("illness_like_windows"):
            ds = work["date"].dt.strftime("%Y-%m-%d")
            for w in anom_ctx["illness_like_windows"]:
                in_w = (ds >= w["start"]) & (ds <= w["end"])
                work.loc[in_w, "clean_home"] = False
    except Exception as exc:
        ctx["anomaly"] = {"error": str(exc)}

    runners = [
        ("recovery", lambda: recovery.run(work)),
        ("rhythm", lambda: rhythm.run(work)),
        ("lagged", lambda: lagged.run(work)),
        ("thresholds", lambda: thresholds.run(work)),
        ("recipes", lambda: recipes.run(work)),
        ("sleeparch", lambda: sleeparch.run(work, details)),
        ("regimes", lambda: regimes.run(work)),
    ]

    for name, fn in runners:
        try:
            fs, mod_ctx = fn()
            findings.extend(fs)
            ctx[name] = mod_ctx
            if isinstance(mod_ctx, dict) and "skipped" in mod_ctx:
                skipped.append(mod_ctx["skipped"])
        except Exception as exc:
            ctx[name] = {"error": str(exc)}

    ctx["activities_summary"] = _summarize_activities(work, activities or [])
    return findings, ctx, skipped


def _summarize_activities(df: pd.DataFrame, activities: list[dict[str, Any]]) -> dict[str, Any]:
    if df is None or df.empty:
        return {}
    runs = [a for a in activities if a.get("is_run")]
    total_runs = len(runs)
    total_miles = round(sum(float(a.get("miles") or 0.0) for a in runs), 1)
    recent_cut = (df["date"].max() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    runs_30d = [a for a in runs if str(a.get("date") or "") >= recent_cut]
    weekly = []
    if "run_miles" in df.columns:
        w = df.set_index("date")["run_miles"].resample("W-MON").sum().tail(16)
        weekly = [{"week": idx.strftime("%Y-%m-%d"), "miles": round(float(val), 1)} for idx, val in w.items()]
    return {
        "total_activities": len(activities),
        "total_runs": total_runs,
        "total_miles": total_miles,
        "runs_30d": len(runs_30d),
        "miles_30d": round(sum(float(a.get("miles") or 0.0) for a in runs_30d), 1),
        "weekly": weekly,
        "recent_runs": sorted(runs, key=lambda a: str(a.get("start") or a.get("date") or ""), reverse=True)[:8],
    }

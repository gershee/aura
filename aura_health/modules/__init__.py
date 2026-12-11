"""Orchestrator for Aura insight modules and deep insight cards."""
from __future__ import annotations

from typing import Any

import pandas as pd

from .. import ledes
from ..findings import Finding, SkippedModule
from . import (
    anomaly,
    calendar_load,
    fitness,
    lagged,
    recipes,
    recovery,
    regimes,
    rhythm,
    runfit,
    sleeparch,
    thresholds,
    training,
    travel,
    weather,
)


def run_all_modules(
    df: pd.DataFrame,
    details: dict[str, dict[str, Any]] | None = None,
    activities: list[dict[str, Any]] | None = None,
    wx_daily: pd.DataFrame | None = None,
    wx_hourly: pd.DataFrame | None = None,
    cal_days: pd.DataFrame | None = None,
    lat: float | None = None,
) -> tuple[list[Finding], dict[str, Any], list[SkippedModule]]:
    """Run all generalized insight modules + gated deep insights safely."""
    details = details or {}
    findings: list[Finding] = []
    ctx: dict[str, Any] = {}
    skipped: list[SkippedModule] = []

    work = df.copy()
    if "date" in work.columns:
        work["date"] = pd.to_datetime(work["date"])
        work = work.sort_values("date").reset_index(drop=True)

    # 1. Anomaly / illness-like episodes first so clean_home & ev_tags reflect detected illness windows
    try:
        anom_f, anom_ctx = anomaly.run(work)
        findings.extend(anom_f)
        ctx["anomaly"] = anom_ctx
        if "skipped" in anom_ctx:
            skipped.append(anom_ctx["skipped"])
        elif anom_ctx.get("illness_like_windows"):
            ds = work["date"].dt.strftime("%Y-%m-%d")
            if "ev_tags" not in work.columns:
                work["ev_tags"] = ""
            else:
                work["ev_tags"] = work["ev_tags"].fillna("").astype(str)
            for w in anom_ctx["illness_like_windows"]:
                in_w = (ds >= w["start"]) & (ds <= w["end"])
                work.loc[in_w, "clean_home"] = False
                if str(w.get("kind") or w.get("class") or "") in ("illness_like", "illness-like"):
                    for idx in work.index[in_w]:
                        cur = str(work.at[idx, "ev_tags"] or "").strip()
                        tags = [t for t in cur.split(";") if t]
                        if "illness_like" not in tags:
                            tags.append("illness_like")
                            work.at[idx, "ev_tags"] = ";".join(tags)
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
        ("travel", lambda: travel.run(work)),
        ("runfit", lambda: runfit.run(work, activities)),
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

    runs_analysed = (ctx.get("runfit") or {}).get("runs")
    follow_runners = [
        ("fitness", lambda: fitness.run(work, runs_analysed=runs_analysed, wx_daily=wx_daily)),
        ("training", lambda: training.run(work, activities=activities, runs_analysed=runs_analysed)),
        ("weather", lambda: weather.run(work, wx_daily=wx_daily, wx_hourly=wx_hourly, runs_analysed=runs_analysed)),
        ("calendar_load", lambda: calendar_load.run(work, cal_days=cal_days)),
    ]

    for name, fn in follow_runners:
        try:
            fs, mod_ctx = fn()
            findings.extend(fs)
            ctx[name] = mod_ctx
            if isinstance(mod_ctx, dict) and "skipped" in mod_ctx:
                skipped.append(mod_ctx["skipped"])
        except Exception as exc:
            ctx[name] = {"error": str(exc)}

    try:
        from ..insights import compute_cards_from_frames

        ctx["deep_insights"] = compute_cards_from_frames(
            work,
            activities=activities,
            wx_daily=wx_daily,
            wx_hourly=wx_hourly,
            cal_days=cal_days,
            lat=lat,
        )
    except Exception as exc:
        ctx["deep_insights"] = {"schema_version": 2, "cards": [], "error": str(exc)}

    ctx["activities_summary"] = _summarize_activities(work, activities or [])
    ledes.apply(findings, ctx)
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

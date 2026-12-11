"""Universe payload builder and standalone/embedded HTML renderer."""
from __future__ import annotations

import datetime as dt
import html
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import PrivacyConfig, ensure_private_dir, out_dir
from .geo import (
    apply_privacy_zones,
    country_for_point,
    decode_polyline,
    encode_polyline,
    greedy_cluster,
    haversine_km_vec,
    haversine_m,
    load_country_polygons,
    load_topo_rings,
    nearest_city_label,
)
from .universe_ui import UNIVERSE_CSS, UNIVERSE_JS, UNIVERSE_MARKUP

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ERA_PALETTE: tuple[str, ...] = ("#38bdf8", "#3ddc97", "#fc4c02", "#facc15", "#a78bfa", "#fb7185")
EARTH_CIRC_MI = 24_901.0
EVEREST_M = 8_848.86
MARATHON_MI = 26.2188


def _fmt_yr_span(start_ym: str, end_ym: str) -> str:
    y0, y1 = start_ym[:4], end_ym[:4]
    return y0 if y0 == y1 else f"{y0}\u2013{y1}"


def _coast_for_bbox(bbox: list[float], rings10: list[list[tuple[float, float]]]) -> list[str]:
    """Clip 10m coastline rings to padded bbox and encode at precision 4."""
    la0, ln0, la1, ln1 = bbox
    pad_la = max(0.06, (la1 - la0) * 0.65)
    pad_ln = max(0.08, (ln1 - ln0) * 0.65)
    la0 -= pad_la
    la1 += pad_la
    ln0 -= pad_ln
    ln1 += pad_ln
    segs: list[str] = []
    for ring in rings10:
        cur: list[tuple[float, float]] = []
        for lng, lat in ring:
            if la0 <= lat <= la1 and ln0 <= lng <= ln1:
                cur.append((lat, lng))
            else:
                if len(cur) > 1:
                    segs.append(encode_polyline(cur, 4))
                cur = []
        if len(cur) > 1:
            segs.append(encode_polyline(cur, 4))
    return segs


def detect_eras(
    activities: list[dict[str, Any]],
    metro_by_id: dict[str, int] | None = None,
    metro_names: dict[int, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Auto-detect neutral training chapters from GPS location shifts and monthly volume changepoints.

    Returns (eras_list, act_id_to_era_key).
    """
    metro_by_id = metro_by_id or {}
    metro_names = metro_names or {}
    ordered = sorted(activities, key=lambda a: str(a.get("start") or a.get("date") or ""))
    if not ordered:
        return [], {}

    # Aggregate by YYYY-MM
    months_map: dict[str, dict[str, Any]] = {}
    for a in ordered:
        d = str(a.get("date") or "")[:10]
        if len(d) < 7:
            continue
        ym = d[:7]
        m = months_map.setdefault(ym, {"ym": ym, "miles": 0.0, "acts": [], "metros": {}})
        m["miles"] += float(a.get("miles") or 0.0)
        m["acts"].append(a)
        aid = str(a.get("id") or "")
        mid = metro_by_id.get(aid)
        if mid is not None:
            m["metros"][mid] = m["metros"].get(mid, 0) + 1

    months = [months_map[k] for k in sorted(months_map)]
    if not months:
        return [], {}

    # Dominant metro per month
    dom_metro: list[int | None] = []
    for m in months:
        if m["metros"]:
            dom_metro.append(max(m["metros"].items(), key=lambda kv: kv[1])[0])
        else:
            dom_metro.append(None)

    # Smooth isolated 1-month travel spikes for location changepoints
    smoothed = list(dom_metro)
    for i in range(1, len(smoothed) - 1):
        if smoothed[i] != smoothed[i - 1] and smoothed[i - 1] is not None and smoothed[i - 1] == smoothed[i + 1]:
            smoothed[i] = smoothed[i - 1]
    # Forward/backward fill None
    last_m: int | None = None
    for i in range(len(smoothed)):
        if smoothed[i] is not None:
            last_m = smoothed[i]
        elif last_m is not None:
            smoothed[i] = last_m
    next_m: int | None = None
    for i in range(len(smoothed) - 1, -1, -1):
        if smoothed[i] is not None:
            next_m = smoothed[i]
        elif next_m is not None:
            smoothed[i] = next_m

    # Initial split boundaries by dominant metro shift (requiring >=2 consecutive months)
    split_idxs: list[int] = [0]
    cur_m = smoothed[0]
    i = 1
    while i < len(smoothed):
        if smoothed[i] is not None and smoothed[i] != cur_m:
            # Verify this new metro persists for >=2 months or until end
            run_len = 0
            for j in range(i, len(smoothed)):
                if smoothed[j] == smoothed[i]:
                    run_len += 1
                else:
                    break
            if run_len >= 2 and (i - split_idxs[-1]) >= 2:
                split_idxs.append(i)
                cur_m = smoothed[i]
        i += 1

    # Also detect significant volume changepoints inside long (>=8 month) contiguous spans
    extra_splits: list[int] = []
    bounds = split_idxs + [len(months)]
    for b_idx in range(len(bounds) - 1):
        s_i, e_i = bounds[b_idx], bounds[b_idx + 1]
        if e_i - s_i < 8:
            continue
        vols = np.array([months[k]["miles"] for k in range(s_i, e_i)], dtype=float)
        best_pos = -1
        best_score = 0.0
        for cut in range(4, len(vols) - 3):
            left_m = float(np.mean(vols[:cut]))
            right_m = float(np.mean(vols[cut:]))
            hi = max(left_m, right_m, 1.0)
            rel_diff = abs(right_m - left_m) / hi
            if rel_diff >= 0.40:
                score = rel_diff * math.sqrt(min(cut, len(vols) - cut))
                if score > best_score:
                    best_score = score
                    best_pos = cut
        if best_pos > 0:
            extra_splits.append(s_i + best_pos)

    all_splits = sorted(set(split_idxs + extra_splits))
    # Cap at 6 eras by merging shortest adjacent segments if needed
    while len(all_splits) > 6:
        lengths = [(all_splits[k + 1] if k + 1 < len(all_splits) else len(months)) - all_splits[k] for k in range(len(all_splits))]
        drop_idx = min(range(1, len(lengths)), key=lambda idx: lengths[idx])
        all_splits.pop(drop_idx)

    # Build era descriptors
    eras: list[dict[str, Any]] = []
    act_era: dict[str, str] = {}
    end_bounds = all_splits + [len(months)]
    all_weekly = float(np.mean([m["miles"] / 4.345 for m in months])) if months else 0.0

    for idx in range(len(all_splits)):
        s_i, e_i = all_splits[idx], end_bounds[idx + 1]
        seg_months = months[s_i:e_i]
        seg_acts = [a for m in seg_months for a in m["acts"]]
        if not seg_acts:
            continue
        start_ym = seg_months[0]["ym"]
        end_ym = seg_months[-1]["ym"]
        span_lbl = _fmt_yr_span(start_ym, end_ym)

        # Dominant metro inside segment
        m_counts: dict[int, int] = {}
        for a in seg_acts:
            mid = metro_by_id.get(str(a.get("id") or ""))
            if mid is not None:
                m_counts[mid] = m_counts.get(mid, 0) + 1
        top_city = metro_names.get(max(m_counts.items(), key=lambda kv: kv[1])[0]) if m_counts else None

        tot_mi = sum(float(a.get("miles") or 0.0) for a in seg_acts)
        tot_min = sum(float(a.get("min") or 0.0) for a in seg_acts)
        runs = [a for a in seg_acts if a.get("is_run")]
        run_mi = sum(float(a.get("miles") or 0.0) for a in runs)
        run_min = sum(float(a.get("min") or 0.0) for a in runs)
        avg_pace_s = int(round((run_min * 60.0) / run_mi)) if run_mi > 0.5 else None
        wk_mi = tot_mi / max(1.0, len(seg_months) * 4.345)

        if top_city:
            label = f"{span_lbl} \u00b7 {top_city}"
            vol_note = f"Averaged {wk_mi:.1f} mi/wk across {len(seg_months)} months in {top_city}."
        else:
            vol_tag = "High Volume" if (all_weekly > 0 and wk_mi >= all_weekly * 1.2) else ("Base Phase" if wk_mi < all_weekly * 0.8 else "Training Block")
            label = f"{span_lbl} \u00b7 {vol_tag}"
            vol_note = f"Averaged {wk_mi:.1f} mi/wk across {len(seg_months)} active months."

        ek = f"era_{idx}"
        col = ERA_PALETTE[idx % len(ERA_PALETTE)]
        eras.append({
            "k": ek,
            "name": label,
            "color": col,
            "start": seg_acts[0]["date"],
            "end": seg_acts[-1]["date"],
            "span": span_lbl,
            "city": top_city or "",
            "acts": len(seg_acts),
            "runs": len(runs),
            "miles": round(tot_mi, 1),
            "hours": round(tot_min / 60.0, 1),
            "wk_mi": round(wk_mi, 1),
            "avg_pace_s": avg_pace_s,
            "note": vol_note,
        })
        for a in seg_acts:
            act_era[str(a.get("id") or "")] = ek

    return eras, act_era


def _compute_calendar(activities: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Build weekly 52-slot heatmap per year and streak/gap summary facts."""
    heat: dict[str, dict[str, Any]] = {}
    active_dates: set[dt.date] = set()
    run_dates: set[dt.date] = set()

    for a in activities:
        ds = str(a.get("date") or "")[:10]
        try:
            d = dt.date.fromisoformat(ds)
        except ValueError:
            continue
        active_dates.add(d)
        if a.get("is_run"):
            run_dates.add(d)
        yr = str(d.year)
        row = heat.setdefault(yr, {"run": [0.0] * 52, "ride": [0.0] * 52, "other": [0] * 52})
        wi = min(51, max(0, (d.timetuple().tm_yday - 1) // 7))
        mi = float(a.get("miles") or 0.0)
        typ = str(a.get("type") or "").lower()
        if a.get("is_run"):
            row["run"][wi] = round(row["run"][wi] + mi, 2)
        elif "cycl" in typ or "ride" in typ or "bik" in typ:
            row["ride"][wi] = round(row["ride"][wi] + mi, 2)
        else:
            row["other"][wi] += 1

    # Streaks & longest gap
    def _max_streak(dates_set: set[dt.date]) -> int:
        if not dates_set:
            return 0
        s = sorted(dates_set)
        best = cur = 1
        for i in range(1, len(s)):
            if (s[i] - s[i - 1]).days == 1:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 1
        return best

    sorted_days = sorted(active_dates)
    longest_gap = 0
    gap_span = ""
    for i in range(1, len(sorted_days)):
        gap = (sorted_days[i] - sorted_days[i - 1]).days - 1
        if gap > longest_gap:
            longest_gap = gap
            gap_span = f"{sorted_days[i - 1].strftime('%b %Y')}"

    # Weekly streak ending at latest active week
    weeks_set = {(d.isocalendar().year, d.isocalendar().week) for d in active_dates}
    wk_streak = 0
    if sorted_days:
        probe = sorted_days[-1]
        while (probe.isocalendar().year, probe.isocalendar().week) in weeks_set:
            wk_streak += 1
            probe -= dt.timedelta(days=7)

    facts = {
        "longest_gap": f"{longest_gap} days" + (f" ({gap_span})" if gap_span and longest_gap > 0 else ""),
        "streak_any": f"{_max_streak(active_dates)} days",
        "streak_run": f"{_max_streak(run_dates)} days",
        "week_streak": f"{wk_streak} weeks" if wk_streak else "0 weeks",
    }
    return heat, facts


def _pick_hall_of_fame(
    activities: list[dict[str, Any]],
    routes_by_id: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Select up to 6 notable personal best efforts from the user's activity log."""
    runs = [a for a in activities if a.get("is_run") and float(a.get("miles") or 0.0) >= 0.5]
    if not activities:
        return []

    picks: list[tuple[str, str, dict[str, Any]]] = []
    used_ids: set[str] = set()

    def _add(badge: str, why: str, cand: dict[str, Any] | None) -> None:
        if not cand:
            return
        aid = str(cand.get("id") or "")
        if aid in used_ids:
            return
        used_ids.add(aid)
        picks.append((badge, why, cand))

    # 1. Longest run
    if runs:
        longest_run = max(runs, key=lambda a: (float(a.get("miles") or 0.0), float(a.get("min") or 0.0)))
        _add("Longest Run", "Furthest single run on record.", longest_run)

    # 2. Fastest 10K+ (>= 6.0 mi)
    long_10k = [a for a in runs if float(a.get("miles") or 0.0) >= 6.0 and a.get("pace_min_mi")]
    if long_10k:
        fast_10k = min(long_10k, key=lambda a: float(a["pace_min_mi"]))
        _add("Fastest 10K+", "Quickest average pace at 6+ miles.", fast_10k)

    # 3. Fastest 5K+ (>= 3.0 mi)
    long_5k = [a for a in runs if float(a.get("miles") or 0.0) >= 3.0 and a.get("pace_min_mi")]
    if long_5k:
        fast_5k = min(long_5k, key=lambda a: float(a["pace_min_mi"]))
        _add("Fastest 5K+", "Fastest sustained effort of 3+ miles.", fast_5k)

    # 4. Biggest climb
    climbs = [a for a in activities if (a.get("elev_m") or 0.0) > 20.0]
    if climbs:
        top_climb = max(climbs, key=lambda a: float(a.get("elev_m") or 0.0))
        _add("Biggest Climb", "Highest single-session elevation gain.", top_climb)

    # 5. Longest session (any sport by duration)
    if activities:
        long_dur = max(activities, key=lambda a: float(a.get("min") or 0.0))
        _add("Longest Session", "Most time spent moving in one outing.", long_dur)

    # 6. Highest HR / Hardest effort
    with_load = [a for a in runs if (a.get("load") or 0.0) > 0]
    if with_load:
        hardest = max(with_load, key=lambda a: float(a.get("load") or 0.0))
        _add("Peak Effort", "Highest single-run training load.", hardest)

    out: list[dict[str, Any]] = []
    for badge, why, a in picks[:6]:
        aid = str(a.get("id") or "")
        mi = float(a.get("miles") or 0.0)
        mins = float(a.get("min") or 0.0)
        segs = routes_by_id.get(aid) or []
        out.append({
            "id": aid,
            "badge": badge,
            "title": str(a.get("name") or a.get("type") or "Activity"),
            "date": str(a.get("date") or ""),
            "miles": round(mi, 2),
            "min": round(mins, 1),
            "pace_s": int(round((mins * 60.0) / mi)) if (a.get("is_run") and mi > 0.25 and mins > 0) else None,
            "avg_hr": round(float(a["avg_hr"]), 0) if a.get("avg_hr") else None,
            "elev_m": round(float(a["elev_m"]), 0) if a.get("elev_m") else None,
            "why": why,
            "segs": segs[:3],
        })
    return out


def _pick_race_replay(activities: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the user's longest race-like GPS effort with track_stream (fallback: polyline + HR)."""
    runs = [a for a in activities if a.get("is_run")]
    if not runs:
        return None

    with_stream = [a for a in runs if isinstance(a.get("track_stream"), list) and len(a["track_stream"]) >= 10]
    chosen: dict[str, Any] | None = None
    if with_stream:
        races = [a for a in with_stream if a.get("is_race") or "marathon" in str(a.get("name") or "").lower() or "race" in str(a.get("name") or "").lower()]
        pool = races or with_stream
        chosen = max(pool, key=lambda a: (float(a.get("miles") or 0.0), len(a.get("track_stream") or [])))
        raw_track = chosen["track_stream"]
    else:
        with_poly = [a for a in runs if a.get("route_segments")]
        if not with_poly:
            return None
        chosen = max(with_poly, key=lambda a: float(a.get("miles") or 0.0))
        pts = [pt for seg in chosen["route_segments"] for pt in decode_polyline(seg, 5)]
        if len(pts) < 4:
            return None
        mi_tot = float(chosen.get("miles") or 1.0)
        avg_hr = float(chosen.get("avg_hr") or 150.0)
        raw_track = [[round(la, 5), round(ln, 5), avg_hr, round((i / (len(pts) - 1)) * mi_tot, 3)] for i, (la, ln) in enumerate(pts)]

    valid = [p for p in raw_track if p is not None]
    if len(valid) < 4:
        return None

    mi = float(chosen.get("miles") or 0.0)
    mins = float(chosen.get("min") or 0.0)
    avg_pace_s = (mins * 60.0 / mi) if mi > 0.25 else 540.0

    # Derive approximate mile splits from track_stream HR + overall pace
    n_miles = max(1, int(math.floor(mi)))
    splits: list[dict[str, Any]] = []
    hrs_all = [float(p[2]) for p in valid if p[2] is not None]
    mean_hr = float(np.mean(hrs_all)) if hrs_all else float(chosen.get("avg_hr") or 150.0)
    for m_idx in range(n_miles):
        bucket = [p for p in valid if m_idx <= float(p[3] or 0.0) < (m_idx + 1)]
        b_hrs = [float(p[2]) for p in bucket if p[2] is not None]
        m_hr = float(np.mean(b_hrs)) if b_hrs else mean_hr
        # Subtle cardiac-drift / effort reflection in split pace
        pace_adj = avg_pace_s + (m_hr - mean_hr) * 0.45
        splits.append({
            "mi": m_idx + 1,
            "hr": int(round(m_hr)),
            "pace_s": int(round(max(240.0, pace_adj))),
        })

    return {
        "id": str(chosen.get("id") or ""),
        "name": str(chosen.get("name") or "Featured Effort"),
        "date": str(chosen.get("date") or ""),
        "miles": round(mi, 2),
        "moving_sec": int(round(mins * 60.0)),
        "avg_hr": round(float(chosen["avg_hr"]), 0) if chosen.get("avg_hr") else round(mean_hr, 0),
        "max_hr": round(float(chosen["max_hr"]), 0) if chosen.get("max_hr") else None,
        "elev_m": round(float(chosen["elev_m"]), 0) if chosen.get("elev_m") else None,
        "track": raw_track,
        "splits": splits,
    }


def _compute_body_tie_in(df: pd.DataFrame) -> dict[str, Any] | None:
    """Compute Aura health tie-in (monthly HRV vs run volume + next-night HRV/sleep after runs)."""
    if df is None or df.empty or "date" not in df.columns:
        return None
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    has_hrv = "hrv" in work.columns and pd.to_numeric(work["hrv"], errors="coerce").notna().sum() >= 10
    has_sleep = "asleep_h" in work.columns and pd.to_numeric(work["asleep_h"], errors="coerce").notna().sum() >= 10
    if not (has_hrv or has_sleep):
        return None

    work["ym"] = work["date"].dt.strftime("%Y-%m")
    grp = work.groupby("ym", sort=True)
    months: list[str] = []
    run_mi: list[float] = []
    hrv_vals: list[float | None] = []
    sleep_vals: list[float | None] = []
    rhr_vals: list[float | None] = []

    for ym, sub in grp:
        months.append(str(ym))
        rm = float(pd.to_numeric(sub["run_miles"], errors="coerce").fillna(0.0).sum()) if "run_miles" in sub else 0.0
        run_mi.append(round(rm, 1))
        if has_hrv:
            hv = pd.to_numeric(sub["hrv"], errors="coerce").dropna()
            hrv_vals.append(round(float(hv.median()), 1) if len(hv) >= 3 else None)
        else:
            hrv_vals.append(None)
        if has_sleep:
            sv = pd.to_numeric(sub["asleep_h"], errors="coerce").dropna()
            sleep_vals.append(round(float(sv.median()), 2) if len(sv) >= 3 else None)
        else:
            sleep_vals.append(None)
        if "rhr" in sub:
            rv = pd.to_numeric(sub["rhr"], errors="coerce").dropna()
            rhr_vals.append(round(float(rv.median()), 1) if len(rv) >= 3 else None)
        else:
            rhr_vals.append(None)

    # Monthly correlation if >= 4 paired points
    corr_r: float | None = None
    if has_hrv:
        pairs = [(rm, hv) for rm, hv in zip(run_mi, hrv_vals) if hv is not None]
        if len(pairs) >= 4:
            xs = np.array([p[0] for p in pairs], dtype=float)
            ys = np.array([p[1] for p in pairs], dtype=float)
            if np.std(xs) > 1e-6 and np.std(ys) > 1e-6:
                corr_r = round(float(np.corrcoef(xs, ys)[0, 1]), 2)

    # Next-night impact: Day D run_miles -> Wake-date D+1 HRV / RHR / asleep_h
    prev_mi = pd.to_numeric(work["run_miles"], errors="coerce").shift(1) if "run_miles" in work else pd.Series(0.0, index=work.index)
    next_hrv = pd.to_numeric(work["hrv"], errors="coerce") if has_hrv else pd.Series(np.nan, index=work.index)
    next_hrv_dev = pd.to_numeric(work["hrv_dev"], errors="coerce") if "hrv_dev" in work else pd.Series(np.nan, index=work.index)
    next_rhr = pd.to_numeric(work["rhr"], errors="coerce") if "rhr" in work else pd.Series(np.nan, index=work.index)
    next_slp = pd.to_numeric(work["asleep_h"], errors="coerce") if has_sleep else pd.Series(np.nan, index=work.index)

    def _bucket_stats(mask: pd.Series) -> dict[str, Any] | None:
        hv = next_hrv[mask].dropna()
        hd = next_hrv_dev[mask].dropna()
        rv = next_rhr[mask].dropna()
        sv = next_slp[mask].dropna()
        n = int(max(len(hv), len(sv)))
        if n < 3:
            return None
        return {
            "n": n,
            "hrv": round(float(hv.median()), 1) if len(hv) >= 3 else None,
            "hrv_dev": round(float(hd.median()), 1) if len(hd) >= 3 else None,
            "rhr": round(float(rv.median()), 1) if len(rv) >= 3 else None,
            "asleep_h": round(float(sv.median()), 2) if len(sv) >= 3 else None,
        }

    buckets = {
        "long": _bucket_stats(prev_mi >= 8.0),
        "short": _bucket_stats((prev_mi > 0.2) & (prev_mi < 8.0)),
        "rest": _bucket_stats(prev_mi <= 0.2),
    }
    if len(months) < 2 and not any(buckets.values()):
        return None

    return {
        "months": months,
        "run_mi": run_mi,
        "hrv": hrv_vals,
        "sleep_h": sleep_vals,
        "rhr": rhr_vals,
        "hrv_run_r": corr_r,
        "next_night": buckets,
        "has_hrv": bool(has_hrv),
        "has_sleep": bool(has_sleep),
    }


def build_universe_payload(
    df: pd.DataFrame,
    activities: list[dict[str, Any]] | None,
    privacy_cfg: PrivacyConfig | None = None,
) -> dict[str, Any]:
    """Assemble the self-contained Universe JSON payload from Aura daily data + GPS activities."""
    raw_acts = list(activities or [])
    if not raw_acts:
        return {"flags": {"has_activities": False, "has_gps": False, "has_map": False, "has_race": False, "has_body": False}}

    pcfg = privacy_cfg or PrivacyConfig()
    san_acts, priv_meta = apply_privacy_zones(
        raw_acts,
        enabled=pcfg.enabled,
        trim_m=pcfg.trim_m,
        privacy_radius_m=pcfg.privacy_radius_m,
    )
    san_acts.sort(key=lambda a: str(a.get("start") or a.get("date") or ""))

    # Load offline map assets
    land_110_path = ASSETS_DIR / "land-110m.json"
    countries_path = ASSETS_DIR / "countries-110m.json"
    land_10_path = ASSETS_DIR / "land-10m.json.gz"

    land_rings = load_topo_rings(land_110_path, "land") if land_110_path.exists() else []
    land_encoded = [encode_polyline([(p[1], p[0]) for p in r], 2) for r in land_rings if len(r) > 3]
    country_polys = load_country_polygons(countries_path) if countries_path.exists() else []
    rings10 = load_topo_rings(land_10_path, "land") if land_10_path.exists() else []

    # Cluster visible GPS starts into metros (40 km radius)
    gps_indices: list[int] = []
    gps_coords: list[tuple[float, float]] = []
    for idx, a in enumerate(san_acts):
        st = a.get("start_latlng")
        if isinstance(st, (list, tuple)) and len(st) >= 2 and st[0] is not None and st[1] is not None:
            gps_indices.append(idx)
            gps_coords.append((float(st[0]), float(st[1])))
        elif a.get("route_segments"):
            pts0 = decode_polyline(a["route_segments"][0], 5)
            if pts0:
                gps_indices.append(idx)
                gps_coords.append(pts0[0])

    metro_by_id: dict[str, int] = {}
    metro_names: dict[int, str] = {}
    metro_counts: dict[int, int] = {}
    countries_seen: set[str] = set()

    if gps_coords:
        lats = np.array([c[0] for c in gps_coords], dtype=float)
        lngs = np.array([c[1] for c in gps_coords], dtype=float)
        labels, centers = greedy_cluster(lats, lngs, radius_km=40.0)
        for mid, (clat, clng, cnt) in enumerate(centers):
            city = nearest_city_label(clat, clng, max_km=65.0) or f"Region {clat:.1f}, {clng:.1f}"
            metro_names[mid] = city
            metro_counts[mid] = cnt
            if country_polys:
                cname = country_for_point(clat, clng, country_polys)
                if cname:
                    countries_seen.add(cname)
        for pos, act_idx in enumerate(gps_indices):
            aid = str(san_acts[act_idx].get("id") or "")
            metro_by_id[aid] = int(labels[pos])

    eras, act_era = detect_eras(san_acts, metro_by_id=metro_by_id, metro_names=metro_names)
    default_ek = eras[0]["k"] if eras else "era_0"

    routes_out: list[dict[str, Any]] = []
    routes_by_id: dict[str, list[str]] = {}
    acts_compact: list[list[Any]] = []
    for a in san_acts:
        aid = str(a.get("id") or "")
        segs = a.get("route_segments") or []
        if segs:
            routes_out.append({"id": aid, "p": segs})
            routes_by_id[aid] = segs
        st = a.get("start_latlng")
        la = round(float(st[0]), 5) if (isinstance(st, (list, tuple)) and len(st) >= 2 and st[0] is not None) else None
        ln = round(float(st[1]), 5) if (isinstance(st, (list, tuple)) and len(st) >= 2 and st[1] is not None) else None
        acts_compact.append([
            aid,
            str(a.get("date") or ""),
            str(a.get("type") or "Workout"),
            round(float(a.get("miles") or 0.0), 2),
            int(round(float(a.get("min") or 0.0) * 60.0)),
            str(a.get("name") or a.get("type") or "Workout"),
            round(float(a["avg_hr"]), 0) if a.get("avg_hr") else None,
            act_era.get(aid, default_ek),
            la,
            ln,
            metro_by_id.get(aid, -1),
            round(float(a["elev_m"]), 0) if a.get("elev_m") else None,
            1 if a.get("is_run") else 0,
        ])

    # Build top metro regions for Every-Mile map (up to 4 metros with >= 3 routed activities)
    regions: list[dict[str, Any]] = []
    sorted_metros = sorted(metro_counts.items(), key=lambda kv: -kv[1])
    for mid, _cnt in sorted_metros:
        if len(regions) >= 4:
            break
        pts: list[tuple[float, float]] = []
        n_routes = 0
        for a in san_acts:
            aid = str(a.get("id") or "")
            if metro_by_id.get(aid) != mid:
                continue
            segs = routes_by_id.get(aid)
            if not segs:
                continue
            n_routes += 1
            for s in segs:
                pts.extend(decode_polyline(s, 5)[::2])
        if n_routes < 3 or len(pts) < 4:
            continue
        arr = np.asarray(pts, dtype=float)
        med = np.median(arr, axis=0)
        core = arr[haversine_km_vec(float(med[0]), float(med[1]), arr[:, 0], arr[:, 1]) < 25.0]
        if len(core) < 4:
            core = arr
        la0, la1 = np.percentile(core[:, 0], [1, 99])
        ln0, ln1 = np.percentile(core[:, 1], [1, 99])
        if la1 - la0 < 0.01:
            la0 -= 0.008
            la1 += 0.008
        if ln1 - ln0 < 0.01:
            ln0 -= 0.01
            ln1 += 0.01
        bbox = [round(float(la0), 4), round(float(ln0), 4), round(float(la1), 4), round(float(ln1), 4)]
        regions.append({
            "metro": mid,
            "name": metro_names.get(mid, f"City {mid + 1}"),
            "n": n_routes,
            "bbox": bbox,
            "coast": _coast_for_bbox(bbox, rings10) if rings10 else [],
        })

    # Lifetime stats
    total_mi = sum(float(a.get("miles") or 0.0) for a in san_acts)
    run_acts = [a for a in san_acts if a.get("is_run")]
    run_mi = sum(float(a.get("miles") or 0.0) for a in run_acts)
    total_h = sum(float(a.get("min") or 0.0) for a in san_acts) / 60.0
    total_elev_m = sum(float(a.get("elev_m") or 0.0) for a in san_acts)
    dates_clean = sorted(str(a.get("date") or "")[:10] for a in san_acts if len(str(a.get("date") or "")) >= 10)
    y0 = int(dates_clean[0][:4]) if dates_clean else dt.date.today().year
    y1 = int(dates_clean[-1][:4]) if dates_clean else y0

    earth_pct = (total_mi / EARTH_CIRC_MI) * 100.0
    earth_x = total_mi / EARTH_CIRC_MI
    earth_str = f"{earth_x:.2f}\u00d7" if earth_x >= 0.5 else f"{earth_pct:.1f}%"

    # Default globe center: median of visible coordinates
    if gps_coords:
        med_lat = round(float(np.median([c[0] for c in gps_coords])), 2)
        med_lng = round(float(np.median([c[1] for c in gps_coords])), 2)
    else:
        med_lat, med_lng = 39.0, -95.0

    heat, cal_facts = _compute_calendar(san_acts)
    fame = _pick_hall_of_fame(san_acts, routes_by_id)
    race = _pick_race_replay(san_acts)
    body = _compute_body_tie_in(df)

    has_gps = bool(gps_coords or routes_out)
    has_map = bool(regions or any(a[8] is not None for a in acts_compact))

    return {
        "y0": y0,
        "y1": y1,
        "center": [med_lat, med_lng],
        "stats": {
            "total_acts": len(san_acts),
            "total_runs": len(run_acts),
            "total_mi": round(total_mi, 1),
            "total_km": round(total_mi * 1.609344, 1),
            "run_mi": round(run_mi, 1),
            "total_hours": round(total_h, 1),
            "total_elev_m": int(round(total_elev_m)),
            "total_elev_ft": int(round(total_elev_m * 3.28084)),
            "earth_cmp": earth_str,
            "everests": round(total_elev_m / EVEREST_M, 1),
            "marathons": round(run_mi / MARATHON_MI, 1),
            "countries": len(countries_seen),
            "cities": len([m for m, c in metro_counts.items() if c >= 1]),
            "gps_acts": len(gps_coords),
        },
        "eras": eras,
        "acts": acts_compact,
        "routes": routes_out,
        "regions": regions,
        "land": land_encoded,
        "heat": heat,
        "cal_facts": cal_facts,
        "fame": fame,
        "race": race,
        "body": body,
        "privacy": priv_meta,
        "flags": {
            "has_activities": True,
            "has_gps": has_gps,
            "has_map": has_map,
            "has_race": race is not None,
            "has_body": body is not None,
        },
    }


def render_universe_sections_html(payload: dict[str, Any]) -> str:
    """Return the Universe HTML sections + embedded payload script (or '' if no activities)."""
    if not (payload.get("flags") or {}).get("has_activities"):
        return ""
    js_payload = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    markup = UNIVERSE_MARKUP.replace("__PRIVACY_NOTE__", _privacy_footer_text(payload.get("privacy") or {}))
    return (
        f'<div id="universe-root" class="aura-universe">\n'
        f"{markup}\n"
        f"<script>window.__AURA_UNIVERSE__ = {js_payload};</script>\n"
        f"<script>\n{UNIVERSE_JS}\n</script>\n"
        f"</div>"
    )


def _privacy_footer_text(priv: dict[str, Any]) -> str:
    if not priv or not priv.get("enabled", True):
        return "Privacy zones OFF: full route coordinates shown."
    trim_m = int(round(float(priv.get("trim_m", 300.0))))
    rad_m = int(round(float(priv.get("privacy_radius_m", 500.0))))
    hidden = int(priv.get("starts_hidden", 0))
    return (
        f"Privacy zones ON: first/last {trim_m} m trimmed from routes; "
        f"{hidden} {'start' if hidden == 1 else 'starts'} within {rad_m} m of detected home masked. "
        "Map coastlines via Natural Earth / world-atlas."
    )


def render_universe_standalone_html(
    df: pd.DataFrame,
    activities: list[dict[str, Any]] | None,
    privacy_cfg: PrivacyConfig | None = None,
    sources_used: list[str] | None = None,
) -> str:
    """Render a standalone self-contained Universe HTML page (`aura universe`)."""
    payload = build_universe_payload(df, activities, privacy_cfg=privacy_cfg)
    has_acts = (payload.get("flags") or {}).get("has_activities", False)
    y0 = payload.get("y0", dt.date.today().year)
    y1 = payload.get("y1", y0)
    span_lbl = f"{y0}" if y0 == y1 else f"{y0}\u2013{y1}"
    src_lbl = ", ".join(sources_used) if sources_used else "local archive"

    if has_acts:
        body = render_universe_sections_html(payload)
    else:
        body = (
            '<main class="u-empty"><div class="u-card">'
            "<h2>No activities found yet</h2>"
            "<p>Run <code>aura pull</code> or <code>aura demo</code> to populate your activity universe.</p>"
            "</div></main>"
        )

    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1,viewport-fit=cover'>"
        f"<title>Aura Universe ({html.escape(span_lbl)})</title>"
        f"<style>{UNIVERSE_CSS}</style>"
        "</head><body class='u-standalone'>"
        '<header class="u-topbar"><div class="u-topbar-inner">'
        '<span class="u-brand"><span class="u-dot"></span>Aura Universe</span>'
        f'<span class="u-meta">{html.escape(span_lbl)} &middot; {html.escape(src_lbl)}</span>'
        "</div></header>"
        f"{body}"
        "</body></html>"
    )


def write_universe_html(
    df: pd.DataFrame,
    activities: list[dict[str, Any]] | None,
    privacy_cfg: PrivacyConfig | None = None,
    sources_used: list[str] | None = None,
    base_dir: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    """Write standalone Universe HTML file with 0600 permissions and return path."""
    date_tag = df["date"].max().strftime("%Y-%m-%d") if (df is not None and not df.empty and "date" in df) else dt.date.today().isoformat()
    if out_path is not None:
        dest = out_path.expanduser()
        dest.parent.mkdir(parents=True, exist_ok=True)
    else:
        target_dir = ensure_private_dir(out_dir(base_dir))
        dest = target_dir / f"aura-universe-{date_tag}.html"
    content = render_universe_standalone_html(df, activities, privacy_cfg=privacy_cfg, sources_used=sources_used)
    dest.write_text(content, encoding="utf-8")
    try:
        os.chmod(dest, 0o600)
    except OSError:
        pass
    if out_path is None:
        latest = dest.parent / "universe-latest.html"
        latest.write_text(content, encoding="utf-8")
        try:
            os.chmod(latest, 0o600)
        except OSError:
            pass
    return dest

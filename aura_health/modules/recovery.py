"""Module: recovery debt and today's readout."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ..findings import Finding, SkippedModule
from ..schema import fmt_clock
from ..sick import assess_latest

BASE_WINDOW = 60
BASE_GAP = 3
MIN_BASE_N = 14
DECAY = 0.7
SERIES_DAYS = 120

# key -> (label, unit, higher_is_better, mad_floor)
STRAIN_SPECS: dict[str, tuple[str, str, bool, float]] = {
    "hrv": ("overnight HRV", " ms", True, 3.0),
    "rhr": ("resting HR", " bpm", False, 1.0),
    "sleep_stress": ("sleep stress", "", False, 2.0),
    "score": ("sleep score", " pts", True, 4.0),
}

TODAY_METRICS: list[tuple[str, str, str, bool, int]] = [
    ("hrv", "HRV", "ms", True, 0),
    ("rhr", "Resting HR", "bpm", False, 0),
    ("sleep_stress", "Sleep stress", "", False, 0),
    ("score", "Sleep score", "pts", True, 0),
    ("in_bed_h", "Time in bed", "h", True, 1),
    ("asleep_h", "Time asleep", "h", True, 1),
    ("resp_avg", "Respiration", "/min", False, 1),
    ("sleep_avg_hr", "Sleep avg HR", "bpm", False, 0),
    ("bb_change", "Body Battery +", "pts", True, 0),
]

_METRIC_ND: dict[str, int] = {key: nd for key, _, _, _, nd in TODAY_METRICS}


def metric_display_decimals(key: str, unit: str = "") -> int:
    """Canonical decimal precision used for both Today display and status bounds."""
    if key in _METRIC_ND:
        return _METRIC_ND[key]
    return 1 if unit.strip() in ("h", "/min") else 0


def _clean_float(val: Any, nd: int = 2) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, nd)


def _band(score_0_100: float) -> str:
    if score_0_100 < 25.0:
        return "recovered"
    if score_0_100 < 50.0:
        return "fine"
    if score_0_100 < 75.0:
        return "strained"
    return "depleted"


def _metric_baseline_stats(
    df: pd.DataFrame,
    t: int,
    col: str,
    clean_arr: np.ndarray,
) -> tuple[float | None, float | None, float | None]:
    """Compute (median, p10, p90) from trailing 60 clean_home nights ending t-3, with graceful fallback."""
    if col not in df.columns:
        return None, None, None
    end_excl = max(0, t - BASE_GAP + 1)
    start_60 = max(0, end_excl - BASE_WINDOW)
    col_vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)

    vals = col_vals[start_60:end_excl][clean_arr[start_60:end_excl]]
    vals = vals[~np.isnan(vals)]
    if len(vals) < MIN_BASE_N:
        prior = col_vals[:end_excl][clean_arr[:end_excl]]
        prior = prior[~np.isnan(prior)]
        vals = prior[-BASE_WINDOW:]
    if len(vals) < 7:
        return None, None, None
    med = float(np.median(vals))
    p10, p90 = np.percentile(vals, [10.0, 90.0])
    return med, float(p10), float(p90)


def _resolve_today_idx(work: pd.DataFrame) -> int:
    """Index of the latest night with sleep data (matching recovery.run)."""
    if "sleep_present" in work.columns:
        present = np.where((pd.to_numeric(work["sleep_present"], errors="coerce").fillna(0.0) == 1.0).to_numpy())[0]
        if len(present):
            return int(present[-1])
    return len(work) - 1


def vital_status(
    val: float | None,
    p10: float | None,
    p90: float | None,
    good_hi: bool,
    nd: int | None = None,
) -> str:
    """Classify a single vital against its personal normal band (p10..p90).

    When ``nd`` is provided, compare using values rounded to the same display
    precision (``f"{x:.{nd}f}"``) so the status pill always agrees with the
    displayed range bounds.
    """
    if val is None or p10 is None or p90 is None:
        return "normal"
    if nd is not None:
        v_cmp = float(f"{val:.{nd}f}")
        lo_cmp = float(f"{p10:.{nd}f}")
        hi_cmp = float(f"{p90:.{nd}f}")
    else:
        v_cmp, lo_cmp, hi_cmp = float(val), float(p10), float(p90)
    if good_hi:
        if v_cmp < lo_cmp:
            return "off"
        if v_cmp > hi_cmp:
            return "better"
    else:
        if v_cmp > hi_cmp:
            return "off"
        if v_cmp < lo_cmp:
            return "better"
    return "normal"


def vital_usual_ranges(
    df: pd.DataFrame | None,
    cols: list[str] | tuple[str, ...],
) -> dict[str, tuple[float | None, float | None, float | None]]:
    """Compute (usual_median, p10, p90) for each vital using the canonical Today baseline.

    Shared by Today hero range bars, signal-off verdicts, and sparkline shaded bands.
    """
    if df is None or not len(df):
        return {c: (None, None, None) for c in cols}
    work = df.sort_values("date").reset_index(drop=True) if "date" in df.columns else df.reset_index(drop=True)
    clean_arr = (
        work["clean_home"].fillna(False).astype(bool).to_numpy()
        if "clean_home" in work.columns
        else np.ones(len(work), dtype=bool)
    )
    today_idx = _resolve_today_idx(work)
    return {c: _metric_baseline_stats(work, today_idx, c, clean_arr) for c in cols}


def run(df: pd.DataFrame) -> tuple[list[Finding], dict[str, Any]]:
    if df is None or df.empty:
        return [], {
            "skipped": SkippedModule("recovery", "Recovery debt & Today", "No data available.", ["sleep", "hrv or rhr"])
        }

    avail_strain = [c for c in STRAIN_SPECS if c in df.columns and df[c].notna().sum() >= 20]
    has_sleep = "sleep_present" in df.columns and (df["sleep_present"] == 1).sum() >= 20
    if not has_sleep or not avail_strain:
        return [], {
            "skipped": SkippedModule(
                "recovery",
                "Recovery debt & Today",
                "Needs at least 20 nights of sleep and HRV or resting HR data — connect Garmin Connect or import Apple Health / Health Connect.",
                ["sleep", "hrv or rhr"],
            )
        }

    work = df.sort_values("date").reset_index(drop=True).copy()
    work["date"] = pd.to_datetime(work["date"])
    n = len(work)
    clean_arr = work["clean_home"].astype(bool).to_numpy()
    sleep_ok = (work["sleep_present"] == 1.0).to_numpy()

    present_idx = np.where(sleep_ok)[0]
    today_idx = int(present_idx[-1])
    today_date = work.loc[today_idx, "date"]

    dur_col = "in_bed_h" if ("in_bed_h" in work.columns and work["in_bed_h"].notna().sum() >= 15) else "asleep_h"
    if dur_col in work.columns:
        dur_vals = pd.to_numeric(work.loc[work["clean_home"].astype(bool), dur_col], errors="coerce").dropna()
        target_dur_h = float(dur_vals.median()) if len(dur_vals) >= 10 else 8.0
        dur_arr = pd.to_numeric(work[dur_col], errors="coerce").to_numpy(dtype=float)
    else:
        target_dur_h = 8.0
        dur_arr = np.full(n, np.nan)

    arrays: dict[str, np.ndarray] = {
        col: pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=float) for col in avail_strain
    }

    raw_debt = np.full(n, np.nan, dtype=float)
    strain_arr = np.full(n, np.nan, dtype=float)
    last_base: dict[str, tuple[float, float]] = {}
    today_zs: dict[str, float] = {}
    today_bases: dict[str, tuple[float, float]] = {}

    curr_debt = 0.0
    for t in range(n):
        end_excl = max(0, t - BASE_GAP + 1)
        win_start = max(0, end_excl - BASE_WINDOW)
        win_clean = clean_arr[win_start:end_excl]

        cur_bases: dict[str, tuple[float, float]] = {}
        for col in avail_strain:
            _, _, _, floor = STRAIN_SPECS[col]
            vals = arrays[col][win_start:end_excl][win_clean]
            vals = vals[~np.isnan(vals)]
            if len(vals) >= MIN_BASE_N:
                med = float(np.median(vals))
                mad = max(float(np.median(np.abs(vals - med)) * 1.4826), floor)
                last_base[col] = (med, mad)
            if col in last_base:
                cur_bases[col] = last_base[col]

        if sleep_ok[t]:
            zs_clipped: list[float] = []
            zs_raw: dict[str, float] = {}
            for col in avail_strain:
                _, _, good_hi, _ = STRAIN_SPECS[col]
                x = arrays[col][t]
                if col in cur_bases and not math.isnan(x):
                    med, mad = cur_bases[col]
                    z = (med - x) / mad if good_hi else (x - med) / mad
                    zs_raw[col] = z
                    zs_clipped.append(float(np.clip(z, -2.0, 4.0)))
            if zs_clipped:
                st = float(np.mean(zs_clipped))
                ib = dur_arr[t]
                if not math.isnan(ib):
                    st += 0.5 * max(0.0, target_dur_h - ib)
                strain_arr[t] = st
                curr_debt = max(0.0, DECAY * curr_debt + st)
                if t == today_idx:
                    today_zs = zs_raw
                    today_bases = dict(cur_bases)
            else:
                curr_debt = DECAY * curr_debt
        else:
            curr_debt = DECAY * curr_debt

        raw_debt[t] = curr_debt

    valid_debt = raw_debt[~np.isnan(raw_debt)]
    if len(valid_debt) < 10:
        return [], {
            "skipped": SkippedModule("recovery", "Recovery debt & Today", "Not enough nights to scale recovery debt.", avail_strain)
        }

    p95 = float(np.percentile(valid_debt, 95.0))
    if p95 <= 0:
        p95 = float(np.max(valid_debt)) or 1.0
    debt_score = np.minimum(100.0, 100.0 * raw_debt / p95)

    today_debt = float(debt_score[today_idx])
    today_raw = float(raw_debt[today_idx])
    today_band = _band(today_debt)
    prev7_idx = today_idx - 7
    trend_7d = (
        float(debt_score[today_idx] - debt_score[prev7_idx])
        if prev7_idx >= 0 and not math.isnan(debt_score[prev7_idx])
        else 0.0
    )

    nights_to_clear = 0
    sim_raw = today_raw
    while (100.0 * sim_raw / p95) >= 25.0 and nights_to_clear < 30:
        sim_raw *= DECAY
        nights_to_clear += 1

    metrics_list: list[dict[str, Any]] = []
    metric_by_key: dict[str, dict[str, Any]] = {}
    for key, label, unit, good_hi, nd in TODAY_METRICS:
        if key not in work.columns or work[key].notna().sum() < 5:
            continue
        val = _clean_float(work.loc[today_idx, key], nd)
        med, p10, p90 = _metric_baseline_stats(work, today_idx, key, clean_arr)
        status = vital_status(val, p10, p90, good_hi, nd=nd)
        item = {
            "key": key,
            "label": label,
            "unit": unit,
            "nd": nd,
            "value": val,
            "usual": med,
            "p10": p10,
            "p90": p90,
            "status": status,
            "better": good_hi,
        }
        metrics_list.append(item)
        metric_by_key[key] = item

    # Lights-out target
    target_bed_h18 = 4.5
    if "bed_h18" in work.columns and work["bed_h18"].notna().sum() >= 15:
        ref_col = "score" if ("score" in work.columns and work["score"].notna().sum() >= 25) else dur_col
        if ref_col in work.columns:
            clean_df = work[work["clean_home"].astype(bool)].dropna(subset=[ref_col, "bed_h18"])
            if len(clean_df) >= 20:
                q80 = float(clean_df[ref_col].quantile(0.80))
                top_q = clean_df[clean_df[ref_col] >= q80]
                if len(top_q) >= 4:
                    target_bed_h18 = float(top_q["bed_h18"].median())
    target_bed_clock = fmt_clock(target_bed_h18) or "22:30"

    sick_info = assess_latest(work)
    core_off = sum(1 for k in ("hrv", "rhr", "sleep_stress", "resp_avg", "sleep_avg_hr") if metric_by_key.get(k, {}).get("status") == "off")
    if (core_off >= 3 or sick_info.get("level") == "likely") and today_band in ("recovered", "fine"):
        today_band = "strained"

    drivers: list[str] = []
    if core_off >= 3:
        drivers.append(
            f"Last night {core_off} core overnight signals sat outside your usual range "
            f"(running recovery debt {today_debt:.0f}/100)."
        )
    ranked_zs = sorted(((k, z) for k, z in today_zs.items() if z >= 0.75), key=lambda kv: -kv[1])
    for k, z in ranked_zs[:2]:
        lab, unit, good_hi, _ = STRAIN_SPECS[k]
        med, _ = today_bases[k]
        val = float(arrays[k][today_idx])
        dir_word = "below" if good_hi else "above"
        size = "far" if z >= 3 else "well" if z >= 1.5 else "a bit"
        drivers.append(f"{lab[0].upper() + lab[1:]} was {val:.0f}{unit} vs usual {med:.0f}{unit} ({size} {dir_word} your baseline).")

    ib_today = dur_arr[today_idx]
    if not math.isnan(ib_today) and (target_dur_h - ib_today) >= 0.5:
        drivers.append(f"Sleep duration was {ib_today:.1f} h, {(target_dur_h - ib_today):.1f} h short of your {target_dur_h:.1f} h median.")

    bed_today = work.loc[today_idx, "bed_h18"] if "bed_h18" in work.columns else np.nan
    if pd.notna(bed_today) and (float(bed_today) >= 6.0 or float(bed_today) > target_bed_h18 + 1.0):
        drivers.append(f"Late lights-out last night ({fmt_clock(float(bed_today))}, vs {target_bed_clock} target).")

    r_slice = work.iloc[max(0, today_idx - 3) : today_idx + 1]
    mi_3d = float(r_slice["run_miles"].fillna(0.0).sum()) if "run_miles" in work.columns else 0.0
    if mi_3d >= 1.0:
        drivers.append(f"Running over the last 3 days: {mi_3d:.1f} mi.")

    if not drivers:
        drivers.append("Overnight recovery signals sit near or better than your usual baseline.")

    tonight = [f"Aim for lights out by {target_bed_clock} for ~{target_dur_h:.1f} h in bed."]
    if today_band in ("strained", "depleted"):
        tonight.append("Keep training easy or rest today until HRV and resting HR rebound.")
    else:
        tonight.append("Recovery debt is manageable; normal activity looks fine.")
    if nights_to_clear > 0:
        n_word = "night" if nights_to_clear == 1 else "nights"
        tonight.append(f"At low strain, recovery debt clears below 25 in ~{nights_to_clear} clean {n_word}.")

    verdict = {
        "depleted": "Accumulated strain is high. Prioritise rest and an early night.",
        "strained": "Some strain is showing up. Keep today lighter and protect tonight's sleep.",
        "fine": "Close to your normal baseline. Normal day and moderate effort look fine.",
        "recovered": "Well recovered compared with your recent clean-home baseline.",
    }[today_band]

    today_ctx = {
        "date": today_date.strftime("%Y-%m-%d"),
        "band": today_band,
        "verdict": verdict,
        "last_night_off": int(core_off),
        "debt": round(today_debt, 1),
        "trend_7d": round(trend_7d, 1),
        "nights_to_clear": int(nights_to_clear),
        "metrics": metrics_list,
        "drivers": drivers,
        "tonight": tonight,
        "sick": sick_info,
    }

    s_start = max(0, today_idx - SERIES_DAYS + 1)
    series_ctx = []
    for i in range(s_start, today_idx + 1):
        series_ctx.append({
            "date": work.loc[i, "date"].strftime("%Y-%m-%d"),
            "debt": _clean_float(debt_score[i], 1),
            "hrv": _clean_float(work.loc[i, "hrv"], 1) if "hrv" in work.columns else None,
            "rhr": _clean_float(work.loc[i, "rhr"], 1) if "rhr" in work.columns else None,
            "score": _clean_float(work.loc[i, "score"], 1) if "score" in work.columns else None,
            "in_bed_h": _clean_float(work.loc[i, "in_bed_h"], 2) if "in_bed_h" in work.columns else None,
        })

    findings: list[Finding] = [
        Finding(
            id="rec_today",
            module="recovery",
            title="Today",
            text=f"As of {today_ctx['date']}, recovery debt is {today_debt:.0f}/100 ({today_band}). " + " ".join(drivers[:2]),
            confidence="info",
            n_text=f"as of {today_ctx['date']}",
            direction="good" if today_band == "recovered" else ("bad" if today_band in ("strained", "depleted") else "neutral"),
            actionable=True,
            details=[
                f"{m['label']}: {m['value']} {m['unit']} (usual {m['usual']:.1f})"
                if m["usual"] is not None
                else f"{m['label']}: {m['value']} {m['unit']}"
                for m in metrics_list
                if m["value"] is not None
            ],
            extra={"band": today_band, "debt": round(today_debt, 1)},
        )
    ]

    last30 = debt_score[max(0, today_idx - 29) : today_idx + 1]
    last30 = last30[~np.isnan(last30)]
    if len(last30) >= 7:
        bands = [_band(float(v)) for v in last30]
        findings.append(
            Finding(
                id="rec_last30",
                module="recovery",
                title="Recovery debt: last 30 days",
                text=(
                    f"Over the last {len(last30)} nights, recovery debt averaged {last30.mean():.1f}/100 "
                    f"({bands.count('recovered')} recovered, {bands.count('fine')} fine, "
                    f"{bands.count('strained')} strained, {bands.count('depleted')} depleted)."
                ),
                confidence="info",
                n_text=f"n={len(last30)} nights",
                direction="neutral",
            )
        )

    return findings, {"today": today_ctx, "series": series_ctx}

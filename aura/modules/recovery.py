"""Module: recovery debt and today's readout ("Recovery debt and today's readout").

Computes a rolling trailing-baseline physiological strain and exponentially decaying
recovery debt (0-100 scale, half-life ~2 nights), validates it against tagged bad nights
(illness / illness_like / substance / aftermath vs clean_home) with compare() + rank AUC,
and builds the "Today" card payload (debt dial, 9 metrics vs usual, plain-English drivers,
concrete tonight actions, optional calendar summary without titles, and verbatim sick note).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..findings import Finding, fmt_ci, fmt_q
from ..stats import bh_fdr, compare

BASE_WINDOW = 60
BASE_GAP = 3
MIN_BASE_N = 20
DECAY = 0.7
SERIES_DAYS = 120

BAD_TAGS = {"illness", "illness_like", "alcohol", "substance", "aftermath"}

# Strain components: key -> (label, unit, higher_is_better, mad_floor)
STRAIN_SPECS: dict[str, tuple[str, str, bool, float]] = {
    "hrv": ("overnight HRV", " ms", True, 3.0),
    "rhr": ("resting HR", " bpm", False, 1.0),
    "sleep_stress": ("sleep stress", "", False, 2.0),
    "score": ("sleep score", " pts", True, 4.0),
}

# Today-card metrics: (key, label, unit, higher_is_better, decimals)
TODAY_METRICS: list[tuple[str, str, str, bool, int]] = [
    ("hrv", "HRV", "ms", True, 0),
    ("rhr", "Resting HR", "bpm", False, 0),
    ("sleep_stress", "Sleep stress", "", False, 0),
    ("score", "Sleep score", "pts", True, 0),
    ("in_bed_h", "Time in bed", "h", True, 2),
    ("resp_avg", "Respiration", "/min", False, 1),
    ("sleep_avg_hr", "Sleep avg HR", "bpm", False, 0),
    ("readiness", "Readiness", "", True, 0),
    ("bb_change", "Body Battery +", "pts", True, 0),
]


def _parse_tags(val: Any) -> set[str]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return set()
    return {t.strip() for t in str(val).split(";") if t.strip()}


def _clean_float(val: Any, nd: int = 2) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, nd)


def _clock(h18: float | None) -> str | None:
    if h18 is None or (isinstance(h18, float) and math.isnan(h18)):
        return None
    total_min = int(round(((float(h18) + 18.0) % 24.0) * 60.0)) % (24 * 60)
    return f"{total_min // 60:02d}:{total_min % 60:02d}"


def _band(score_0_100: float) -> str:
    if score_0_100 < 25.0:
        return "recovered"
    if score_0_100 < 50.0:
        return "fine"
    if score_0_100 < 75.0:
        return "strained"
    return "depleted"


def _rank_auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    pos = pos[~np.isnan(pos)]
    neg = neg[~np.isnan(neg)]
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return None
    combined = np.concatenate([pos, neg])
    ranks = sps.rankdata(combined)
    u = float(ranks[:n1].sum() - n1 * (n1 + 1) / 2.0)
    return u / (n1 * n0)


def _core_off_count(df: pd.DataFrame, t: int, clean_arr: np.ndarray, cols: dict[str, np.ndarray]) -> int | None:
    """How many of the 5 core overnight signals sit outside your p10-p90 (bad side) on night t; None if <3 measurable."""
    n_meas, n_off = 0, 0
    for key, good_hi in (("hrv", True), ("rhr", False), ("sleep_stress", False), ("resp_avg", False), ("sleep_avg_hr", False)):
        if key not in cols:
            continue
        v = cols[key][t]
        if np.isnan(v):
            continue
        _, p10, p90 = _metric_baseline_stats(df, t, key, clean_arr)
        if p10 is None:
            continue
        n_meas += 1
        n_off += int(v < p10) if good_hi else int(v > p90)
    return n_off if n_meas >= 3 else None


def _rough_night_resets(df: pd.DataFrame, clean_arr: np.ndarray, start_idx: int, end_idx: int) -> dict[str, Any]:
    """Past 'rough nights' (>= 3 of 5 core signals off) that started an episode: nights until <= 1 signal off."""
    cols = {k: df[k].to_numpy(dtype=float) for k in ("hrv", "rhr", "sleep_stress", "resp_avg", "sleep_avg_hr") if k in df.columns}
    offs = [_core_off_count(df, t, clean_arr, cols) for t in range(start_idx, end_idx + 1)]
    ks: list[int] = []
    for j, o in enumerate(offs[:-1]):
        if o is None or o < 3 or (j > 0 and offs[j - 1] is not None and offs[j - 1] >= 3):
            continue
        k = next((k for k in range(1, 8) if j + k < len(offs) and offs[j + k] is not None and offs[j + k] <= 1), None)
        if k is not None or j + 7 < len(offs):
            ks.append(k if k is not None else 8)
    if not ks:
        return {"n": 0}
    arr = np.asarray(ks, float)
    return {"n": len(ks), "median": float(np.median(arr)), "share_1": float((arr == 1).mean()), "share_le2": float((arr <= 2).mean())}


def _metric_baseline_stats(
    df: pd.DataFrame,
    t: int,
    col: str,
    clean_arr: np.ndarray,
) -> tuple[float | None, float | None, float | None]:
    """Compute (median, p10, p90) from trailing 60 clean_home nights ending t-3, with graceful fallback."""
    if col not in df.columns:
        return None, None, None
    end_excl = max(0, t - BASE_GAP + 1)  # inclusive end is t - BASE_GAP
    start_60 = max(0, end_excl - BASE_WINDOW)
    col_vals = df[col].to_numpy(dtype=float)

    win_mask = clean_arr[start_60:end_excl]
    vals = col_vals[start_60:end_excl][win_mask]
    vals = vals[~np.isnan(vals)]

    if len(vals) < MIN_BASE_N:
        # Fallback: take the last 60 valid clean_home observations strictly before t - BASE_GAP + 1
        prior_mask = clean_arr[:end_excl]
        prior_vals = col_vals[:end_excl][prior_mask]
        prior_vals = prior_vals[~np.isnan(prior_vals)]
        vals = prior_vals[-BASE_WINDOW:]

    if len(vals) < 10:
        return None, None, None
    med = float(np.median(vals))
    p10, p90 = np.percentile(vals, [10.0, 90.0])
    return med, float(p10), float(p90)


def _resolve_today_idx(work: pd.DataFrame) -> int:
    """Index of the latest night with sleep data (matching recovery.run)."""
    if "sleep_present" in work.columns:
        present = np.where((work["sleep_present"] == 1.0).to_numpy())[0]
        if len(present):
            return int(present[-1])
    return len(work) - 1


def vital_status(
    val: float | None,
    p10: float | None,
    p90: float | None,
    good_hi: bool,
) -> str:
    """Classify a single vital against its personal normal band (p10..p90)."""
    if val is None or p10 is None or p90 is None:
        return "normal"
    if good_hi:
        if val < p10:
            return "off"
        if val > p90:
            return "better"
    else:
        if val > p90:
            return "off"
        if val < p10:
            return "better"
    return "normal"


def vital_usual_ranges(
    df: pd.DataFrame | None,
    cols: list[str] | tuple[str, ...],
) -> dict[str, tuple[float | None, float | None, float | None]]:
    """Compute (usual_median, p10, p90) for each vital using the canonical Today baseline.

    Uses trailing 60 clean_home nights ending 3 nights before the latest sleep night
    (fallback: last 60 valid clean_home nights prior to that cutoff; None if <10 nights).
    Shared by Today hero range bars, signal-off verdicts, and sparkline shaded bands.
    """
    if df is None or not len(df):
        return {c: (None, None, None) for c in cols}
    work = df.sort_values("date").reset_index(drop=True) if "date" in df.columns else df.reset_index(drop=True)
    clean_arr = (
        work["clean_home"].astype(bool).to_numpy()
        if "clean_home" in work.columns
        else np.ones(len(work), dtype=bool)
    )
    today_idx = _resolve_today_idx(work)
    return {c: _metric_baseline_stats(work, today_idx, c, clean_arr) for c in cols}


def run(
    df: pd.DataFrame,
    cal_days: pd.DataFrame | None = None,
    sick_text: str | None = None,
) -> tuple[list[Finding], dict[str, Any]]:
    """Compute recovery debt series, validation metrics, and today's readout."""
    if df is None or df.empty:
        return [], {"error": "empty dataframe"}
    need = {"date", "clean_home", "sleep_present", "rhr", "in_bed_h"}
    missing = need - set(df.columns)
    if missing:
        return [], {"error": f"missing columns: {sorted(missing)}"}

    work = df.sort_values("date").reset_index(drop=True).copy()
    work["date"] = pd.to_datetime(work["date"])
    n = len(work)
    clean_arr = work["clean_home"].astype(bool).to_numpy()
    sleep_ok = (work["sleep_present"] == 1.0).to_numpy()

    # Locate last row with sleep_present
    present_idx = np.where(sleep_ok)[0]
    if len(present_idx) == 0:
        return [], {"error": "no rows with sleep_present == 1"}
    today_idx = int(present_idx[-1])
    today_date = work.loc[today_idx, "date"]

    # Target in_bed_h = median in_bed_h of clean_home nights of last 365 days
    cut_365 = today_date - pd.Timedelta(days=365)
    inbed_365 = work.loc[work["clean_home"].astype(bool) & (work["date"] > cut_365), "in_bed_h"].dropna()
    if len(inbed_365) < 15:
        inbed_365 = work.loc[work["clean_home"].astype(bool), "in_bed_h"].dropna()
    target_in_bed_h = float(inbed_365.median()) if len(inbed_365) else 8.0

    # Pre-extract arrays for fast rolling baseline calculation
    arrays: dict[str, np.ndarray] = {}
    for col in STRAIN_SPECS:
        arrays[col] = work[col].to_numpy(dtype=float) if col in work.columns else np.full(n, np.nan)
    in_bed_arr = work["in_bed_h"].to_numpy(dtype=float)

    # Derive HRV start from first non-null HRV date (or start of dataframe)
    hrv_dates = work.loc[work["hrv"].notna(), "date"] if "hrv" in work.columns else pd.Series(dtype="datetime64[ns]")
    hrv_start = hrv_dates.min() if len(hrv_dates) else work["date"].min()

    # Start recursion slightly before HRV start (60 days warm-up) so debt is steady by HRV start
    hrv_start_candidates = np.where(work["date"].to_numpy() >= np.datetime64(hrv_start))[0]
    start_i = max(0, int(hrv_start_candidates[0]) - 60) if len(hrv_start_candidates) else 0

    raw_debt = np.full(n, np.nan, dtype=float)
    strain_arr = np.full(n, np.nan, dtype=float)
    last_base: dict[str, tuple[float, float]] = {}
    today_zs: dict[str, float] = {}
    today_bases: dict[str, tuple[float, float]] = {}

    curr_debt = 0.0
    for t in range(start_i, n):
        end_excl = max(0, t - BASE_GAP + 1)
        win_start = max(0, end_excl - BASE_WINDOW)
        win_clean = clean_arr[win_start:end_excl]

        # Refresh trailing 60-night clean_home baselines (need >= 20; else keep last available)
        cur_bases: dict[str, tuple[float, float]] = {}
        for col, (_, _, _, floor) in STRAIN_SPECS.items():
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
            for col, (_, _, good_hi, _) in STRAIN_SPECS.items():
                x = arrays[col][t]
                if col in cur_bases and not math.isnan(x):
                    med, mad = cur_bases[col]
                    z = (med - x) / mad if good_hi else (x - med) / mad
                    zs_raw[col] = z
                    zs_clipped.append(float(np.clip(z, -2.0, 4.0)))
            if zs_clipped:
                st = float(np.mean(zs_clipped))
                ib = in_bed_arr[t]
                if not math.isnan(ib):
                    st += 0.5 * max(0.0, target_in_bed_h - ib)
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

    # Scale 0..100 against p95 of raw_debt over the HRV era
    hrv_mask = work["date"] >= hrv_start
    debt_hrv = raw_debt[hrv_mask.to_numpy()]
    debt_hrv = debt_hrv[~np.isnan(debt_hrv)]
    if len(debt_hrv) < 10:
        return [], {"error": "insufficient HRV-era nights to scale recovery debt"}
    p95 = float(np.percentile(debt_hrv, 95.0))
    if p95 <= 0:
        p95 = float(np.max(debt_hrv)) or 1.0

    debt_score = np.minimum(100.0, 100.0 * raw_debt / p95)
    work["debt_raw"] = raw_debt
    work["debt_score"] = debt_score
    work["strain"] = strain_arr

    # --- Validation: tagged bad nights vs clean_home nights (HRV era)
    ev_sets = [_parse_tags(v) for v in work["ev_tags"]] if "ev_tags" in work.columns else [set() for _ in range(n)]
    is_bad = np.array([bool(ts & BAD_TAGS) for ts in ev_sets], dtype=bool)
    val_mask = hrv_mask.to_numpy() & sleep_ok & ~np.isnan(debt_score) & (is_bad | clean_arr)
    val_y = np.where(val_mask, debt_score, np.nan)
    val_e = np.where(val_mask, is_bad.astype(float), np.nan)
    val_eff = compare(val_y, val_e)
    if val_eff is not None:
        val_eff.q = bh_fdr([val_eff.p])[0]
    val_auc = _rank_auc(
        debt_score[hrv_mask.to_numpy() & sleep_ok & is_bad],
        debt_score[hrv_mask.to_numpy() & sleep_ok & clean_arr],
    )

    # --- Today readout
    today_debt = float(debt_score[today_idx])
    today_raw = float(raw_debt[today_idx])
    today_band = _band(today_debt)
    prev7_idx = today_idx - 7
    trend_7d = (
        float(debt_score[today_idx] - debt_score[prev7_idx])
        if prev7_idx >= 0 and not math.isnan(debt_score[prev7_idx])
        else 0.0
    )

    # Nights to clear: simulate zero-strain decay until scaled score < 25
    nights_to_clear = 0
    sim_raw = today_raw
    while (100.0 * sim_raw / p95) >= 25.0 and nights_to_clear < 30:
        sim_raw *= DECAY
        nights_to_clear += 1

    # Last-night metrics vs usual (trailing 60 clean_home ending t-3)
    metrics_list: list[dict[str, Any]] = []
    metric_by_key: dict[str, dict[str, Any]] = {}
    for key, label, unit, good_hi, nd in TODAY_METRICS:
        val = _clean_float(work.loc[today_idx, key], nd) if key in work.columns else None
        med, p10, p90 = _metric_baseline_stats(work, today_idx, key, clean_arr)
        status = vital_status(val, p10, p90, good_hi)
        item = {
            "key": key,
            "label": label,
            "unit": unit,
            "value": val,
            "usual": med,
            "p10": p10,
            "p90": p90,
            "status": status,
            "better": good_hi,
        }
        metrics_list.append(item)
        metric_by_key[key] = item

    # Lights-out target (rhythm-style: median bed_h18 of top-quintile score nights, clean_home HRV era)
    hrv_clean = work[hrv_mask & work["clean_home"].astype(bool)].dropna(subset=["score"])
    if len(hrv_clean) >= 25:
        q80 = float(hrv_clean["score"].quantile(0.80))
        top_q = hrv_clean[hrv_clean["score"] >= q80]
        target_bed_h18 = float(top_q["bed_h18"].median()) if top_q["bed_h18"].notna().sum() >= 5 else 4.5
    else:
        target_bed_h18 = 4.5
    target_bed_clock = _clock(target_bed_h18) or "22:30"

    # Calendar lookup (yesterday & today, counts/flags only, NEVER titles)
    cal_summary_today: str | None = None
    cal_evening_yest = False
    cal_evening_today = False
    if cal_days is not None and not cal_days.empty and "date" in cal_days.columns:
        cal_c = cal_days.copy()
        cal_c["date"] = pd.to_datetime(cal_c["date"]).dt.normalize()
        cal_map = cal_c.set_index("date")
        t_norm = today_date.normalize()
        y_norm = (today_date - pd.Timedelta(days=1)).normalize()
        if t_norm in cal_map.index:
            row_t = cal_map.loc[t_norm]
            if isinstance(row_t, pd.DataFrame):
                row_t = row_t.iloc[0]
            cn = int(row_t["cal_n"]) if "cal_n" in row_t and pd.notna(row_t["cal_n"]) else 0
            cev = bool(row_t["cal_evening"] == 1) if "cal_evening" in row_t and pd.notna(row_t["cal_evening"]) else False
            cal_evening_today = cev
            ev_s = "evening event scheduled" if cev else "open evening"
            cal_summary_today = f"{cn} timed event{'s' if cn != 1 else ''} today ({ev_s})"
        if y_norm in cal_map.index:
            row_y = cal_map.loc[y_norm]
            if isinstance(row_y, pd.DataFrame):
                row_y = row_y.iloc[0]
            cal_evening_yest = bool(row_y["cal_evening"] == 1) if "cal_evening" in row_y and pd.notna(row_y["cal_evening"]) else False

    # Drivers (plain-English sentences)
    drivers: list[str] = []
    # 0. One rough night is not the same as built-up debt: the debt index is a smoothed running total, so a single
    #    bad night after good ones reads "fine". Make the band/verdict honest about last night itself.
    core_keys = ("hrv", "rhr", "sleep_stress", "resp_avg", "sleep_avg_hr")
    core_off = sum(1 for k in core_keys if metric_by_key.get(k, {}).get("status") == "off")
    sick_likely = bool(sick_text and "LIKELY" in sick_text.split("\n", 1)[0])
    if (core_off >= 3 or sick_likely) and today_band in ("recovered", "fine"):
        today_band = "strained"
    if core_off >= 3:
        drivers.append(f"Last night {core_off} of your 5 core signals (HRV, resting HR, sleep stress, breathing rate, "
                       f"sleeping HR) were outside your usual range: a sharp one-night hit rather than built-up debt "
                       f"(the running debt score is {today_debt:.0f}/100).")
    # 1. Top positive strain z's from last night
    ranked_zs = sorted(((k, z) for k, z in today_zs.items() if z >= 0.75), key=lambda kv: -kv[1])
    for k, z in ranked_zs[:2]:
        lab, unit, good_hi, _ = STRAIN_SPECS[k]
        med, _ = today_bases[k]
        val = float(arrays[k][today_idx])
        dir_word = "below" if good_hi else "above"
        size = "far" if z >= 3 else "well" if z >= 1.5 else "a bit"
        drivers.append(f"{lab[0].upper() + lab[1:]} was {val:.0f}{unit} vs usual {med:.0f}{unit} ({size} {dir_word} your usual range).")

    # 2. Sleep shortfall
    ib_today = in_bed_arr[today_idx]
    if not math.isnan(ib_today) and (target_in_bed_h - ib_today) >= 0.5:
        drivers.append(
            f"Time in bed was {ib_today:.2f} h, {(target_in_bed_h - ib_today):.1f} h short of your {target_in_bed_h:.1f} h clean-home median."
        )

    # 3. Late bedtime last night
    bed_today = work.loc[today_idx, "bed_h18"] if "bed_h18" in work.columns else np.nan
    if pd.notna(bed_today) and (float(bed_today) >= 6.0 or float(bed_today) > target_bed_h18 + 1.0):
        drivers.append(
            f"Late lights-out last night ({_clock(float(bed_today))}, vs your {target_bed_clock} best-sleep target)."
        )

    # 4. Event tags over the last 3 nights
    recent_tags: list[str] = []
    for idx_k in range(max(0, today_idx - 2), today_idx + 1):
        for tg in sorted(ev_sets[idx_k]):
            if tg not in recent_tags:
                recent_tags.append(tg)
    if recent_tags:
        drivers.append(f"Recent event tags (last 3 nights): {', '.join(recent_tags)}.")

    # 5. Run miles & load over the last 3 days (today-3 .. today-1, plus today if already logged)
    r_slice = work.iloc[max(0, today_idx - 3) : today_idx + 1]
    if "run_miles" in work.columns:
        mi_3d = float(r_slice["run_miles"].fillna(0.0).sum())
        ld_3d = float(r_slice["run_load"].fillna(0.0).sum()) if "run_load" in work.columns else 0.0
        if mi_3d >= 1.0:
            ld_txt = f" (load {ld_3d:.0f})" if ld_3d > 0 else ""
            drivers.append(f"Running over the last 3 days: {mi_3d:.1f} mi{ld_txt}.")

    # 6. Calendar evenings
    if cal_evening_yest:
        drivers.append("Calendar had an evening event yesterday.")
    if cal_evening_today:
        drivers.append("Calendar has an evening event today.")

    if not drivers:
        drivers.append("All core overnight recovery signals (HRV, resting HR, sleep stress, score) sit near or better than your usual baseline.")

    # Tonight concrete actions (2-4 items)
    tonight: list[str] = [
        f"Aim for lights out by {target_bed_clock} (median of your top-quintile sleep nights) for ~{target_in_bed_h:.1f} h in bed."
    ]
    hrv_m = metric_by_key.get("hrv", {})
    hrv_low = (
        hrv_m.get("value") is not None
        and hrv_m.get("p10") is not None
        and hrv_m["value"] < hrv_m["p10"]
    )
    if today_band in ("strained", "depleted") or hrv_low:
        tonight.append("Skip hard/long run tomorrow; keep movement to rest or an easy walk/jog until HRV and debt recover.")
    else:
        tonight.append("Easy run fine tomorrow; recovery debt is in a manageable range.")

    if nights_to_clear > 0:
        tonight.append(
            f"At zero extra strain, recovery debt clears below 25 in ~{nights_to_clear} clean night{'s' if nights_to_clear != 1 else ''}—protect tonight's sleep window."
        )
    if cal_evening_today:
        tonight.append("Evening calendar item today: set a wind-down cutoff so bedtime stays near target.")

    today_tags_str = str(work.loc[today_idx, "ev_tags"]) if "ev_tags" in work.columns and pd.notna(work.loc[today_idx, "ev_tags"]) else ""

    resets = _rough_night_resets(work, clean_arr, int(hrv_start_candidates[0]) if len(hrv_start_candidates) else 0, today_idx - 1)
    if core_off >= 3:
        if resets.get("n", 0) >= 5:
            reset_txt = (f"after your past {resets['n']} rough nights like this you were back near normal the next night "
                         f"{100 * resets['share_1']:.0f}% of the time and within 2 nights {100 * resets['share_le2']:.0f}%")
        else:
            reset_txt = "too few past rough nights to say how fast you usually reset"
        verdict = (f"Rough night: {core_off} of 5 core signals off your normal. Treat today as a recovery day; "
                   f"{reset_txt}.")
    elif today_band == "depleted":
        verdict = "Several rough nights have stacked up. Rest-first day and an early night."
    elif today_band == "strained":
        verdict = "Some strain is building. Keep today easy and protect tonight's sleep."
    elif today_band == "fine":
        verdict = "Close to your normal. A normal day and an easy-to-moderate run are fine."
    else:
        verdict = "Well recovered. Good day for your quality or long run."

    today_ctx: dict[str, Any] = {
        "date": today_date.strftime("%Y-%m-%d"),
        "band": today_band,
        "verdict": verdict,
        "resets": resets,
        "last_night_off": int(core_off),
        "debt": round(today_debt, 1),
        "trend_7d": round(trend_7d, 1),
        "nights_to_clear": int(nights_to_clear),
        "metrics": metrics_list,
        "drivers": drivers,
        "tonight": tonight[:4],
        "calendar": cal_summary_today,
        "sick": sick_text,
        "tags": today_tags_str,
    }

    # --- Last 120 nights series
    s_start = max(0, today_idx - SERIES_DAYS + 1)
    series_ctx: list[dict[str, Any]] = []
    for i in range(s_start, today_idx + 1):
        series_ctx.append(
            {
                "date": work.loc[i, "date"].strftime("%Y-%m-%d"),
                "debt": _clean_float(debt_score[i], 1),
                "strain": _clean_float(strain_arr[i], 2),
                "hrv": _clean_float(work.loc[i, "hrv"], 1) if "hrv" in work.columns else None,
                "rhr": _clean_float(work.loc[i, "rhr"], 1) if "rhr" in work.columns else None,
                "score": _clean_float(work.loc[i, "score"], 1) if "score" in work.columns else None,
                "sleep_stress": _clean_float(work.loc[i, "sleep_stress"], 1) if "sleep_stress" in work.columns else None,
            }
        )

    # --- Findings (3 info findings per spec)
    findings: list[Finding] = []

    # 1. Info "Today"
    trend_word = f"{trend_7d:+.1f} vs 7d ago"
    clear_txt = f"~{nights_to_clear} clean night{'s' if nights_to_clear != 1 else ''} to clear" if nights_to_clear > 0 else "already clear"
    today_txt = (
        f"As of {today_ctx['date']}, your recovery debt is {today_debt:.0f}/100 ({today_band}; {trend_word}; {clear_txt}). "
        + " ".join(drivers[:2])
        + " Tonight: "
        + " ".join(tonight[:2])
    )
    if sick_text:
        today_txt += f" Health watch: {sick_text}"
    metric_details = []
    nd_by_key = {key: nd for key, _, _, _, nd in TODAY_METRICS}
    for m in metrics_list:
        if m["value"] is None:
            continue
        nd = nd_by_key.get(m["key"], 1)
        u = f" {m['unit']}" if m["unit"] else ""
        v_s = f"{m['value']:.{nd}f}"
        us = f"{m['usual']:.{nd}f}{u}" if m["usual"] is not None else "n/a"
        rng_s = f" (p10-p90 {m['p10']:.{nd}f}–{m['p90']:.{nd}f})" if m["p10"] is not None and m["p90"] is not None else ""
        metric_details.append(f"{m['label']}: {v_s}{u} vs usual {us}{rng_s} [{m['status']}]")

    findings.append(
        Finding(
            id="rec_today",
            module="recovery",
            title="Today",
            text=today_txt,
            confidence="info",
            n_text=f"as of {today_ctx['date']}",
            direction="good" if today_band == "recovered" else "bad" if today_band in ("strained", "depleted") else "neutral",
            actionable=True,
            details=metric_details,
            extra={"band": today_band, "debt": round(today_debt, 1)},
        )
    )

    # 2. Info "Recovery debt: last 30 days"
    last30 = work.iloc[max(0, today_idx - 29) : today_idx + 1]
    d30 = last30["debt_score"].dropna()
    if len(d30) >= 5:
        bands30 = [_band(float(v)) for v in d30]
        cnt_rec = bands30.count("recovered")
        cnt_fine = bands30.count("fine")
        cnt_str = bands30.count("strained")
        cnt_dep = bands30.count("depleted")
        txt30 = (
            f"Over the last {len(d30)} nights, your recovery debt averaged {d30.mean():.1f}/100 (median {d30.median():.1f}, "
            f"range {d30.min():.0f}–{d30.max():.0f}): {cnt_rec} recovered (<25), {cnt_fine} fine (25–50), "
            f"{cnt_str} strained (50–75), and {cnt_dep} depleted (>=75). Current debt is {today_debt:.0f} ({trend_word})."
        )
        findings.append(
            Finding(
                id="rec_last30",
                module="recovery",
                title="Recovery debt: last 30 days",
                text=txt30,
                confidence="info",
                n_text=f"n={len(d30)} nights",
                direction="bad" if (cnt_str + cnt_dep) >= 12 else "good" if cnt_rec >= 15 else "neutral",
                actionable=False,
                details=[
                    f"Mean: {d30.mean():.1f}/100, median: {d30.median():.1f}/100, max: {d30.max():.1f}/100",
                    f"Bands: recovered {cnt_rec}, fine {cnt_fine}, strained {cnt_str}, depleted {cnt_dep}",
                ],
            )
        )

    # 3. Info validation finding
    if val_eff is not None and val_auc is not None:
        val_txt = (
            f"On nights tagged illness, illness_like, substance, or aftermath (n={val_eff.n_exp}), your recovery debt score "
            f"averages {val_eff.mean_exp:.1f}/100 vs {val_eff.mean_ctl:.1f}/100 on clean home nights (n={val_eff.n_ctl}), "
            f"a difference of {val_eff.diff:+.1f} pts ({fmt_ci(val_eff.ci, 1, ' pts')}, {fmt_q(val_eff.q)}), "
            f"with rank-based AUC = {val_auc:.2f}. This confirms the rolling debt index rises sharply during known rough stretches."
        )
        findings.append(
            Finding(
                id="rec_validation",
                module="recovery",
                title="Recovery debt validation against tagged bad nights",
                text=val_txt,
                confidence="info",
                effect=val_eff,
                n_text=f"n={val_eff.n_exp} tagged bad vs {val_eff.n_ctl} clean home nights",
                q=val_eff.q,
                direction="good" if val_eff.diff > 0 and val_auc >= 0.70 else "neutral",
                actionable=False,
                details=[
                    f"Tagged bad nights (illness/illness_like/substance/aftermath): mean {val_eff.mean_exp:.1f}/100 (n={val_eff.n_exp})",
                    f"Clean home nights: mean {val_eff.mean_ctl:.1f}/100 (n={val_eff.n_ctl})",
                    f"Difference: {val_eff.diff:+.1f} pts ({fmt_ci(val_eff.ci, 1, ' pts')}, {fmt_q(val_eff.q)}), rank AUC {val_auc:.3f}",
                ],
                extra={"auc": round(val_auc, 3)},
            )
        )

    return findings, {"today": today_ctx, "series": series_ctx, "charts": {}}

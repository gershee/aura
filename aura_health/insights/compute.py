"""Compute up to 13 generic, strictly gated deep insight cards from normalized user frames.

Every card is computed strictly from the loaded user DataFrames (`df`, `runs_df`), with zero
hardcoded personal numbers, dates, or locations. Unsupported or non-significant cards drop cleanly.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .dataset import build_analysis_tables
from .stats_utils import add_dummies, mae_np, ols_hc3, r2_score_np, ridge_fit_predict, roc_auc


def _r(val: Any, nd: int = 2) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return None if (np.isnan(fv) or np.isinf(fv)) else round(fv, nd)


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return None if (math.isnan(fv) or math.isinf(fv)) else fv
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _boot_mean_ci(arr: Any, n_boot: int = 600, seed: int = 42) -> tuple[float | None, float | None, float | None]:
    vals = np.asarray(arr, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) < 5:
        return None, None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return (
        round(float(vals.mean()), 2),
        round(float(np.percentile(means, 2.5)), 2),
        round(float(np.percentile(means, 97.5)), 2),
    )


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "n/a"
    if p < 0.0001:
        return "<0.0001"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def _fmt_clock(h24: float | None, compact: bool = False) -> str:
    if h24 is None or np.isnan(h24):
        return ""
    total_m = int(round((h24 % 24.0) * 60.0)) % (24 * 60)
    hh, mm = divmod(total_m, 60)
    if compact:
        suf = "a" if hh < 12 else "p"
        h12 = hh % 12 or 12
        return f"{h12}:{mm:02d}{suf}" if mm else f"{h12}{suf}"
    suf = "AM" if hh < 12 else "PM"
    h12 = hh % 12 or 12
    return f"{h12}:{mm:02d} {suf}"


def _fmt_pace(p: float | None) -> str:
    if p is None or np.isnan(p):
        return "n/a"
    tot = int(round(float(p) * 60.0))
    return f"{tot // 60}:{tot % 60:02d}/mi"


def _half_split(sub: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    mid = len(sub) // 2
    return sub.iloc[:mid].copy(), sub.iloc[mid:].copy()


def _safe_ols_coef(
    sub: pd.DataFrame,
    x_cols: list[str],
    y_col: str,
    target: str,
    dummy_cols: list[str] | None = None,
) -> tuple[float | None, float | None, float | None]:
    if len(sub) < max(15, len(x_cols) + 5):
        return None, None, None
    parts = [sub[c].values for c in x_cols]
    names = list(x_cols)
    for dcol in (dummy_cols or []):
        d_arr, d_names = add_dummies(sub, dcol, dcol[:2])
        if d_arr.shape[1] > 0:
            parts.append(d_arr)
            names.extend(d_names)
    X = np.column_stack(parts) if parts else np.empty((len(sub), 0))
    res = ols_hc3(X, sub[y_col].values, names)
    return _r(res["params"].get(target), 3), _r(res["se"].get(target), 3), _r(res["p"].get(target), 5)


# ------------------------------------------------------------------ Card 1: Weekend vs Weekday Late Nights
def _card_1_weekend_bedtime(df: pd.DataFrame, clean: pd.Series) -> dict[str, Any] | None:
    need = ("hrv_dev", "bed_h18", "in_bed_h", "day_stress_avg", "sleep_stress_dev", "score_dev")
    if any(c not in df.columns for c in need):
        return None

    has_cal = ("cal_evening" in df.columns) or ("cal_social" in df.columns)
    cal_eve = df["cal_evening"].fillna(0) if "cal_evening" in df.columns else pd.Series(0, index=df.index)
    cal_soc = df["cal_social"].fillna(0) if "cal_social" in df.columns else pd.Series(0, index=df.index)

    w = pd.DataFrame({
        "date": df["date"],
        "year": df["year"],
        "dow_D": df["dow_num"],
        "wknd": df["dow_num"].isin([4, 5]).astype(int),
        "sat": (df["dow_num"] == 5).astype(int),
        "clean_pair": clean & clean.shift(-1).fillna(False),
        "bed": df["bed_h18"].shift(-1),
        "in_bed": df["in_bed_h"].shift(-1),
        "hrv_dev": df["hrv_dev"].shift(-1),
        "ss_dev": df["sleep_stress_dev"].shift(-1),
        "score_dev": df["score_dev"].shift(-1),
        "rem_dev": df["rem_min_dev"].shift(-1) if "rem_min_dev" in df.columns else np.nan,
        "day_stress": df["day_stress_avg"],
        "run_miles": df["run_miles"].fillna(0.0),
        "cal_any_eve": ((cal_eve == 1) | (cal_soc == 1)).astype(int),
    })
    wc = w[w["clean_pair"] & w["hrv_dev"].notna() & w["bed"].notna()].sort_values("date").copy()
    if len(wc) < 90:
        return None

    bin_edges = [0.0, 5.0, 6.0, 7.5, 14.0]
    bin_labels = ["<11p", "11p\u201312a", "12\u20131:30a", "1:30a+"]
    wc["bed_bin"] = pd.cut(wc["bed"], bins=bin_edges, labels=bin_labels)

    bins_out: list[dict[str, Any]] = []
    for lbl in bin_labels:
        g0 = wc[(wc["bed_bin"] == lbl) & (wc["wknd"] == 0)]
        g1 = wc[(wc["bed_bin"] == lbl) & (wc["wknd"] == 1)]
        if len(g0) < 3 or len(g1) < 3:
            continue
        bins_out.append({
            "label": lbl,
            "wkday_n": int(len(g0)),
            "wkday_hrv": _r(g0["hrv_dev"].mean(), 1),
            "wkday_ss": _r(g0["ss_dev"].mean(), 1),
            "wkday_score": _r(g0["score_dev"].mean(), 1),
            "wknd_n": int(len(g1)),
            "wknd_hrv": _r(g1["hrv_dev"].mean(), 1),
            "wknd_ss": _r(g1["ss_dev"].mean(), 1),
            "wknd_score": _r(g1["score_dev"].mean(), 1),
        })
    if len(bins_out) < 2:
        return None

    late23 = wc[wc["bed"] >= 5.0]
    wk_late = late23[late23["wknd"] == 0]
    we_late = late23[late23["wknd"] == 1]
    if len(wk_late) < 15 or len(we_late) < 10:
        return None

    wk_hrv, wk_ci_lo, wk_ci_hi = _boot_mean_ci(wk_late["hrv_dev"])
    we_hrv, we_ci_lo, we_ci_hi = _boot_mean_ci(we_late["hrv_dev"])
    if wk_hrv is None or we_hrv is None:
        return None

    midlate = wc[(wc["bed"] >= 5.0) & (wc["bed"] < 7.5)].dropna(
        subset=["hrv_dev", "ss_dev", "score_dev", "bed", "in_bed", "day_stress", "run_miles"]
    ).copy()
    if (midlate["wknd"] == 0).sum() < 10 or (midlate["wknd"] == 1).sum() < 8:
        return None

    names = ["wknd", "bed", "in_bed", "day_stress", "run_miles"]
    X_ml = np.column_stack([midlate[c].values for c in names])
    m_hrv = ols_hc3(X_ml, midlate["hrv_dev"].values, names)
    m_ss = ols_hc3(X_ml, midlate["ss_dev"].values, names)
    m_sc = ols_hc3(X_ml, midlate["score_dev"].values, names)

    hrv_pen, hrv_p = float(m_hrv["params"]["wknd"]), float(m_hrv["p"]["wknd"])
    ss_pen, ss_p = float(m_ss["params"]["wknd"]), float(m_ss["p"]["wknd"])
    sc_pen, sc_p = float(m_sc["params"]["wknd"]), float(m_sc["p"]["wknd"])

    sig_hrv = hrv_pen <= -1.0 and hrv_p < 0.05
    sig_ss = ss_pen >= 1.2 and ss_p < 0.05
    sig_sc = sc_pen <= -2.0 and sc_p < 0.05
    borderline = (hrv_pen <= -1.0 and hrv_p < 0.10) or (ss_pen >= 1.2 and ss_p < 0.10) or (sc_pen <= -2.0 and sc_p < 0.10)
    if not (sig_hrv or sig_ss or sig_sc or borderline):
        return None

    tr, te = _half_split(midlate)
    h1_hrv, _, _ = _safe_ols_coef(tr, names, "hrv_dev", "wknd")
    h2_hrv, _, _ = _safe_ols_coef(te, names, "hrv_dev", "wknd")
    h1_sc, _, _ = _safe_ols_coef(tr, names, "score_dev", "wknd")
    h2_sc, _, _ = _safe_ols_coef(te, names, "score_dev", "wknd")
    halves_agree = h1_hrv is not None and h2_hrv is not None and h1_hrv < 0 and h2_hrv < 0
    is_lead = (not (sig_hrv or sig_ss or sig_sc)) or len(midlate) < 60 or not halves_agree

    we_nocal = late23[(late23["wknd"] == 1) & (late23["cal_any_eve"] == 0)] if has_cal else late23.iloc[0:0]
    metrics = {
        "wkday_late_n": int(len(wk_late)),
        "wkday_late_hrv": _r(wk_late["hrv_dev"].mean(), 1),
        "wkday_late_ss": _r(wk_late["ss_dev"].mean(), 1),
        "wkday_late_score": _r(wk_late["score_dev"].mean(), 1),
        "wkday_late_bed": _fmt_clock(18.0 + wk_late["bed"].mean()),
        "wkday_late_inbed": _r(wk_late["in_bed"].mean(), 2),
        "wkday_late_hrv_ci": [wk_ci_lo, wk_ci_hi],
        "wknd_late_n": int(len(we_late)),
        "wknd_late_hrv": _r(we_late["hrv_dev"].mean(), 1),
        "wknd_late_ss": _r(we_late["ss_dev"].mean(), 1),
        "wknd_late_score": _r(we_late["score_dev"].mean(), 1),
        "wknd_late_bed": _fmt_clock(18.0 + we_late["bed"].mean()),
        "wknd_late_inbed": _r(we_late["in_bed"].mean(), 2),
        "wknd_late_hrv_ci": [we_ci_lo, we_ci_hi],
        "wknd_nocal_n": int(len(we_nocal)),
        "wknd_nocal_hrv": _r(we_nocal["hrv_dev"].mean(), 1) if len(we_nocal) >= 8 else None,
        "matched_wkday_n": int((midlate["wknd"] == 0).sum()),
        "matched_wknd_n": int((midlate["wknd"] == 1).sum()),
        "matched_hrv_pen": _r(hrv_pen, 2),
        "matched_hrv_p": _r(hrv_p, 5),
        "matched_ss_pen": _r(ss_pen, 2),
        "matched_ss_p": _r(ss_p, 5),
        "matched_score_pen": _r(sc_pen, 2),
        "matched_score_p": _r(sc_p, 5),
        "h1_n": int(len(tr)),
        "h1_hrv": _r(h1_hrv, 2),
        "h1_score": _r(h1_sc, 2),
        "h2_n": int(len(te)),
        "h2_hrv": _r(h2_hrv, 2),
        "h2_score": _r(h2_sc, 2),
    }

    stats_bullets = [
        f"Past 11:00 PM on Sun\u2013Thu (n={metrics['wkday_late_n']}, avg bed {metrics['wkday_late_bed']}, {metrics['wkday_late_inbed']:.2f} h in bed): HRV {metrics['wkday_late_hrv']:+.1f} ms (95% CI {wk_ci_lo:+.1f} to {wk_ci_hi:+.1f}), sleep stress {metrics['wkday_late_ss']:+.1f}, sleep score {metrics['wkday_late_score']:+.1f} pts.",
        f"Past 11:00 PM on Fri/Sat (n={metrics['wknd_late_n']}, avg bed {metrics['wknd_late_bed']}, {metrics['wknd_late_inbed']:.2f} h in bed): HRV {metrics['wknd_late_hrv']:+.1f} ms (95% CI {we_ci_lo:+.1f} to {we_ci_hi:+.1f}), sleep stress {metrics['wknd_late_ss']:+.1f}, sleep score {metrics['wknd_late_score']:+.1f} pts.",
        f"Matched 11:00 PM\u20131:30 AM window controlling for bedtime, time in bed, day stress, and run miles (n={metrics['matched_wkday_n']} vs {metrics['matched_wknd_n']}): Fri/Sat penalty {metrics['matched_hrv_pen']:+.2f} ms HRV (p={_fmt_p(metrics['matched_hrv_p'])}), {metrics['matched_ss_pen']:+.2f} sleep stress (p={_fmt_p(metrics['matched_ss_p'])}), {metrics['matched_score_pen']:+.2f} sleep score (p={_fmt_p(metrics['matched_score_p'])}).",
    ]
    return {
        "id": "weekend_bedtime",
        "order": 1,
        "kicker": "Weekend sleep",
        "badge": "Early lead" if is_lead else None,
        "chart_data": {"bins": bins_out},
        "metrics": metrics,
        "stats_bullets": stats_bullets,
    }


# ------------------------------------------------------------------ Card 2: Stressor Budget
def _card_2_stressor_budget(df: pd.DataFrame, clean: pd.Series) -> dict[str, Any] | None:
    need = ("hrv_dev", "bed_h18", "day_stress_avg", "sleep_stress_dev", "score_dev")
    if any(c not in df.columns for c in need):
        return None
    clean_rows = df[clean].copy()
    if len(clean_rows) < 120:
        return None

    bed_s = clean_rows["bed_h18"].dropna()
    str_s = clean_rows["day_stress_avg"].dropna()
    run_s = clean_rows.loc[clean_rows["run_miles"].fillna(0) > 0, "run_miles"].dropna()
    load_s = clean_rows.loc[clean_rows["run_load"].fillna(0) > 0, "run_load"].dropna()
    hrv_dev_s = clean_rows["hrv_dev"].dropna()
    if len(bed_s) < 60 or len(str_s) < 60 or len(hrv_dev_s) < 60:
        return None

    late_bed_thr = float(np.clip(round(float(bed_s.quantile(0.75)) * 4.0) / 4.0, 5.0, 6.5))
    hi_stress_thr = int(np.clip(round(float(str_s.quantile(0.75))), 20, 60))
    big_run_mi_thr = float(np.clip(round(float(run_s.quantile(0.75)) * 2.0) / 2.0, 5.0, 12.0)) if len(run_s) >= 20 else 8.0
    big_run_load_thr = float(np.clip(round(float(load_s.quantile(0.75)) / 10.0) * 10.0, 90.0, 200.0)) if len(load_s) >= 20 else 140.0
    mad_hrv = float(1.4826 * np.median(np.abs(hrv_dev_s.values - np.median(hrv_dev_s.values))))
    crash_thr = -round(float(np.clip(0.9 * mad_hrv, 4.0, 8.0)), 1)

    late_bed_lbl = _fmt_clock(18.0 + late_bed_thr, compact=True)
    early_bed_lbl = _fmt_clock(18.0 + late_bed_thr - 0.75)

    st = pd.DataFrame({
        "date": df["date"],
        "dow_D": df["dow_num"],
        "clean_pair": clean & clean.shift(-1).fillna(False),
        "hrv_next": df["hrv_dev"].shift(-1),
        "ss_next": df["sleep_stress_dev"].shift(-1),
        "score_next": df["score_dev"].shift(-1),
        "late_bed": (df["bed_h18"].shift(-1) >= late_bed_thr).astype(int),
        "hi_stress": (df["day_stress_avg"] >= hi_stress_thr).astype(int),
        "big_run": ((df["run_miles"].fillna(0) >= big_run_mi_thr) | (df["run_load"].fillna(0) >= big_run_load_thr)).astype(int),
    })
    stc = st[st["clean_pair"] & st["hrv_next"].notna() & st["score_next"].notna()].sort_values("date").copy()
    if len(stc) < 120:
        return None
    stc["bstack"] = stc["late_bed"] + stc["hi_stress"] + stc["big_run"]
    stc["excess"] = np.maximum(0, stc["bstack"] - 1)

    by_k: list[dict[str, Any]] = []
    for k in (0, 1, 2, 3):
        gk = stc[stc["bstack"] == k]
        by_k.append({
            "k": k,
            "n": int(len(gk)),
            "hrv": _r(gk["hrv_next"].mean(), 1) if len(gk) else None,
            "ss": _r(gk["ss_next"].mean(), 1) if len(gk) else None,
            "score": _r(gk["score_next"].mean(), 1) if len(gk) else None,
            "crash_pct": _r((gk["hrv_next"] <= crash_thr).mean() * 100.0, 1) if len(gk) else None,
        })

    g0, g1, g2p = stc[stc["bstack"] == 0], stc[stc["bstack"] == 1], stc[stc["bstack"] >= 2]
    if len(g0) < 20 or len(g1) < 20 or len(g2p) < 12:
        return None

    k0_crash = float((g0["hrv_next"] <= crash_thr).mean() * 100.0)
    k1_crash = float((g1["hrv_next"] <= crash_thr).mean() * 100.0)
    k2p_crash = float((g2p["hrv_next"] <= crash_thr).mean() * 100.0)
    _, p_hrv_0v2 = stats.ttest_ind(g2p["hrv_next"].values, g0["hrv_next"].values, equal_var=False)

    dd, nd = add_dummies(stc, "dow_D", "d")
    m_sup = ols_hc3(np.column_stack([stc["bstack"], stc["excess"], dd]), stc["score_next"].values, ["step01", "extra_ge2"] + nd)
    sup_extra = float(m_sup["params"]["extra_ge2"])
    sup_p = float(m_sup["p"]["extra_ge2"])

    if k2p_crash < k0_crash + 10.0 or k2p_crash < k1_crash + 5.0:
        return None
    if not (p_hrv_0v2 < 0.05 or sup_p < 0.10):
        return None

    label_map = {
        (0, 0, 0): "No stressors",
        (0, 0, 1): f"Big run ({big_run_mi_thr:g}+ mi)",
        (1, 0, 0): f"Late bed ({late_bed_lbl}+)",
        (0, 1, 0): "High day stress",
        (1, 0, 1): "Late + Big run",
        (1, 1, 0): "Late + Stress",
        (0, 1, 1): "Stress + Big run",
        (1, 1, 1): "All 3 stacked",
    }
    combos: list[dict[str, Any]] = []
    for (lb, hs, br), g in stc.groupby(["late_bed", "hi_stress", "big_run"]):
        if len(g) < 5:
            continue
        k = int(lb + hs + br)
        combos.append({
            "key": f"{lb}{hs}{br}",
            "label": label_map[(int(lb), int(hs), int(br))],
            "k": k,
            "n": int(len(g)),
            "hrv": _r(g["hrv_next"].mean(), 1),
            "ss": _r(g["ss_next"].mean(), 1),
            "score": _r(g["score_next"].mean(), 1),
            "crash_pct": _r((g["hrv_next"] <= crash_thr).mean() * 100.0, 1),
        })
    combos.sort(key=lambda c: (0 if c["k"] <= 1 else 1, c["crash_pct"] or 0.0))
    if len([c for c in combos if c["k"] <= 1]) < 2 or len([c for c in combos if c["k"] >= 2]) < 1:
        return None

    tr, te = _half_split(stc)
    h1_k0 = _r((tr[tr["bstack"] == 0]["hrv_next"] <= crash_thr).mean() * 100.0, 0) if (tr["bstack"] == 0).sum() >= 5 else None
    h1_k2 = _r((tr[tr["bstack"] >= 2]["hrv_next"] <= crash_thr).mean() * 100.0, 0) if (tr["bstack"] >= 2).sum() >= 5 else None
    h2_k0 = _r((te[te["bstack"] == 0]["hrv_next"] <= crash_thr).mean() * 100.0, 0) if (te["bstack"] == 0).sum() >= 5 else None
    h2_k2 = _r((te[te["bstack"] >= 2]["hrv_next"] <= crash_thr).mean() * 100.0, 0) if (te["bstack"] >= 2).sum() >= 5 else None
    halves_agree = all(v is not None for v in (h1_k0, h1_k2, h2_k0, h2_k2)) and h1_k2 > h1_k0 and h2_k2 > h2_k0
    is_lead = (len(g2p) < 20) or (p_hrv_0v2 >= 0.05) or (not halves_agree)

    k2_display_crash = by_k[2]["crash_pct"] if (by_k[2]["n"] >= 8 and by_k[2]["crash_pct"] is not None) else round(k2p_crash, 1)
    metrics = {
        "n_total": int(len(stc)),
        "late_bed_label": late_bed_lbl,
        "early_bed_label": early_bed_lbl,
        "hi_stress_thr": int(hi_stress_thr),
        "big_run_mi_thr": big_run_mi_thr,
        "crash_thr": crash_thr,
        "k0_n": by_k[0]["n"],
        "k0_crash": by_k[0]["crash_pct"],
        "k1_n": by_k[1]["n"],
        "k1_crash": by_k[1]["crash_pct"],
        "k2_n": int(len(g2p)),
        "k2_crash": k2_display_crash,
        "k2p_crash": round(k2p_crash, 1),
        "k2p_hrv": _r(g2p["hrv_next"].mean(), 1),
        "k2p_score": _r(g2p["score_next"].mean(), 1),
        "p_hrv_0v2": _r(p_hrv_0v2, 5),
        "superadd_extra_score": _r(sup_extra, 2),
        "superadd_p": _r(sup_p, 4),
    }

    stats_bullets = [
        f"Empirical thresholds: late bed {late_bed_lbl}+, high day stress {hi_stress_thr}+, big run {big_run_mi_thr:g}+ mi (HRV crash = {crash_thr:+.1f} ms or worse).",
        f"Clean nights (n={metrics['n_total']}): 0 stressors {by_k[0]['crash_pct']:.1f}% crash; 1 stressor {by_k[1]['crash_pct']:.1f}% crash; 2+ stressors {metrics['k2p_crash']:.1f}% crash (HRV {metrics['k2p_hrv']:+.1f} ms, p={_fmt_p(metrics['p_hrv_0v2'])}).",
        f"Day-of-week adjusted super-additivity test on sleep score: extra penalty at 2+ stressors is {metrics['superadd_extra_score']:+.2f} pts (p={_fmt_p(metrics['superadd_p'])}).",
    ]
    return {
        "id": "stressor_budget",
        "order": 2,
        "kicker": "Daily load",
        "badge": "Early lead" if is_lead else None,
        "chart_data": {"by_k": by_k, "combos": combos},
        "metrics": metrics,
        "stats_bullets": stats_bullets,
    }


# ------------------------------------------------------------------ Card 3: 9 PM Pre-Bed Forecaster
def _card_3_prebed_forecaster(df: pd.DataFrame, clean: pd.Series) -> dict[str, Any] | None:
    core_req = ("hrv", "sleep_stress", "rhr", "rhr_cbase", "in_bed_h", "day_stress_avg", "day_stress_avg_cbase", "day_steps", "day_steps_cbase")
    if any(c not in df.columns for c in core_req):
        return None

    d = df.sort_values("date").copy()
    d["hrv_7d_causal"] = d["hrv"].rolling(7, min_periods=4).mean()
    d["ss_7d_causal"] = d["sleep_stress"].rolling(7, min_periods=4).mean()

    F_dict: dict[str, Any] = {
        "date": d["date"],
        "clean_pair": clean & clean.shift(-1).fillna(False),
        "y_hrv": d["hrv"].shift(-1),
        "y_hrv_vs7": d["hrv"].shift(-1) - d["hrv_7d_causal"],
        "y_ss": d["sleep_stress"].shift(-1),
        "y_ss_vs7": d["sleep_stress"].shift(-1) - d["ss_7d_causal"],
        "base7_hrv": d["hrv_7d_causal"],
        "prev_hrv": d["hrv"],
        "prev_ss": d["sleep_stress"],
        "prev_hrv_vs7": d["hrv"] - d["hrv_7d_causal"],
        "prev_rhr_vs28": d["rhr"] - d["rhr_cbase"],
        "prev_ss_vs7": d["sleep_stress"] - d["ss_7d_causal"],
        "prev_in_bed": d["in_bed_h"],
        "day_stress_cdev": d["day_stress_avg"] - d["day_stress_avg_cbase"],
        "day_steps_cdev": d["day_steps"] - d["day_steps_cbase"],
        "is_sat": (d["dow_num"] == 5).astype(float),
        "is_fri": (d["dow_num"] == 4).astype(float),
        "is_sun": (d["dow_num"] == 6).astype(float),
    }
    cols_9pm = [
        "prev_hrv_vs7", "prev_rhr_vs28", "prev_ss_vs7", "prev_in_bed",
        "day_stress_cdev", "day_steps_cdev", "is_sat", "is_fri", "is_sun",
    ]
    if "day_bb_drained" in d.columns and d["day_bb_drained"].notna().mean() >= 0.70:
        F_dict["day_bb_drained"] = d["day_bb_drained"]
        cols_9pm.append("day_bb_drained")
    if "day_bb_low" in d.columns and "day_bb_low_cbase" in d.columns and d["day_bb_low"].notna().mean() >= 0.70:
        F_dict["day_bb_low_cdev"] = d["day_bb_low"] - d["day_bb_low_cbase"]
        cols_9pm.append("day_bb_low_cdev")
    if (d["run_miles"].fillna(0) > 0).sum() >= 15:
        F_dict["run_miles"] = d["run_miles"].fillna(0.0)
        F_dict["run_miles_prev"] = d["run_miles"].shift(1).fillna(0.0)
        F_dict["run_load"] = d["run_load"].fillna(0.0)
        cols_9pm.extend(["run_miles", "run_miles_prev", "run_load"])
    if "wx_dew_mean_f" in d.columns and d["wx_dew_mean_f"].notna().mean() >= 0.70:
        F_dict["wx_dew"] = d["wx_dew_mean_f"]
        cols_9pm.append("wx_dew")
    has_bed = "bed_h18" in d.columns
    if has_bed:
        F_dict["tonight_bed"] = d["bed_h18"].shift(-1)

    F = pd.DataFrame(F_dict).dropna()
    fc = F[F["clean_pair"]].copy()
    if len(fc) < 180:
        return None

    split_idx = int(len(fc) * 0.40)
    tr, te = fc.iloc[:split_idx].copy(), fc.iloc[split_idx:].copy()
    if len(tr) < 75 or len(te) < 95:
        return None

    p_hrv, w_9pm = ridge_fit_predict(tr[cols_9pm].values, tr["y_hrv_vs7"].values, te[cols_9pm].values, alpha=40.0)
    p_ss, _ = ridge_fit_predict(tr[cols_9pm].values, tr["y_ss_vs7"].values, te[cols_9pm].values, alpha=40.0)

    y_te = te["y_hrv_vs7"].values
    vs7_r2 = r2_score_np(y_te, p_hrv)
    if np.isnan(vs7_r2) or vs7_r2 < 0.08:
        return None

    crash_thr = -round(float(np.clip(0.75 * np.std(y_te), 3.5, 7.0)), 1)
    crash_auc = roc_auc((y_te <= crash_thr).astype(int), -p_hrv)
    if np.isnan(crash_auc) or crash_auc < 0.65:
        return None

    te["p_hrv"] = p_hrv
    te["p_ss"] = p_ss
    q_edges = np.quantile(p_hrv, [0.0, 0.20, 0.45, 0.70, 1.0])
    if len(np.unique(q_edges)) == 5:
        q_edges[0] -= 1.0
        q_edges[-1] += 1.0
        te["risk_bin"] = pd.cut(te["p_hrv"], bins=q_edges, labels=["Red", "Amber", "Neutral", "Green"])
    else:
        te["risk_bin"] = pd.qcut(te["p_hrv"].rank(method="first"), q=[0.0, 0.20, 0.45, 0.70, 1.0], labels=["Red", "Amber", "Neutral", "Green"])

    risk_bins = []
    for lbl in ("Green", "Neutral", "Amber", "Red"):
        g = te[te["risk_bin"] == lbl]
        risk_bins.append({
            "label": lbl,
            "n": int(len(g)),
            "actual_hrv_vs7": _r(g["y_hrv_vs7"].mean(), 1),
            "crash_pct": _r((g["y_hrv_vs7"] <= crash_thr).mean() * 100.0, 1),
            "actual_ss_vs7": _r(g["y_ss_vs7"].mean(), 1),
        })

    red_bin = next(b for b in risk_bins if b["label"] == "Red")
    grn_bin = next(b for b in risk_bins if b["label"] == "Green")
    if red_bin["n"] < 8 or grn_bin["n"] < 15 or (red_bin["crash_pct"] or 0.0) < (grn_bin["crash_pct"] or 0.0) + 15.0:
        return None

    driver_labels = {
        "day_bb_drained": "Body Battery drain",
        "prev_hrv_vs7": "Last night's HRV",
        "day_stress_cdev": "Daytime stress",
        "run_miles_prev": "Run 2 days ago",
        "wx_dew": "Outdoor dew point",
        "run_miles": "Today's run miles",
        "is_sat": "Saturday night",
        "day_bb_low_cdev": "Body Battery floor",
        "prev_rhr_vs28": "Last night's RHR",
        "prev_ss_vs7": "Last sleep stress",
        "prev_in_bed": "Last time in bed",
        "day_steps_cdev": "Daily steps",
        "run_load": "Today's run load",
        "is_fri": "Friday night",
        "is_sun": "Sunday night",
    }
    top_coefs = pd.Series(w_9pm, index=cols_9pm).sort_values(key=abs, ascending=False).head(5)
    drivers = [{"key": k, "label": driver_labels.get(k, k), "coef": _r(v, 2)} for k, v in top_coefs.items()]

    p_raw = p_hrv + te["base7_hrv"].values
    naive_mae = mae_np(te["y_hrv"].values, te["prev_hrv"].values)
    model_mae = mae_np(te["y_hrv"].values, p_raw)
    err_cut_pct = (1.0 - model_mae / naive_mae) * 100.0 if naive_mae > 0 else 0.0
    is_lead = (vs7_r2 < 0.15) or (crash_auc < 0.70)

    metrics = {
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "crash_thr": crash_thr,
        "vs7_r2": _r(vs7_r2, 3),
        "mae": _r(model_mae, 2),
        "naive_mae": _r(naive_mae, 2),
        "err_cut_pct": _r(err_cut_pct, 0),
        "crash_auc": _r(crash_auc, 3),
        "green_n": grn_bin["n"],
        "green_crash_pct": grn_bin["crash_pct"],
        "red_n": red_bin["n"],
        "red_crash_pct": red_bin["crash_pct"],
    }
    stats_bullets = [
        f"Causal Ridge model trained on earlier 40% (n={metrics['n_train']}) and tested blind on later 60% (n={metrics['n_test']}).",
        f"HRV vs 7-day average: held-out R\u00b2={metrics['vs7_r2']:+.3f}, MAE {metrics['mae']:.2f} ms vs {metrics['naive_mae']:.2f} ms persistence ({metrics['err_cut_pct']:.0f}% error cut), Crash AUC={metrics['crash_auc']:.3f}.",
        f"Held-out risk buckets: Green crashes {metrics['green_crash_pct']:.1f}% vs Red crashes {metrics['red_crash_pct']:.1f}%.",
    ]
    return {
        "id": "prebed_forecaster",
        "order": 3,
        "kicker": "Tonight's forecast",
        "badge": "Early lead" if is_lead else None,
        "chart_data": {"risk_bins": risk_bins, "drivers": drivers},
        "metrics": metrics,
        "stats_bullets": stats_bullets,
    }


# ------------------------------------------------------------------ Card 4: 48h Run Rebound & 72h Low-Step Dip
def _card_4_run_couch_wave(df: pd.DataFrame, clean: pd.Series) -> dict[str, Any] | None:
    need = ("hrv_dev", "rhr_dev", "sleep_stress_dev", "day_steps", "day_stress_avg", "bed_h18")
    if any(c not in df.columns for c in need) or (df["run_miles"].fillna(0) > 0).sum() < 25:
        return None
    clean_steps = df.loc[clean, "day_steps"].dropna()
    if len(clean_steps) < 60:
        return None
    low_step_thr = int(np.clip(round(float(clean_steps.quantile(0.25)) / 500.0) * 500, 4000, 12000))

    run_col = (df["run_miles"].fillna(0.0) > 0.0).astype(float)
    sed_col = (df["day_steps"] <= low_step_thr).astype(float)
    if (clean & (run_col == 1)).sum() < 25 or (clean & (sed_col == 1)).sum() < 25:
        return None

    wave_run: list[dict[str, Any]] = []
    wave_sed: list[dict[str, Any]] = []
    for k in (1, 2, 3, 4):
        for exp_col, target_list in ((run_col, wave_run), (sed_col, wave_sed)):
            y = df["hrv_dev"].shift(-k)
            dow_out = df["dow_num"].shift(-k)
            ran_d1 = (df["run_miles"].shift(-(k - 1)).fillna(0.0) > 0.0).astype(float) if k >= 2 else pd.Series(0.0, index=df.index)
            mask = clean & clean.shift(-k).fillna(False) & exp_col.notna() & y.notna() & dow_out.notna()
            sub = pd.DataFrame({"x": exp_col[mask], "y": y[mask], "dow": dow_out[mask], "year": df["year"][mask], "ran_d1": ran_d1[mask] if k >= 2 else 0.0})
            if len(sub) < 60:
                return None
            dd, nd = add_dummies(sub, "dow", "d")
            dy, ny = add_dummies(sub, "year", "y")
            X = np.column_stack(([sub["x"], sub["ran_d1"]] if k >= 2 else [sub["x"]]) + ([dd] if dd.shape[1] else []) + ([dy] if dy.shape[1] else []))
            names = (["x", "ran_d1"] if k >= 2 else ["x"]) + nd + ny
            m = ols_hc3(X, sub["y"].values, names)
            target_list.append({"lag": k, "label": f"+{k}n", "hrv": _r(m["params"]["x"], 2), "p": _r(m["p"]["x"], 4), "n": int(len(sub))})

    sup = pd.DataFrame({
        "date": df["date"], "year": df["year"], "clean_pair": clean & clean.shift(-2).fillna(False),
        "any_run_D": (df["run_miles"].fillna(0) > 0).astype(float), "miles_D": df["run_miles"].fillna(0),
        "miles_D1": df["run_miles"].shift(-1).fillna(0), "stress_D1": df["day_stress_avg"].shift(-1),
        "bed_D2": df["bed_h18"].shift(-2), "mi28": df["run_miles_28d"], "dow2": df["dow_num"].shift(-2),
        "hrv2": df["hrv_dev"].shift(-2), "rhr2": df["rhr_dev"].shift(-2), "ss2": df["sleep_stress_dev"].shift(-2),
    }).sort_values("date")

    def _fit_sup(xcol: str, outc: str):
        sub = sup[sup["clean_pair"]].dropna(subset=[outc, xcol, "miles_D1", "stress_D1", "bed_D2", "mi28", "dow2"])
        if len(sub) < 80:
            return None
        dd, nd = add_dummies(sub, "dow2", "d")
        dy, ny = add_dummies(sub, "year", "y")
        X = np.column_stack([sub[xcol], sub["miles_D1"], sub["stress_D1"], sub["bed_D2"], sub["mi28"], dd, dy])
        return ols_hc3(X, sub[outc].values, [xcol, "miles_D1", "stress_D1", "bed_D2", "mi28"] + nd + ny)

    m_run_hrv2 = _fit_sup("any_run_D", "hrv2")
    m_run_ss2 = _fit_sup("any_run_D", "ss2")
    if m_run_hrv2 is None or m_run_ss2 is None:
        return None

    sed = pd.DataFrame({
        "date": df["date"], "year": df["year"], "clean_pair": clean & clean.shift(-3).fillna(False),
        "sed_D": (df["day_steps"] <= low_step_thr).astype(float),
        "steps_D1": df["day_steps"].shift(-1) / 1000.0, "steps_D2": df["day_steps"].shift(-2) / 1000.0,
        "mi28": df["run_miles_28d"], "dow3": df["dow_num"].shift(-3),
        "hrv3": df["hrv_dev"].shift(-3), "rhr3": df["rhr_dev"].shift(-3), "ss3": df["sleep_stress_dev"].shift(-3),
    }).sort_values("date")

    def _fit_sed(outc: str):
        sub = sed[sed["clean_pair"]].dropna(subset=[outc, "sed_D", "steps_D1", "steps_D2", "mi28", "dow3"])
        if len(sub) < 80:
            return None
        dd, nd = add_dummies(sub, "dow3", "d")
        dy, ny = add_dummies(sub, "year", "y")
        return ols_hc3(np.column_stack([sub["sed_D"], sub["steps_D1"], sub["steps_D2"], sub["mi28"], dd, dy]), sub[outc].values, ["sed_D", "steps_D1", "steps_D2", "mi28"] + nd + ny)

    m_sed_h, m_sed_r = _fit_sed("hrv3"), _fit_sed("rhr3")
    if m_sed_h is None or m_sed_r is None:
        return None

    r_hrv, r_p = float(m_run_hrv2["params"]["any_run_D"]), float(m_run_hrv2["p"]["any_run_D"])
    s_hrv, s_hp = float(m_sed_h["params"]["sed_D"]), float(m_sed_h["p"]["sed_D"])
    s_rhr, s_rp = float(m_sed_r["params"]["sed_D"]), float(m_sed_r["p"]["sed_D"])

    run_sig = r_hrv > 0.8 and r_p < 0.05
    sed_sig = (s_hrv < -0.8 and s_hp < 0.05) or (s_rhr > 0.3 and s_rp < 0.05)
    run_border = r_hrv > 0.8 and r_p < 0.10
    sed_border = (s_hrv < -0.8 and s_hp < 0.10) or (s_rhr > 0.3 and s_rp < 0.10)
    if not (run_sig or sed_sig or run_border or sed_border):
        return None

    mode = "both" if ((run_sig or run_border) and (sed_sig or sed_border)) else ("run_only" if (run_sig or run_border) else "sed_only")
    low_step_k = round(low_step_thr / 1000.0, 1)
    metrics = {
        "mode": mode,
        "low_step_thr": low_step_thr,
        "low_step_k": low_step_k,
        "run_48h_hrv": _r(r_hrv, 2),
        "run_48h_hrv_p": _r(r_p, 4),
        "run_48h_ss": _r(m_run_ss2["params"]["any_run_D"], 2),
        "sed_72h_hrv": _r(s_hrv, 2),
        "sed_72h_hrv_p": _r(s_hp, 4),
        "sed_72h_rhr": _r(s_rhr, 2),
        "sed_72h_rhr_p": _r(s_rp, 5),
    }
    stats_bullets = [
        f"48h run rebound (controlling D+1 miles/stress, D+2 bedtime, 28d mileage, DOW, Year; n={int(m_run_hrv2['n'])}): HRV {metrics['run_48h_hrv']:+.2f} ms (p={_fmt_p(metrics['run_48h_hrv_p'])}), sleep stress {metrics['run_48h_ss']:+.2f}.",
        f"72h low-step dip (<={low_step_thr:,} steps; n={int(m_sed_h['n'])}): HRV {metrics['sed_72h_hrv']:+.2f} ms (p={_fmt_p(metrics['sed_72h_hrv_p'])}), RHR {metrics['sed_72h_rhr']:+.2f} bpm (p={_fmt_p(metrics['sed_72h_rhr_p'])}).",
    ]
    return {
        "id": "run_couch_wave",
        "order": 4,
        "kicker": "Multi-day wave",
        "badge": "Early lead" if not (run_sig and sed_sig) else None,
        "chart_data": {"run_wave": wave_run, "sed_wave": wave_sed, "low_step_k": low_step_k},
        "metrics": metrics,
        "stats_bullets": stats_bullets,
    }


# ------------------------------------------------------------------ Card 5: Long-Term Baseline Map
def _card_5_baseline_map(df: pd.DataFrame, clean: pd.Series) -> dict[str, Any] | None:
    if "hrv" not in df.columns or "rhr" not in df.columns or "day_stress_avg" not in df.columns:
        return None
    c = df[clean].sort_values("date").copy()
    has_wx = bool(("wx_daylight_h" in c.columns) and (c["wx_daylight_h"].notna().sum() >= 120))
    hrv_cols = ["hrv", "run_miles_28d", "day_stress_avg"] + (["wx_daylight_h"] if has_wx else [])
    c_hrv = c.dropna(subset=hrv_cols).copy()
    if len(c_hrv) < 180:
        return None
    c_hrv["ym"] = c_hrv["date"].dt.strftime("%Y-%m")
    if c_hrv["ym"].nunique() < 6:
        return None

    dd, nd = add_dummies(c_hrv, "dow_num", "d")
    x_parts = [c_hrv["run_miles_28d"].values, c_hrv["day_stress_avg"].values]
    x_names = ["mi28", "day_stress"]
    if has_wx:
        x_parts.insert(0, c_hrv["wx_daylight_h"].values)
        x_names.insert(0, "daylight_h")
    m_hrv = ols_hc3(np.column_stack(x_parts + ([dd] if dd.shape[1] else [])), c_hrv["hrv"].values, x_names + nd)
    c_hrv["pred_hrv"] = m_hrv["yhat"]

    monthly = []
    for ym, g in c_hrv.groupby("ym", sort=True):
        if len(g) < 5:
            continue
        monthly.append({"ym": str(ym), "n": int(len(g)), "actual_hrv": _r(g["hrv"].mean(), 1), "pred_hrv": _r(g["pred_hrv"].mean(), 1)})
    if len(monthly) < 6:
        return None

    hrv_r2 = float(m_hrv["r2"])
    p_vals = [float(m_hrv["p"][k]) for k in x_names if k in m_hrv["p"]]
    if hrv_r2 < 0.12 or not any(p < 0.01 for p in p_vals):
        return None

    has_runs = float(c_hrv["run_miles_28d"].max()) > 5.0
    hrv_mi100 = _r(m_hrv["params"]["mi28"] * 100.0, 2) if has_runs else None
    hrv_daylight = _r(m_hrv["params"]["daylight_h"], 2) if has_wx else None
    is_lead = (len(monthly) < 12) or (hrv_r2 < 0.18)

    metrics = {
        "has_wx": has_wx,
        "has_runs": has_runs,
        "n_months": int(len(monthly)),
        "hrv_n": int(m_hrv["n"]),
        "hrv_r2": _r(hrv_r2, 3),
        "hrv_r2_pct": _r(hrv_r2 * 100.0, 1),
        "hrv_mi100": hrv_mi100,
        "hrv_daylight_h": hrv_daylight,
        "hrv_stress_coef": _r(m_hrv["params"]["day_stress"], 2),
    }
    stats_bullets = [
        f"Monthly HRV decomposition across {metrics['n_months']} months (n={metrics['hrv_n']}, R\u00b2={metrics['hrv_r2']:.3f}): "
        + (f"running {hrv_mi100:+.1f} ms/100 mi, " if hrv_mi100 is not None else "")
        + (f"daylight {hrv_daylight:+.2f} ms/h, " if hrv_daylight is not None else "")
        + f"day stress {metrics['hrv_stress_coef']:+.2f} ms/pt.",
    ]
    return {
        "id": "baseline_map",
        "order": 5,
        "kicker": "Long-term baseline",
        "badge": "Early lead" if is_lead else None,
        "chart_data": {"monthly": monthly},
        "metrics": metrics,
        "stats_bullets": stats_bullets,
    }


# ------------------------------------------------------------------ Card 6: Calendar Load & Recovery
def _card_6_calendar_recovery(df: pd.DataFrame, clean: pd.Series) -> dict[str, Any] | None:
    if any(c not in df.columns for c in ("hrv_dev", "day_stress_avg_dev", "bed_h18_dev")):
        return None
    if "cal_n" not in df.columns or (pd.to_numeric(df["cal_n"], errors="coerce").fillna(0) > 0).sum() < 15:
        return None

    candidates = [
        ("cal_late", "Late plan (8p+)"),
        ("cal_busy_day", "Busy day (3+h)"),
        ("cal_social", "Social day"),
        ("cal_work", "Work meetings"),
        ("cal_build", "Build / meetup"),
        ("cal_exercise", "Workout event"),
    ]
    ct = pd.DataFrame({
        "date": df["date"], "dow": df["dow_num"], "clean_pair": clean & clean.shift(-1).fillna(False),
        "hrv1": df["hrv_dev"].shift(-1), "day_stress": df["day_stress_avg_dev"],
        "bed1": df["bed_h18_dev"].shift(-1), "miles": df["run_miles"].fillna(0.0),
    })
    if "cal_busy_h" in df.columns:
        ct["cal_busy_day"] = (pd.to_numeric(df["cal_busy_h"], errors="coerce").fillna(0.0) >= 3.0).astype(float)
    for col, _ in candidates:
        if col != "cal_busy_day" and col in df.columns:
            ct[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    ctc = ct[ct["clean_pair"] & ct["hrv1"].notna() & ct["day_stress"].notna() & ct["bed1"].notna()].sort_values("date").copy()
    if len(ctc) < 60:
        return None

    rows = []
    for col, lbl in candidates:
        if col not in ctc.columns:
            continue
        n_exp = int((ctc[col] > 0).sum())
        if n_exp < 12 or (len(ctc) - n_exp) < 20:
            continue
        ds_ef, _, ds_p = _safe_ols_coef(ctc, [col, "bed1", "miles"], "day_stress", col, dummy_cols=["dow"])
        h_ef, _, h_p = _safe_ols_coef(ctc, [col, "bed1", "miles"], "hrv1", col, dummy_cols=["dow"])
        if ds_ef is None or h_ef is None:
            continue
        sig_score = (2 if (ds_p is not None and ds_p < 0.05 and abs(ds_ef) >= 1.0) else 0) + (2 if (h_p is not None and h_p < 0.05 and abs(h_ef) >= 1.5) else 0)
        rows.append({"key": col, "label": lbl, "n": n_exp, "day_stress": round(ds_ef, 2), "day_stress_p": ds_p, "hrv_next": round(h_ef, 2), "hrv_next_p": h_p, "_sig": sig_score})

    if len(rows) < 2 or not any(r["_sig"] >= 2 for r in rows):
        return None
    rows.sort(key=lambda r: (-r["_sig"], -r["n"]))
    kept = sorted(rows[:4], key=lambda r: -(r["hrv_next"] or 0.0))
    for r in kept:
        r.pop("_sig", None)
    best_row = max(kept, key=lambda r: (r["hrv_next"] or 0.0) - (r["day_stress"] or 0.0))
    worst_row = min(kept, key=lambda r: (r["hrv_next"] or 0.0) - (r["day_stress"] or 0.0))
    is_lead = sum(1 for r in kept if (r["day_stress_p"] or 1.0) < 0.05 or (r["hrv_next_p"] or 1.0) < 0.05) < 2

    return {
        "id": "calendar_recovery",
        "order": 6,
        "kicker": "Schedule & recovery",
        "badge": "Early lead" if is_lead else None,
        "chart_data": {"rows": kept},
        "metrics": {
            "n_pairs": int(len(ctc)),
            "best_label": best_row["label"], "best_ds": best_row["day_stress"], "best_hrv": best_row["hrv_next"],
            "worst_label": worst_row["label"], "worst_ds": worst_row["day_stress"], "worst_hrv": worst_row["hrv_next"],
        },
        "stats_bullets": [f"{r['label']} (n={r['n']}): daytime stress {r['day_stress']:+.2f} (p={_fmt_p(r['day_stress_p'])}), next-night HRV {r['hrv_next']:+.2f} ms (p={_fmt_p(r['hrv_next_p'])})." for r in kept],
    }


# ------------------------------------------------------------------ Card 7: Run Economy, Heat Cliff & Rest Spacing
def _card_7_run_economy_cliff(runs_df: pd.DataFrame) -> dict[str, Any] | None:
    if runs_df is None or runs_df.empty:
        return None
    need = ("is_outdoor", "hr_ok", "ef_pct_vs_60d", "run_wx_temp_f", "run_wx_dew_f", "miles", "start_h", "days_since_run")
    if any(c not in runs_df.columns for c in need):
        return None

    R = runs_df.copy()
    R["year"] = R["date"].dt.year
    away_s = R["morn_away"].fillna(0) if "morn_away" in R.columns else pd.Series(0, index=R.index)
    excl_s = R["morn_ev_exclude"].fillna(False).astype(bool) if "morn_ev_exclude" in R.columns else pd.Series(False, index=R.index)
    home = R[(R["is_outdoor"] == True) & (R["hr_ok"] == True) & R["ef_pct_vs_60d"].notna() & (away_s == 0) & (~excl_s)].sort_values("date").copy()  # noqa: E712
    if len(home) < 40:
        return None
    home["elev_per_mi"] = home["elev_m"].fillna(0) / np.maximum(home["miles"], 0.5)
    hm = home.dropna(subset=["ef_pct_vs_60d", "run_wx_temp_f", "run_wx_dew_f", "miles", "start_h", "days_since_run", "elev_per_mi"]).copy()
    if len(hm) < 40:
        return None

    hot_thr = next((cand for cand in (80, 75, 70) if int((hm["run_wx_temp_f"] >= cand).sum()) >= 12), None)
    if hot_thr is None:
        return None

    bin_defs = [(0, 50, "<50\u00b0"), (50, 60, "55\u00b0"), (60, 70, "65\u00b0"), (70, 75, "72\u00b0"), (75, 80, "78\u00b0"), (80, 120, "80\u00b0+")]
    temp_bins = []
    for lo, hi, lbl in bin_defs:
        g = hm[(hm["run_wx_temp_f"] > lo) & (hm["run_wx_temp_f"] <= hi)]
        if len(g) < 4:
            continue
        em, _, _ = _boot_mean_ci(g["ef_pct_vs_60d"])
        pm, _, _ = _boot_mean_ci(g["pace150_sec_vs_60d"]) if "pace150_sec_vs_60d" in g.columns else (None, None, None)
        temp_bins.append({"label": lbl, "n": int(len(g)), "ef_pct": em, "p150_sec": pm})
    if len(temp_bins) < 3:
        return None

    hm["is_hot"] = (hm["run_wx_temp_f"] >= float(hot_thr)).astype(float)
    hm["is_morning"] = (hm["start_h"] < 9.5).astype(float)
    hm["is_rest3"] = (hm["days_since_run"] >= 3.0).astype(float)
    dy, ny = add_dummies(hm, "year", "y")
    m = ols_hc3(np.column_stack([hm["is_hot"], hm["run_wx_dew_f"], hm["miles"], hm["elev_per_mi"], hm["is_morning"], hm["is_rest3"], dy]), hm["ef_pct_vs_60d"].values, ["temp_hot", "dew_f", "miles", "elev_per_mi", "morning", "rest3"] + ny)

    hot_ef_p, morn_p, rest_p = float(m["p"]["temp_hot"]), float(m["p"]["morning"]), float(m["p"]["rest3"])
    if not (hot_ef_p < 0.05 or morn_p < 0.05 or rest_p < 0.05):
        return None

    hot_runs = hm[hm["is_hot"] == 1]
    hot_p150_raw = _r(hot_runs["pace150_sec_vs_60d"].mean(), 1) if ("pace150_sec_vs_60d" in hot_runs.columns and hot_runs["pace150_sec_vs_60d"].notna().sum() >= 5) else None
    factors = [
        {"label": "2+ rest days", "ef_pct": _r(m["params"]["rest3"], 2), "p": _r(rest_p, 4), "tone": "good"},
        {"label": "Before 9:30 AM", "ef_pct": _r(m["params"]["morning"], 2), "p": _r(morn_p, 4), "tone": "good"},
        {"label": f"{hot_thr}\u00b0F+ heat", "ef_pct": _r(m["params"]["temp_hot"], 2), "p": _r(hot_ef_p, 4), "tone": "bad"},
    ]
    n_readiness = int(home["morn_readiness"].notna().sum()) if "morn_readiness" in home.columns else 0
    readiness_p = None
    if n_readiness >= 30:
        hr = home.dropna(subset=["morn_readiness"])
        _, r_p = stats.spearmanr(hr["morn_readiness"], hr["ef_pct_vs_60d"])
        readiness_p = _r(r_p, 3)

    metrics = {
        "hot_thr": hot_thr,
        "n_model": int(len(hm)),
        "hot_n": int(len(hot_runs)),
        "hot_ef": _r(m["params"]["temp_hot"], 2),
        "hot_ef_p": _r(hot_ef_p, 4),
        "hot_p150_raw": hot_p150_raw,
        "morning_ef": _r(m["params"]["morning"], 2),
        "morning_p": _r(morn_p, 4),
        "rest3_ef": _r(m["params"]["rest3"], 2),
        "rest3_p": _r(rest_p, 4),
        "n_readiness": n_readiness,
        "readiness_p": readiness_p,
    }
    stats_bullets = [
        f"Joint model across {metrics['n_model']} reliable outdoor runs: {hot_thr}\u00b0F+ heat {metrics['hot_ef']:+.2f}% EF (p={_fmt_p(metrics['hot_ef_p'])}, n={metrics['hot_n']}); before 9:30 AM {metrics['morning_ef']:+.2f}% (p={_fmt_p(metrics['morning_p'])}); 2+ rest days {metrics['rest3_ef']:+.2f}% (p={_fmt_p(metrics['rest3_p'])}).",
    ]
    return {
        "id": "run_economy_cliff",
        "order": 7,
        "kicker": "Run performance",
        "badge": "Early lead" if (len(hm) < 80 or hot_ef_p >= 0.05) else None,
        "chart_data": {"hot_thr": hot_thr, "temp_bins": temp_bins, "factors": factors},
        "metrics": metrics,
        "stats_bullets": stats_bullets,
    }


# ------------------------------------------------------------------ Card 8: Evening-Before Sick Warning
def _collect_episode_onsets(df: pd.DataFrame, sick_labels: list[str] | None = None) -> list[tuple[str, int]]:
    date_to_idx = {d: i for i, d in enumerate(df["date"])}
    raw_dates: list[str] = list(sick_labels or [])
    if "ev_tags" in df.columns:
        tags = df["ev_tags"].fillna("").astype(str)
        in_ill = tags.str.contains("illness_like|illness", regex=True).values
        for i, flag in enumerate(in_ill):
            if flag and (i == 0 or not in_ill[i - 1]):
                raw_dates.append(df.iloc[i]["date"].date().isoformat())

    dedup: list[tuple[str, int]] = []
    for ds in sorted(set(raw_dates)):
        ts = pd.Timestamp(ds[:10])
        if ts not in date_to_idx:
            continue
        ei = date_to_idx[ts]
        if ei < 3 or (dedup and (ei - dedup[-1][1]) < 7):
            continue
        dedup.append((ds[:10], ei))
    return dedup


def _card_8_evening_sick_warning(df: pd.DataFrame, clean: pd.Series, sick_labels: list[str] | None = None) -> dict[str, Any] | None:
    if "day_stress_avg_g2dev" not in df.columns or "hrv_g2dev" not in df.columns:
        return None
    eps_all = _collect_episode_onsets(df, sick_labels=sick_labels)
    eps_eval = [(ds, ei) for ds, ei in eps_all if pd.notna(df.loc[ei - 1, "day_stress_avg_g2dev"])]
    if len(eps_eval) < 3:
        return None

    far = np.ones(len(df), dtype=bool)
    for _, ei in eps_all:
        far[max(0, ei - 7):min(len(df), ei + 8)] = False
    clean_far = clean.values & far & df["day_stress_avg_g2dev"].notna().values
    if int(clean_far.sum()) < 60:
        return None
    mo_clean = float(clean_far.sum()) / 30.44

    bv_str = df.loc[clean_far, "day_stress_avg_g2dev"].dropna().values
    ep_str = np.array([df.loc[ei - 1, "day_stress_avg_g2dev"] for _, ei in eps_eval], dtype=float)
    d1_stress_diff = float(np.mean(ep_str) - np.mean(bv_str))
    _, p_str = stats.ttest_ind(ep_str, bv_str, equal_var=False)
    auc_str = roc_auc(np.r_[np.ones(len(ep_str)), np.zeros(len(bv_str))], np.r_[ep_str, bv_str])
    if d1_stress_diff < 4.0 or not (p_str < 0.05 or auc_str >= 0.72):
        return None

    thr = 9 if d1_stress_diff >= 8.0 else 6
    flag = (df["day_stress_avg_g2dev"] >= thr) & (df["run_miles"].fillna(0) < 8.0)
    hits = sum(bool(flag.iloc[ei - 1]) for _, ei in eps_eval)
    fa_arr = flag.values & clean_far
    fa_runs = sum(fa_arr[i] and (i == 0 or not fa_arr[i - 1]) for i in range(len(fa_arr)))
    hit_pct = round(100.0 * hits / len(eps_eval), 0)
    fa_mo = round(fa_runs / max(mo_clean, 1e-6), 2)

    offsets = [-3, -2, -1, 0]
    episodes_out = []
    for ds, ei in eps_eval:
        pts = [
            {
                "offset": off,
                "label": "Sick AM" if off == 0 else ("Eve -1" if off == -1 else f"Day {off}"),
                "day_stress_dev": _r(df.iloc[ei + off]["day_stress_avg_g2dev"], 1),
                "hrv_dev": _r(df.iloc[ei + off]["hrv_g2dev"], 1),
            }
            for off in offsets
        ]
        episodes_out.append({"onset": ds, "points": pts})

    mean_timeline = []
    for idx_o, off in enumerate(offsets):
        s_vals = [ep["points"][idx_o]["day_stress_dev"] for ep in episodes_out if ep["points"][idx_o]["day_stress_dev"] is not None]
        h_vals = [ep["points"][idx_o]["hrv_dev"] for ep in episodes_out if ep["points"][idx_o]["hrv_dev"] is not None]
        mean_timeline.append({
            "offset": off,
            "label": "Sick AM" if off == 0 else ("Eve -1" if off == -1 else f"Day {off}"),
            "day_stress_dev": _r(np.mean(s_vals) if s_vals else None, 1),
            "hrv_dev": _r(np.mean(h_vals) if h_vals else None, 1),
        })

    metrics = {
        "n_episodes": int(len(eps_eval)),
        "d1_stress_diff": _r(d1_stress_diff, 1),
        "d1_stress_p": _r(p_str, 4),
        "d1_stress_auc": _r(auc_str, 3),
        "rule_thr": thr,
        "rule_hits": int(hits),
        "rule_pct": hit_pct,
        "rule_fa": fa_mo,
    }
    return {
        "id": "evening_sick_warning",
        "order": 8,
        "kicker": "Early warning",
        "badge": "Early lead" if (len(eps_eval) < 12 or p_str >= 0.01) else None,
        "chart_data": {"mean_timeline": mean_timeline, "episodes": episodes_out, "n_episodes": len(eps_eval)},
        "metrics": metrics,
        "stats_bullets": [
            f"{metrics['n_episodes']} episodes: Day -1 daytime stress averages {metrics['d1_stress_diff']:+.1f} pts above baseline (p={_fmt_p(metrics['d1_stress_p'])}, AUC={metrics['d1_stress_auc']:.3f}).",
            f"7 PM rule (stress +{thr}+ above baseline, no 8+ mi run): catches {hits}/{len(eps_eval)} ({hit_pct:.0f}%) at {fa_mo:.2f} false alarms/month.",
        ],
    }


# ------------------------------------------------------------------ Card 9: Weekend Sleep Shift by Year (>=1y)
def _card_9_weekend_sleep_shift(df: pd.DataFrame, clean: pd.Series, span_days: int) -> dict[str, Any] | None:
    if span_days < 365:
        return None
    dur_col = "in_bed_h" if ("in_bed_h" in df.columns and df["in_bed_h"].notna().sum() >= 180) else (
        "asleep_h" if ("asleep_h" in df.columns and df["asleep_h"].notna().sum() >= 180) else None
    )
    if "bed_h18" not in df.columns or dur_col is None:
        return None

    w = pd.DataFrame({
        "date": df["date"],
        "year": df["date"].shift(-1).dt.year,
        "wknd": df["dow_num"].isin([4, 5]).astype(int),
        "clean_pair": clean & clean.shift(-1).fillna(False),
        "bed": pd.to_numeric(df["bed_h18"], errors="coerce").shift(-1),
        "dur": pd.to_numeric(df[dur_col], errors="coerce").shift(-1),
    }).dropna(subset=["year", "bed", "dur"])
    w = w[w["clean_pair"]].copy()
    w["year"] = w["year"].astype(int)
    if len(w) < 200:
        return None

    by_year: list[dict[str, Any]] = []
    for yr, grp in w.groupby("year", sort=True):
        wd = grp[grp["wknd"] == 0]
        we = grp[grp["wknd"] == 1]
        if len(wd) < 20 or len(we) < 8:
            continue
        bed_shift_min = (float(we["bed"].mean()) - float(wd["bed"].mean())) * 60.0
        dur_shift_min = (float(we["dur"].mean()) - float(wd["dur"].mean())) * 60.0
        by_year.append({
            "year": int(yr),
            "wkday_n": int(len(wd)),
            "wknd_n": int(len(we)),
            "wkday_bed": _fmt_clock(18.0 + float(wd["bed"].mean())),
            "wknd_bed": _fmt_clock(18.0 + float(we["bed"].mean())),
            "bed_shift_min": _r(bed_shift_min, 0),
            "dur_shift_min": _r(dur_shift_min, 0),
            "wkday_dur_h": _r(wd["dur"].mean(), 2),
            "wknd_dur_h": _r(we["dur"].mean(), 2),
        })
    if len(by_year) < 2:
        return None

    dy, ny = add_dummies(w, "year", "y")
    X = np.column_stack([w["wknd"].values, dy]) if dy.shape[1] else w["wknd"].values[:, None]
    m_bed = ols_hc3(X, (w["bed"].values * 60.0), ["wknd"] + ny)
    m_dur = ols_hc3(X, (w["dur"].values * 60.0), ["wknd"] + ny)
    bed_min = float(m_bed["params"]["wknd"])
    bed_p = float(m_bed["p"]["wknd"])
    dur_min = float(m_dur["params"]["wknd"])
    dur_p = float(m_dur["p"]["wknd"])

    if not ((abs(bed_min) >= 15.0 and bed_p < 0.05) or (abs(dur_min) >= 12.0 and dur_p < 0.05)):
        return None

    is_lead = len(by_year) < 2 or min(bed_p, dur_p) >= 0.01
    metrics = {
        "n_nights": int(len(w)),
        "n_years": int(len(by_year)),
        "bed_shift_min": _r(bed_min, 0),
        "bed_p": _r(bed_p, 5),
        "dur_shift_min": _r(dur_min, 0),
        "dur_p": _r(dur_p, 5),
        "latest_year": by_year[-1]["year"],
        "latest_shift_min": by_year[-1]["bed_shift_min"],
    }
    stats_bullets = [
        f"Across {metrics['n_years']} years ({metrics['n_nights']} clean nights, year-adjusted HC3 OLS): Fri/Sat bedtime shifts {bed_min:+.0f} min (p={_fmt_p(bed_p)}) and time in bed shifts {dur_min:+.0f} min (p={_fmt_p(dur_p)}).",
        *[
            f"{y['year']} (n={y['wkday_n']} vs {y['wknd_n']}): Sun\u2013Thu {y['wkday_bed']} ({y['wkday_dur_h']:.2f} h) vs Fri/Sat {y['wknd_bed']} ({y['wknd_dur_h']:.2f} h), {y['bed_shift_min']:+.0f} min."
            for y in by_year
        ],
    ]
    return {
        "id": "weekend_sleep_shift",
        "order": 9,
        "kicker": "Weekend schedule",
        "badge": "Early lead" if is_lead else None,
        "chart_data": {"by_year": by_year},
        "metrics": metrics,
        "stats_bullets": stats_bullets,
    }


# ------------------------------------------------------------------ Card 10: Run Frequency vs Pace at Fixed HR (8-week windows, >=1y)
def _card_10_run_freq_economy(df: pd.DataFrame, runs_df: pd.DataFrame, span_days: int) -> dict[str, Any] | None:
    if span_days < 365 or runs_df is None or runs_df.empty:
        return None
    if "pace150" not in runs_df.columns or "hr_ok" not in runs_df.columns:
        return None

    R = runs_df.copy()
    R["date"] = pd.to_datetime(R["date"])
    rel = R[(R.get("is_outdoor", True) == True) & (R["hr_ok"] == True) & R["pace150"].notna()].sort_values("date").copy()  # noqa: E712
    if len(rel) < 40:
        return None

    d_min = R["date"].min().normalize()
    d_max = R["date"].max().normalize()
    windows: list[dict[str, Any]] = []
    cur = d_min
    while cur + pd.Timedelta(days=55) <= d_max:
        w_end = cur + pd.Timedelta(days=55)
        all_w = R[(R["date"] >= cur) & (R["date"] <= w_end)]
        rel_w = rel[(rel["date"] >= cur) & (rel["date"] <= w_end)]
        if len(rel_w) >= 4:
            windows.append({
                "start": cur.strftime("%Y-%m-%d"),
                "label": cur.strftime("%b '%y"),
                "runs_per_wk": round(len(all_w) / 8.0, 2),
                "miles_per_wk": round(float(pd.to_numeric(all_w["miles"], errors="coerce").fillna(0.0).sum()) / 8.0, 1),
                "pace150": round(float(rel_w["pace150"].median()), 3),
                "n_rel": int(len(rel_w)),
            })
        cur += pd.Timedelta(days=56)

    if len(windows) < 6:
        return None

    freqs = np.array([w["runs_per_wk"] for w in windows], dtype=float)
    paces = np.array([w["pace150"] for w in windows], dtype=float)
    if np.ptp(freqs) < 0.75:
        return None

    m_ols = ols_hc3(freqs[:, None], paces * 60.0, ["runs_per_wk"])
    slope_sec = float(m_ols["params"]["runs_per_wk"])
    p_ols = float(m_ols["p"]["runs_per_wk"])
    rho, p_sp = stats.spearmanr(freqs, paces)
    if not (min(p_ols, float(p_sp)) < 0.05 and abs(slope_sec) >= 3.0):
        return None

    med_f = float(np.median(freqs))
    lo_w = [w for w in windows if w["runs_per_wk"] < med_f]
    hi_w = [w for w in windows if w["runs_per_wk"] >= med_f]
    lo_pace = float(np.median([w["pace150"] for w in lo_w])) if lo_w else float(np.median(paces))
    hi_pace = float(np.median([w["pace150"] for w in hi_w])) if hi_w else float(np.median(paces))
    diff_sec = (hi_pace - lo_pace) * 60.0

    is_lead = len(windows) < 10 or min(p_ols, float(p_sp)) >= 0.01
    metrics = {
        "n_windows": len(windows),
        "n_runs": int(len(rel)),
        "slope_sec_per_runwk": _r(slope_sec, 1),
        "p_ols": _r(p_ols, 5),
        "rho": _r(float(rho), 3),
        "p_sp": _r(float(p_sp), 5),
        "low_freq_pace": _fmt_pace(lo_pace),
        "high_freq_pace": _fmt_pace(hi_pace),
        "diff_sec": _r(diff_sec, 0),
        "med_freq": _r(med_f, 1),
    }
    stats_bullets = [
        f"Across {metrics['n_windows']} independent 8-week blocks ({metrics['n_runs']} reliable outdoor runs): each +1 run/week shifts pace at 150 bpm by {slope_sec:+.1f} sec/mi (p={_fmt_p(p_ols)}; Spearman rho={float(rho):+.3f}, p={_fmt_p(float(p_sp))}).",
        f"Blocks below {med_f:.1f} runs/wk average {_fmt_pace(lo_pace)} vs {_fmt_pace(hi_pace)} in higher-frequency blocks ({diff_sec:+.0f} sec/mi).",
    ]
    return {
        "id": "run_freq_economy",
        "order": 10,
        "kicker": "Run consistency",
        "badge": "Early lead" if is_lead else None,
        "chart_data": {"windows": windows, "slope_sec": _r(slope_sec, 2), "intercept_sec": _r(float(m_ols["params"]["Intercept"]), 2)},
        "metrics": metrics,
        "stats_bullets": stats_bullets,
    }


# ------------------------------------------------------------------ Card 11: Seasonal Daylight Swing (>=1y)
def _card_11_seasonal_daylight_swing(df: pd.DataFrame, clean: pd.Series, span_days: int) -> dict[str, Any] | None:
    if span_days < 365 or "wx_daylight_h" not in df.columns:
        return None
    c = df[clean].sort_values("date").copy()
    c = c[c["wx_daylight_h"].notna()].copy()
    if len(c) < 250 or c["month"].nunique() < 10:
        return None
    if float(c["wx_daylight_h"].max() - c["wx_daylight_h"].min()) < 2.5:
        return None

    c["bed_next_min"] = pd.to_numeric(df["bed_h18"], errors="coerce").shift(-1).loc[c.index] * 60.0 if "bed_h18" in df.columns else np.nan
    c["rhr_val"] = pd.to_numeric(c["rhr"], errors="coerce") if "rhr" in c.columns else np.nan
    c["vol_wk"] = pd.to_numeric(df["run_miles_7d"], errors="coerce").loc[c.index] if "run_miles_7d" in df.columns else np.nan

    effects: list[dict[str, Any]] = []
    specs = [
        ("bed_next_min", "Bedtime", "min/h", 1.0),
        ("vol_wk", "Weekly run volume", "mi/wk per h", 0.25),
        ("rhr_val", "Resting HR", "bpm/h", 0.12),
    ]
    res_map: dict[str, tuple[float, float]] = {}
    for col, lbl, unit, min_abs in specs:
        sub = c.dropna(subset=[col, "wx_daylight_h"]).copy()
        if col == "vol_wk" and (sub["vol_wk"] > 0).sum() < 40:
            continue
        if len(sub) < 180:
            continue
        dy, ny = add_dummies(sub, "year", "y")
        dd, nd = add_dummies(sub, "dow_num", "d")
        X = np.column_stack([sub["wx_daylight_h"].values] + ([dy] if dy.shape[1] else []) + ([dd] if dd.shape[1] else []))
        m = ols_hc3(X, sub[col].values, ["daylight"] + ny + nd)
        coef, pval = float(m["params"]["daylight"]), float(m["p"]["daylight"])
        res_map[col] = (coef, pval)
        effects.append({
            "key": col,
            "label": lbl,
            "unit": unit,
            "coef": _r(coef, 2),
            "p": _r(pval, 5),
            "sig": bool(pval < 0.05 and abs(coef) >= min_abs),
        })

    sig_effects = [e for e in effects if e["sig"]]
    if not sig_effects or (len(sig_effects) < 2 and min(e["p"] for e in sig_effects) >= 0.01):
        return None

    q25_dl = float(c["wx_daylight_h"].quantile(0.25))
    q75_dl = float(c["wx_daylight_h"].quantile(0.75))
    winter = c[c["wx_daylight_h"] <= q25_dl]
    summer = c[c["wx_daylight_h"] >= q75_dl]

    win_vol = _r(winter["vol_wk"].mean(), 1) if winter["vol_wk"].notna().any() else None
    sum_vol = _r(summer["vol_wk"].mean(), 1) if summer["vol_wk"].notna().any() else None
    win_rhr = _r(winter["rhr_val"].mean(), 1) if winter["rhr_val"].notna().any() else None
    sum_rhr = _r(summer["rhr_val"].mean(), 1) if summer["rhr_val"].notna().any() else None
    win_bed = _fmt_clock(18.0 + float(winter["bed_next_min"].mean()) / 60.0) if winter["bed_next_min"].notna().any() else None
    sum_bed = _fmt_clock(18.0 + float(summer["bed_next_min"].mean()) / 60.0) if summer["bed_next_min"].notna().any() else None

    is_lead = len(sig_effects) < 2 or c["year"].nunique() < 2
    metrics = {
        "n_days": int(len(c)),
        "dl_min": _r(c["wx_daylight_h"].min(), 1),
        "dl_max": _r(c["wx_daylight_h"].max(), 1),
        "bed_min_per_h": _r(res_map["bed_next_min"][0], 1) if "bed_next_min" in res_map else None,
        "bed_p": _r(res_map["bed_next_min"][1], 5) if "bed_next_min" in res_map else None,
        "vol_mi_per_h": _r(res_map["vol_wk"][0], 2) if "vol_wk" in res_map else None,
        "vol_p": _r(res_map["vol_wk"][1], 5) if "vol_wk" in res_map else None,
        "rhr_bpm_per_h": _r(res_map["rhr_val"][0], 2) if "rhr_val" in res_map else None,
        "rhr_p": _r(res_map["rhr_val"][1], 5) if "rhr_val" in res_map else None,
        "winter_vol": win_vol,
        "summer_vol": sum_vol,
        "winter_rhr": win_rhr,
        "summer_rhr": sum_rhr,
        "winter_bed": win_bed,
        "summer_bed": sum_bed,
    }
    stats_bullets = [
        f"Daylight range {metrics['dl_min']:.1f}\u2013{metrics['dl_max']:.1f} h across {metrics['n_days']} clean days (year & DOW controlled):",
        *[f"{e['label']}: {e['coef']:+.2f} {e['unit']} (p={_fmt_p(e['p'])})" for e in effects],
    ]
    return {
        "id": "seasonal_daylight_swing",
        "order": 11,
        "kicker": "Seasonal daylight",
        "badge": "Early lead" if is_lead else None,
        "chart_data": {
            "effects": effects,
            "winter": {"vol": win_vol, "rhr": win_rhr, "bed": win_bed},
            "summer": {"vol": sum_vol, "rhr": sum_rhr, "bed": sum_bed},
        },
        "metrics": metrics,
        "stats_bullets": stats_bullets,
    }


# ------------------------------------------------------------------ Card 12: Cycling vs Next-48h HRV & 28d RHR (>=1y, rides only)
def _card_12_cycling_recovery(df: pd.DataFrame, clean: pd.Series, span_days: int) -> dict[str, Any] | None:
    if span_days < 365 or "cycling_min" not in df.columns or "hrv_dev" not in df.columns or "rhr" not in df.columns:
        return None
    ride_day = (pd.to_numeric(df["cycling_min"], errors="coerce").fillna(0.0) >= 20.0).astype(float)
    n_rides = int((clean & (ride_day == 1)).sum())
    if n_rides < 20:
        return None

    # (a) Ride day D vs +1n, +2n, and next-48h mean HRV
    lag_rows = []
    hrv_1 = df["hrv_dev"].shift(-1)
    hrv_2 = df["hrv_dev"].shift(-2)
    hrv_48 = pd.concat([hrv_1, hrv_2], axis=1).mean(axis=1)
    for lbl, y_ser, shift_k in (("+1n", hrv_1, 1), ("+2n", hrv_2, 2), ("48h avg", hrv_48, 1)):
        m_ok = clean & clean.shift(-shift_k).fillna(False) & y_ser.notna()
        sub = pd.DataFrame({
            "ride": ride_day[m_ok],
            "y": y_ser[m_ok],
            "run": df["run_miles"].fillna(0.0)[m_ok],
            "dow": df["dow_num"][m_ok],
            "year": df["year"][m_ok],
        }).dropna()
        if len(sub) < 100:
            continue
        dd, nd = add_dummies(sub, "dow", "d")
        dy, ny = add_dummies(sub, "year", "y")
        m = ols_hc3(np.column_stack([sub["ride"], sub["run"], dd, dy]), sub["y"].values, ["ride", "run"] + nd + ny)
        lag_rows.append({"label": lbl, "hrv": _r(m["params"]["ride"], 2), "p": _r(m["p"]["ride"], 5), "n": int(len(sub))})

    avg48 = next((r for r in lag_rows if r["label"] == "48h avg"), None)

    # (b) 28-day cycling hours vs RHR
    cyc_h_col = "cycling_h_28d" if "cycling_h_28d" in df.columns else None
    if cyc_h_col is None:
        return None
    sub_r = df[clean].dropna(subset=["rhr", cyc_h_col, "run_miles_28d"]).copy()
    if len(sub_r) < 180 or float(sub_r[cyc_h_col].max() - sub_r[cyc_h_col].min()) < 1.5:
        return None
    dy, ny = add_dummies(sub_r, "year", "y")
    x_cols = [sub_r[cyc_h_col].values, sub_r["run_miles_28d"].values]
    x_names = ["cyc_h28", "run_mi28"]
    if "wx_daylight_h" in sub_r.columns and sub_r["wx_daylight_h"].notna().mean() >= 0.8:
        sub_r = sub_r.dropna(subset=["wx_daylight_h"]).copy()
        dy, ny = add_dummies(sub_r, "year", "y")
        x_cols = [sub_r[cyc_h_col].values, sub_r["run_miles_28d"].values, sub_r["wx_daylight_h"].values]
        x_names = ["cyc_h28", "run_mi28", "daylight_h"]
    m_rhr = ols_hc3(np.column_stack(x_cols + ([dy] if dy.shape[1] else [])), sub_r["rhr"].values, x_names + ny)
    rhr_per_h = float(m_rhr["params"]["cyc_h28"])
    rhr_per_5h = rhr_per_h * 5.0
    rhr_p = float(m_rhr["p"]["cyc_h28"])

    hrv48_ok = avg48 is not None and (avg48["p"] or 1.0) < 0.05 and abs(avg48["hrv"] or 0.0) >= 0.8
    rhr_ok = rhr_p < 0.05 and abs(rhr_per_5h) >= 0.35
    if not (hrv48_ok or rhr_ok):
        return None

    is_lead = not (hrv48_ok and rhr_ok)
    metrics = {
        "n_rides": n_rides,
        "hrv_48h": avg48["hrv"] if avg48 else None,
        "hrv_48h_p": avg48["p"] if avg48 else None,
        "rhr_per_5h": _r(rhr_per_5h, 2),
        "rhr_p": _r(rhr_p, 5),
        "n_rhr": int(len(sub_r)),
    }
    stats_bullets = [
        f"Next-48h HRV after {n_rides} ride days (DOW, year, run-miles adjusted): "
        + ", ".join(f"{r['label']} {r['hrv']:+.2f} ms (p={_fmt_p(r['p'])})" for r in lag_rows),
        f"28-day cycling hours vs resting HR (controlling for 28d run mileage & year, n={metrics['n_rhr']}): {metrics['rhr_per_5h']:+.2f} bpm per +5 h/28d (p={_fmt_p(metrics['rhr_p'])}).",
    ]
    return {
        "id": "cycling_recovery",
        "order": 12,
        "kicker": "Cross-training",
        "badge": "Early lead" if is_lead else None,
        "chart_data": {"lag_rows": lag_rows, "rhr_per_5h": metrics["rhr_per_5h"], "rhr_p": metrics["rhr_p"]},
        "metrics": metrics,
        "stats_bullets": stats_bullets,
    }


# ------------------------------------------------------------------ Card 13: Yoga Days (badge "lead", >=1y, yoga only)
def _card_13_yoga_recovery(df: pd.DataFrame, clean: pd.Series, span_days: int) -> dict[str, Any] | None:
    if span_days < 365 or "yoga_min" not in df.columns or "hrv_dev" not in df.columns:
        return None
    yoga_day = (pd.to_numeric(df["yoga_min"], errors="coerce").fillna(0.0) >= 15.0).astype(float)
    n_yoga = int((clean & (yoga_day == 1)).sum())
    if n_yoga < 15:
        return None

    m_ok = clean & clean.shift(-1).fillna(False)
    effects: list[dict[str, Any]] = []
    outcomes = [
        ("hrv_dev", "Overnight HRV", "ms", True, 0.8),
        ("sleep_stress_dev", "Sleep stress", "pts", False, 0.8),
        ("rhr_dev", "Resting HR", "bpm", False, 0.3),
    ]
    for col, lbl, unit, good_hi, min_abs in outcomes:
        if col not in df.columns:
            continue
        sub = pd.DataFrame({
            "yoga": yoga_day[m_ok],
            "y": pd.to_numeric(df[col], errors="coerce").shift(-1)[m_ok],
            "run": df["run_miles"].fillna(0.0)[m_ok],
            "dow": df["dow_num"][m_ok],
            "year": df["year"][m_ok],
        }).dropna()
        if len(sub) < 100 or (sub["yoga"] == 1).sum() < 15:
            continue
        dd, nd = add_dummies(sub, "dow", "d")
        dy, ny = add_dummies(sub, "year", "y")
        m = ols_hc3(np.column_stack([sub["yoga"], sub["run"], dd, dy]), sub["y"].values, ["yoga", "run"] + nd + ny)
        coef, pval = float(m["params"]["yoga"]), float(m["p"]["yoga"])
        effects.append({
            "key": col,
            "label": lbl,
            "unit": unit,
            "coef": _r(coef, 2),
            "p": _r(pval, 5),
            "good": (coef > 0) == good_hi,
            "sig": bool(pval < 0.05 and abs(coef) >= min_abs),
            "n_yoga": int((sub["yoga"] == 1).sum()),
            "n_total": int(len(sub)),
        })

    if not any(e["sig"] for e in effects):
        return None

    hrv_e = next((e for e in effects if e["key"] == "hrv_dev"), None)
    ss_e = next((e for e in effects if e["key"] == "sleep_stress_dev"), None)
    rhr_e = next((e for e in effects if e["key"] == "rhr_dev"), None)
    metrics = {
        "n_yoga": n_yoga,
        "hrv_diff": hrv_e["coef"] if hrv_e else None,
        "hrv_p": hrv_e["p"] if hrv_e else None,
        "ss_diff": ss_e["coef"] if ss_e else None,
        "ss_p": ss_e["p"] if ss_e else None,
        "rhr_diff": rhr_e["coef"] if rhr_e else None,
        "rhr_p": rhr_e["p"] if rhr_e else None,
    }
    stats_bullets = [
        f"{e['label']} on night after yoga (n={e['n_yoga']} vs {e['n_total'] - e['n_yoga']} clean nights, DOW/year/run-miles adjusted): {e['coef']:+.2f} {e['unit']} (p={_fmt_p(e['p'])})."
        for e in effects
    ]
    return {
        "id": "yoga_recovery",
        "order": 13,
        "kicker": "Mobility & recovery",
        "badge": "lead",
        "chart_data": {"effects": effects},
        "metrics": metrics,
        "stats_bullets": stats_bullets,
    }


def compute_cards_from_frames(
    df: pd.DataFrame,
    activities: list[dict[str, Any]] | None = None,
    wx_daily: pd.DataFrame | None = None,
    wx_hourly: pd.DataFrame | None = None,
    cal_days: pd.DataFrame | None = None,
    sick_labels: list[str] | None = None,
    lat: float | None = None,
) -> dict[str, Any]:
    """Build analysis tables in memory and compute all gated deep insight cards."""
    if df is None or df.empty:
        return {"schema_version": 2, "n_days": 0, "cards": []}

    work, runs_df = build_analysis_tables(
        df,
        activities=activities,
        wx_daily=wx_daily,
        wx_hourly=wx_hourly,
        cal_days=cal_days,
        lat=lat,
    )
    if work.empty:
        return {"schema_version": 2, "n_days": 0, "cards": []}

    clean = work["clean_home"].fillna(False).astype(bool) if "clean_home" in work.columns else pd.Series(True, index=work.index)
    span_days = int((work["date"].max() - work["date"].min()).days) if len(work) >= 2 else 0

    builders = (
        lambda: _card_1_weekend_bedtime(work, clean),
        lambda: _card_2_stressor_budget(work, clean),
        lambda: _card_3_prebed_forecaster(work, clean),
        lambda: _card_4_run_couch_wave(work, clean),
        lambda: _card_5_baseline_map(work, clean),
        lambda: _card_6_calendar_recovery(work, clean),
        lambda: _card_7_run_economy_cliff(runs_df),
        lambda: _card_8_evening_sick_warning(work, clean, sick_labels=sick_labels),
        lambda: _card_9_weekend_sleep_shift(work, clean, span_days),
        lambda: _card_10_run_freq_economy(work, runs_df, span_days),
        lambda: _card_11_seasonal_daylight_swing(work, clean, span_days),
        lambda: _card_12_cycling_recovery(work, clean, span_days),
        lambda: _card_13_yoga_recovery(work, clean, span_days),
    )

    cards: list[dict[str, Any]] = []
    for fn in builders:
        try:
            card = fn()
        except Exception:
            card = None
        if card is not None:
            cards.append(card)

    return _json_safe({
        "schema_version": 2,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "dataset_start": work["date"].min().date().isoformat(),
        "dataset_end": work["date"].max().date().isoformat(),
        "n_days": int(len(work)),
        "span_days": span_days,
        "n_clean_home": int(clean.sum()),
        "n_hrv_nights": int((clean & work["hrv"].notna()).sum()) if "hrv" in work.columns else 0,
        "cards": cards,
    })

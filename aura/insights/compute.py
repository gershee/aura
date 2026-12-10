"""Compute up to 8 generic, gated deep insight cards from normalized user data.

Every card is computed strictly from the loaded user tables (``daily_full.csv``,
``runs_full.csv``, ``sick_labels.json`` / ``events.json``), with zero hardcoded personal
numbers, dates, locations, or person-specific thresholds. Unsupported or
non-significant cards are dropped (never faked).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .. import config
from .dataset import build_daily, build_runs
from .stats_utils import add_dummies, mae_np, ols_hc3, r2_score_np, ridge_fit_predict, roc_auc


def _default_cache_dir() -> Path:
    return config.WORK / "insights" / "cache"


def _default_cards_path() -> Path:
    return config.WORK / "insights" / "cards.json"


def _r(val: Any, nd: int = 2) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if np.isnan(fv) or np.isinf(fv):
        return None
    return round(fv, nd)


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars and NaN/Inf values to JSON-safe Python primitives."""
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


def _boot_mean_ci(arr: Any, n_boot: int = 1000, seed: int = 42) -> tuple[float | None, float | None, float | None]:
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


def ensure_cache(
    cache_dir: Path | None = None,
    data_dir: Path | None = None,
    force: bool = False,
) -> tuple[Path, Path]:
    """Ensure ``daily_full.csv`` and ``runs_full.csv`` exist and are fresher than inputs."""
    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    ddir = Path(data_dir) if data_dir is not None else config.DATA
    daily_csv = cdir / "daily_full.csv"
    runs_csv = cdir / "runs_full.csv"

    needs_rebuild = force or (not daily_csv.exists())
    if not needs_rebuild and (ddir / "runs.json").exists() and (not runs_csv.exists()):
        needs_rebuild = True
    if not needs_rebuild and daily_csv.exists():
        src_paths = [ddir / "daily_tagged.csv", ddir / "runs.json"]
        src_mtime = max((p.stat().st_mtime for p in src_paths if p.exists()), default=0.0)
        cache_mtime = daily_csv.stat().st_mtime
        if runs_csv.exists():
            cache_mtime = min(cache_mtime, runs_csv.stat().st_mtime)
        if src_mtime > cache_mtime:
            needs_rebuild = True

    if needs_rebuild:
        df, wx_h = build_daily(data_dir=ddir, cache_dir=cdir, write=True)
        build_runs(df, wx_h, data_dir=ddir, cache_dir=cdir, write=True)
    return daily_csv, runs_csv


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

    hrv_pen = float(m_hrv["params"]["wknd"])
    hrv_p = float(m_hrv["p"]["wknd"])
    ss_pen = float(m_ss["params"]["wknd"])
    ss_p = float(m_ss["p"]["wknd"])
    sc_pen = float(m_sc["params"]["wknd"])
    sc_p = float(m_sc["p"]["wknd"])

    sig_hrv = hrv_pen <= -1.0 and hrv_p < 0.05
    sig_ss = ss_pen >= 1.2 and ss_p < 0.05
    sig_sc = sc_pen <= -2.0 and sc_p < 0.05
    borderline = (
        (hrv_pen <= -1.0 and hrv_p < 0.10)
        or (ss_pen >= 1.2 and ss_p < 0.10)
        or (sc_pen <= -2.0 and sc_p < 0.10)
    )
    if not (sig_hrv or sig_ss or sig_sc or borderline):
        return None

    tr, te = _half_split(midlate)
    h1_hrv, _, _ = _safe_ols_coef(tr, names, "hrv_dev", "wknd")
    h2_hrv, _, _ = _safe_ols_coef(te, names, "hrv_dev", "wknd")
    h1_sc, _, _ = _safe_ols_coef(tr, names, "score_dev", "wknd")
    h2_sc, _, _ = _safe_ols_coef(te, names, "score_dev", "wknd")
    halves_agree = (h1_hrv is not None and h2_hrv is not None and h1_hrv < 0 and h2_hrv < 0)

    is_lead = (not (sig_hrv or sig_ss or sig_sc)) or len(midlate) < 60 or not halves_agree

    sat_late = late23[late23["sat"] == 1]
    we_nocal = late23[(late23["wknd"] == 1) & (late23["cal_any_eve"] == 0)] if has_cal else late23.iloc[0:0]

    w6 = w[w["clean_pair"] & w["rem_dev"].notna() & (w["bed"] >= 5.0) & (w["bed"] < 7.5)].dropna(
        subset=["in_bed", "day_stress"]
    ).copy()
    rem_pen, _, rem_p = _safe_ols_coef(w6, names, "rem_dev", "wknd") if len(w6) >= 30 else (None, None, None)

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
        "sat_late_hrv": _r(sat_late["hrv_dev"].mean(), 1) if len(sat_late) >= 5 else None,
        "sat_late_score": _r(sat_late["score_dev"].mean(), 1) if len(sat_late) >= 5 else None,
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
        "matched_rem_n": int(len(w6)),
        "matched_rem_pen": _r(rem_pen, 1) if rem_pen is not None else None,
        "matched_rem_p": _r(rem_p, 4) if rem_p is not None else None,
        "h1_n": int(len(tr)),
        "h1_hrv": _r(h1_hrv, 2),
        "h1_score": _r(h1_sc, 2),
        "h2_n": int(len(te)),
        "h2_hrv": _r(h2_hrv, 2),
        "h2_score": _r(h2_sc, 2),
    }

    stats_bullets = [
        (
            f"Past 11:00 PM on Sun\u2013Thu (n={metrics['wkday_late_n']}, avg bed {metrics['wkday_late_bed']}, "
            f"{metrics['wkday_late_inbed']:.2f} h in bed): HRV {metrics['wkday_late_hrv']:+.1f} ms "
            f"(95% CI {wk_ci_lo:+.1f} to {wk_ci_hi:+.1f}), sleep stress {metrics['wkday_late_ss']:+.1f}, "
            f"sleep score {metrics['wkday_late_score']:+.1f} pts."
        ),
        (
            f"Past 11:00 PM on Fri/Sat (n={metrics['wknd_late_n']}, avg bed {metrics['wknd_late_bed']}, "
            f"{metrics['wknd_late_inbed']:.2f} h in bed): HRV {metrics['wknd_late_hrv']:+.1f} ms "
            f"(95% CI {we_ci_lo:+.1f} to {we_ci_hi:+.1f}), sleep stress {metrics['wknd_late_ss']:+.1f}, "
            f"sleep score {metrics['wknd_late_score']:+.1f} pts."
        ),
        (
            f"Strictly matched 11:00 PM\u20131:30 AM window controlling for exact bedtime, time in bed, "
            f"daytime stress, and run miles (n={metrics['matched_wkday_n']} vs {metrics['matched_wknd_n']}): "
            f"Fri/Sat penalty is {metrics['matched_hrv_pen']:+.2f} ms HRV (p={_fmt_p(metrics['matched_hrv_p'])}), "
            f"{metrics['matched_ss_pen']:+.2f} sleep stress (p={_fmt_p(metrics['matched_ss_p'])}), "
            f"{metrics['matched_score_pen']:+.2f} sleep score (p={_fmt_p(metrics['matched_score_p'])})."
        ),
    ]
    if h1_hrv is not None and h2_hrv is not None:
        nocal_txt = (
            f"; Fri/Sat without evening calendar events (n={metrics['wknd_nocal_n']}): HRV {metrics['wknd_nocal_hrv']:+.1f} ms."
            if metrics["wknd_nocal_hrv"] is not None
            else "."
        )
        stats_bullets.append(
            f"Chronological half-split inside matched window: first half (n={metrics['h1_n']}) HRV {h1_hrv:+.2f} ms / "
            f"score {h1_sc:+.1f} pts; second half (n={metrics['h2_n']}) HRV {h2_hrv:+.2f} ms / score {h2_sc:+.1f} pts{nocal_txt}"
        )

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

    # Data-driven thresholds from user's own clean-home distribution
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
        "year": df["year"],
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
    stc["is_wkday"] = (~stc["dow_D"].isin([4, 5])).astype(int)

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

    g0 = stc[stc["bstack"] == 0]
    g1 = stc[stc["bstack"] == 1]
    g2p = stc[stc["bstack"] >= 2]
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
        (0, 0, 0): "None",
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
    h1_k0_c = _r((tr[tr["bstack"] == 0]["hrv_next"] <= crash_thr).mean() * 100.0, 0) if (tr["bstack"] == 0).sum() >= 5 else None
    h1_k2_c = _r((tr[tr["bstack"] >= 2]["hrv_next"] <= crash_thr).mean() * 100.0, 0) if (tr["bstack"] >= 2).sum() >= 5 else None
    h2_k0_c = _r((te[te["bstack"] == 0]["hrv_next"] <= crash_thr).mean() * 100.0, 0) if (te["bstack"] == 0).sum() >= 5 else None
    h2_k2_c = _r((te[te["bstack"] >= 2]["hrv_next"] <= crash_thr).mean() * 100.0, 0) if (te["bstack"] >= 2).sum() >= 5 else None
    halves_agree = (
        h1_k0_c is not None and h1_k2_c is not None and h2_k0_c is not None and h2_k2_c is not None
        and h1_k2_c > h1_k0_c and h2_k2_c > h2_k0_c
    )
    is_lead = (len(g2p) < 20) or (p_hrv_0v2 >= 0.05) or (not halves_agree)

    wkd = stc[stc["is_wkday"] == 1]
    wkd_crash = {
        k: _r((wkd[wkd["bstack"] == k]["hrv_next"] <= crash_thr).mean() * 100.0, 1)
        if (wkd["bstack"] == k).sum() >= 5 else None
        for k in (0, 1)
    }
    wkd_crash[2] = _r((wkd[wkd["bstack"] >= 2]["hrv_next"] <= crash_thr).mean() * 100.0, 1) if (wkd["bstack"] >= 2).sum() >= 5 else None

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
        "wkd_n": int(len(wkd)),
        "wkd_k0_crash": wkd_crash[0],
        "wkd_k1_crash": wkd_crash[1],
        "wkd_k2_crash": wkd_crash[2],
        "h1_k0_c": h1_k0_c,
        "h1_k2_c": h1_k2_c,
        "h2_k0_c": h2_k0_c,
        "h2_k2_c": h2_k2_c,
    }

    stats_bullets = [
        (
            f"Thresholds from your distribution: late bed {late_bed_lbl}+, high day stress {hi_stress_thr}+, "
            f"big run {big_run_mi_thr:g}+ mi (HRV crash = {crash_thr:+.1f} ms or worse)."
        ),
        (
            f"Clean home nights (n={metrics['n_total']}): 0 stressors (n={by_k[0]['n']}) HRV {by_k[0]['hrv']:+.1f} ms / "
            f"{by_k[0]['crash_pct']:.1f}% crash; 1 stressor (n={by_k[1]['n']}) HRV {by_k[1]['hrv']:+.1f} ms / "
            f"{by_k[1]['crash_pct']:.1f}% crash; 2+ stressors (n={metrics['k2_n']}) HRV {metrics['k2p_hrv']:+.1f} ms / "
            f"sleep score {metrics['k2p_score']:+.1f} pts / {metrics['k2p_crash']:.1f}% crash (p={_fmt_p(metrics['p_hrv_0v2'])})."
        ),
        (
            f"Day-of-week adjusted super-additivity test on sleep score: extra penalty at 2+ stressors beyond linearity is "
            f"{metrics['superadd_extra_score']:+.2f} pts (p={_fmt_p(metrics['superadd_p'])})."
        ),
    ]
    if wkd_crash[0] is not None and wkd_crash[2] is not None:
        stats_bullets.append(
            f"Sun\u2013Thu weeknights only (n={metrics['wkd_n']}): crash rate climbs {wkd_crash[0]:.1f}% (0) "
            f"to {wkd_crash[1]:.1f}% (1) to {wkd_crash[2]:.1f}% (2+)."
        )
    if halves_agree:
        stats_bullets.append(
            f"Chronological split replication (0 vs 2+ stressors crash rate): first half {h1_k0_c:.0f}% to {h1_k2_c:.0f}%, "
            f"second half {h2_k0_c:.0f}% to {h2_k2_c:.0f}%."
        )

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
    core_req = ("hrv", "sleep_stress", "rhr", "rhr_cbase", "in_bed_h", "day_stress_avg", "day_stress_avg_cbase",
                "day_bb_low", "day_bb_low_cbase", "day_bb_drained", "day_steps", "day_steps_cbase")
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
        "day_bb_low_cdev": d["day_bb_low"] - d["day_bb_low_cbase"],
        "day_bb_drained": d["day_bb_drained"],
        "day_steps_cdev": d["day_steps"] - d["day_steps_cbase"],
        "is_sat": (d["dow_num"] == 5).astype(float),
        "is_fri": (d["dow_num"] == 4).astype(float),
        "is_sun": (d["dow_num"] == 6).astype(float),
    }

    cols_9pm = [
        "prev_hrv_vs7", "prev_rhr_vs28", "prev_ss_vs7", "prev_in_bed",
        "day_stress_cdev", "day_bb_low_cdev", "day_bb_drained", "day_steps_cdev",
        "is_sat", "is_fri", "is_sun",
    ]
    if (d["run_miles"].fillna(0) > 0).sum() >= 15:
        F_dict["run_miles"] = d["run_miles"].fillna(0.0)
        F_dict["run_miles_prev"] = d["run_miles"].shift(1).fillna(0.0)
        F_dict["run_load"] = d["run_load"].fillna(0.0)
        cols_9pm.extend(["run_miles", "run_miles_prev", "run_load"])

    for cal_col in ("cal_late", "cal_busy_h", "cal_social"):
        if cal_col in d.columns and (d[cal_col].fillna(0) > 0).sum() >= 10:
            F_dict[cal_col] = d[cal_col].fillna(0.0)
            cols_9pm.append(cal_col)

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
    tr = fc.iloc[:split_idx].copy()
    te = fc.iloc[split_idx:].copy()
    if len(tr) < 75 or len(te) < 95:
        return None

    p_hrv, w_9pm = ridge_fit_predict(tr[cols_9pm].values, tr["y_hrv_vs7"].values, te[cols_9pm].values, alpha=40.0)
    p_ss, _ = ridge_fit_predict(tr[cols_9pm].values, tr["y_ss_vs7"].values, te[cols_9pm].values, alpha=40.0)
    if has_bed:
        cols_bed = cols_9pm + ["tonight_bed"]
        p_bed, _ = ridge_fit_predict(tr[cols_bed].values, tr["y_hrv_vs7"].values, te[cols_bed].values, alpha=40.0)
        bed_vs7_r2 = r2_score_np(te["y_hrv_vs7"].values, p_bed)
    else:
        bed_vs7_r2 = None

    y_te = te["y_hrv_vs7"].values
    y_te_s = te["y_ss_vs7"].values
    vs7_r2 = r2_score_np(y_te, p_hrv)
    if np.isnan(vs7_r2) or vs7_r2 < 0.08:
        return None

    crash_thr = -round(float(np.clip(0.75 * np.std(y_te), 3.5, 7.0)), 1)
    crash_auc_vs7 = roc_auc((y_te <= crash_thr).astype(int), -p_hrv)
    if np.isnan(crash_auc_vs7) or crash_auc_vs7 < 0.65:
        return None

    te["p_hrv"] = p_hrv
    te["p_ss"] = p_ss

    # Bucket predictions into Green / Neutral / Amber / Red (quantile fallback keeps bins well-populated)
    q_edges = np.quantile(p_hrv, [0.0, 0.20, 0.45, 0.70, 1.0])
    if len(np.unique(q_edges)) == 5:
        q_edges[0] -= 1.0
        q_edges[-1] += 1.0
        te["risk_bin"] = pd.cut(te["p_hrv"], bins=q_edges, labels=["Red", "Amber", "Neutral", "Green"])
    else:
        te["risk_bin"] = pd.qcut(te["p_hrv"].rank(method="first"), q=[0.0, 0.20, 0.45, 0.70, 1.0], labels=["Red", "Amber", "Neutral", "Green"])

    risk_bins: list[dict[str, Any]] = []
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
    if red_bin["n"] < 8 or grn_bin["n"] < 15:
        return None
    if (red_bin["crash_pct"] or 0.0) < (grn_bin["crash_pct"] or 0.0) + 15.0:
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
        "cal_late": "Late plan (8p+)",
        "cal_busy_h": "Busy hours",
        "cal_social": "Social day",
    }
    top_coefs = pd.Series(w_9pm, index=cols_9pm).sort_values(key=abs, ascending=False).head(5)
    drivers = [{"key": k, "label": driver_labels.get(k, k), "coef": _r(v, 2)} for k, v in top_coefs.items()]

    p_raw = p_hrv + te["base7_hrv"].values
    naive_r2 = r2_score_np(y_te, te["prev_hrv_vs7"].values)
    naive_mae = mae_np(te["y_hrv"].values, te["prev_hrv"].values)
    model_mae = mae_np(te["y_hrv"].values, p_raw)
    err_cut_pct = (1.0 - model_mae / naive_mae) * 100.0 if naive_mae > 0 else 0.0

    ss_spike_auc = roc_auc((y_te_s >= 5.0).astype(int), p_ss)
    ss_r2 = r2_score_np(y_te_s, p_ss)
    ss_naive_r2 = r2_score_np(y_te_s, te["prev_ss_vs7"].values)

    te_h1, te_h2 = _half_split(te)
    r2_h1 = r2_score_np(te_h1["y_hrv_vs7"].values, te_h1["p_hrv"].values)
    r2_h2 = r2_score_np(te_h2["y_hrv_vs7"].values, te_h2["p_hrv"].values)

    risk_ratio = (red_bin["crash_pct"] / grn_bin["crash_pct"]) if (grn_bin["crash_pct"] or 0) > 0 else None
    is_lead = (vs7_r2 < 0.15) or (crash_auc_vs7 < 0.70)

    metrics = {
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "train_span": f"{tr['date'].min().date()}..{tr['date'].max().date()}",
        "test_span": f"{te['date'].min().date()}..{te['date'].max().date()}",
        "crash_thr": crash_thr,
        "vs7_r2": _r(vs7_r2, 3),
        "vs7_r2_h1": _r(r2_h1, 3),
        "vs7_r2_h2": _r(r2_h2, 3),
        "raw_r2": _r(r2_score_np(te["y_hrv"].values, p_raw), 3),
        "mae": _r(model_mae, 2),
        "naive_r2": _r(naive_r2, 3),
        "naive_mae": _r(naive_mae, 2),
        "err_cut_pct": _r(err_cut_pct, 0),
        "crash_auc": _r(crash_auc_vs7, 3),
        "bed_vs7_r2": _r(bed_vs7_r2, 3) if bed_vs7_r2 is not None else None,
        "ss_r2": _r(ss_r2, 3),
        "ss_naive_r2": _r(ss_naive_r2, 3),
        "ss_spike_auc": _r(ss_spike_auc, 3),
        "green_n": grn_bin["n"],
        "green_hrv": grn_bin["actual_hrv_vs7"],
        "green_crash_pct": grn_bin["crash_pct"],
        "red_n": red_bin["n"],
        "red_hrv": red_bin["actual_hrv_vs7"],
        "red_crash_pct": red_bin["crash_pct"],
        "risk_ratio": _r(risk_ratio, 1),
    }

    bed_bit = f"; adding bedtime lifts R\u00b2 to {metrics['bed_vs7_r2']:+.3f}" if metrics["bed_vs7_r2"] is not None else ""
    stats_bullets = [
        (
            f"Strictly out-of-sample causal Ridge model: trained on earlier 40% ({metrics['train_span']}, n={metrics['n_train']}) "
            f"and evaluated blind on later 60% ({metrics['test_span']}, n={metrics['n_test']})."
        ),
        (
            f"HRV vs 7-day average: 9 PM model R\u00b2={metrics['vs7_r2']:+.3f} (split halves {metrics['vs7_r2_h1']:+.3f} / "
            f"{metrics['vs7_r2_h2']:+.3f}; raw R\u00b2={metrics['raw_r2']:.3f}; MAE {metrics['mae']:.2f} ms vs "
            f"{metrics['naive_mae']:.2f} ms persistence, R\u00b2={metrics['naive_r2']:+.3f}, {metrics['err_cut_pct']:.0f}% error cut; "
            f"Crash AUC={metrics['crash_auc']:.3f}{bed_bit})."
        ),
        (
            f"Held-out 9 PM risk buckets (crash <= {crash_thr:+.1f} ms): Green (n={metrics['green_n']}) averages "
            f"{metrics['green_hrv']:+.1f} ms with {metrics['green_crash_pct']:.1f}% crash vs Red (n={metrics['red_n']}) "
            f"{metrics['red_hrv']:+.1f} ms with {metrics['red_crash_pct']:.1f}% crash"
            + (f" ({metrics['risk_ratio']:.1f}x risk gap)." if metrics["risk_ratio"] is not None else ".")
        ),
        (
            f"Sleep stress vs 7-day average: R\u00b2={metrics['ss_r2']:+.3f} (vs persistence {metrics['ss_naive_r2']:+.3f}), "
            f"Spike AUC={metrics['ss_spike_auc']:.3f}."
        ),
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
    if any(c not in df.columns for c in need):
        return None
    if (df["run_miles"].fillna(0) > 0).sum() < 25:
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
            sub = pd.DataFrame({
                "x": exp_col[mask],
                "y": y[mask],
                "dow": dow_out[mask],
                "year": df["year"][mask],
                "ran_d1": ran_d1[mask] if k >= 2 else 0.0,
            })
            if len(sub) < 60:
                return None
            dd, nd = add_dummies(sub, "dow", "d")
            dy, ny = add_dummies(sub, "year", "y")
            if k >= 2:
                X = np.column_stack([sub["x"], sub["ran_d1"], dd, dy])
                names = ["x", "ran_d1"] + nd + ny
            else:
                X = np.column_stack([sub["x"], dd, dy])
                names = ["x"] + nd + ny
            m = ols_hc3(X, sub["y"].values, names)
            target_list.append({
                "lag": k,
                "label": f"+{k}n",
                "hrv": _r(m["params"]["x"], 2),
                "se": _r(m["se"]["x"], 2),
                "p": _r(m["p"]["x"], 4),
                "n": int(len(sub)),
            })

    # Controlled 48h Run Supercompensation
    sup = pd.DataFrame({
        "date": df["date"],
        "year": df["year"],
        "clean_pair": clean & clean.shift(-2).fillna(False),
        "any_run_D": (df["run_miles"].fillna(0) > 0).astype(float),
        "miles_D": df["run_miles"].fillna(0),
        "miles_D1": df["run_miles"].shift(-1).fillna(0),
        "stress_D1": df["day_stress_avg"].shift(-1),
        "bed_D2": df["bed_h18"].shift(-2),
        "mi28": df["run_miles_28d"],
        "dow2": df["dow_num"].shift(-2),
        "hrv2": df["hrv_dev"].shift(-2),
        "rhr2": df["rhr_dev"].shift(-2),
        "ss2": df["sleep_stress_dev"].shift(-2),
    }).sort_values("date")

    def _fit_sup(xcol: str, outc: str):
        sub = sup[sup["clean_pair"]].dropna(subset=[outc, xcol, "miles_D1", "stress_D1", "bed_D2", "mi28", "dow2"])
        if len(sub) < 80:
            return None, None, None
        dd, nd = add_dummies(sub, "dow2", "d")
        dy, ny = add_dummies(sub, "year", "y")
        X = np.column_stack([sub[xcol], sub["miles_D1"], sub["stress_D1"], sub["bed_D2"], sub["mi28"], dd, dy])
        m = ols_hc3(X, sub[outc].values, [xcol, "miles_D1", "stress_D1", "bed_D2", "mi28"] + nd + ny)
        tr, te = _half_split(sub)
        h1, _, _ = _safe_ols_coef(tr, [xcol, "miles_D1", "stress_D1", "bed_D2", "mi28"], outc, xcol, dummy_cols=["dow2"])
        h2, _, _ = _safe_ols_coef(te, [xcol, "miles_D1", "stress_D1", "bed_D2", "mi28"], outc, xcol, dummy_cols=["dow2"])
        return m, h1, h2

    m_run_hrv2, run_h1, run_h2 = _fit_sup("any_run_D", "hrv2")
    m_run_rhr2, _, _ = _fit_sup("any_run_D", "rhr2")
    m_run_ss2, ss_h1, ss_h2 = _fit_sup("any_run_D", "ss2")
    m_mi_hrv2, _, _ = _fit_sup("miles_D", "hrv2")
    if m_run_hrv2 is None or m_run_rhr2 is None or m_run_ss2 is None or m_mi_hrv2 is None:
        return None

    # 72h Low-Step Penalty
    sed = pd.DataFrame({
        "date": df["date"],
        "year": df["year"],
        "clean_pair": clean & clean.shift(-3).fillna(False),
        "sed_D": (df["day_steps"] <= low_step_thr).astype(float),
        "steps_D1": df["day_steps"].shift(-1) / 1000.0,
        "steps_D2": df["day_steps"].shift(-2) / 1000.0,
        "mi28": df["run_miles_28d"],
        "dow3": df["dow_num"].shift(-3),
        "hrv3": df["hrv_dev"].shift(-3),
        "rhr3": df["rhr_dev"].shift(-3),
        "ss3": df["sleep_stress_dev"].shift(-3),
    }).sort_values("date")

    def _fit_sed(outc: str):
        sub = sed[sed["clean_pair"]].dropna(subset=[outc, "sed_D", "steps_D1", "steps_D2", "mi28", "dow3"])
        if len(sub) < 80:
            return None, None, None
        dd, nd = add_dummies(sub, "dow3", "d")
        dy, ny = add_dummies(sub, "year", "y")
        m = ols_hc3(np.column_stack([sub["sed_D"], sub["steps_D1"], sub["steps_D2"], sub["mi28"], dd, dy]), sub[outc].values, ["sed_D", "steps_D1", "steps_D2", "mi28"] + nd + ny)
        tr, te = _half_split(sub)
        h1, _, _ = _safe_ols_coef(tr, ["sed_D", "steps_D1", "steps_D2", "mi28"], outc, "sed_D", dummy_cols=["dow3"])
        h2, _, _ = _safe_ols_coef(te, ["sed_D", "steps_D1", "steps_D2", "mi28"], outc, "sed_D", dummy_cols=["dow3"])
        return m, h1, h2

    m_sed_h, sed_h1, sed_h2 = _fit_sed("hrv3")
    m_sed_r, sed_r1, sed_r2 = _fit_sed("rhr3")
    m_sed_s, _, _ = _fit_sed("ss3")
    if m_sed_h is None or m_sed_r is None or m_sed_s is None:
        return None

    r_hrv = float(m_run_hrv2["params"]["any_run_D"])
    r_p = float(m_run_hrv2["p"]["any_run_D"])
    s_hrv = float(m_sed_h["params"]["sed_D"])
    s_hp = float(m_sed_h["p"]["sed_D"])
    s_rhr = float(m_sed_r["params"]["sed_D"])
    s_rp = float(m_sed_r["p"]["sed_D"])

    run_sig = (r_hrv > 0.8 and r_p < 0.05)
    sed_sig = ((s_hrv < -0.8 and s_hp < 0.05) or (s_rhr > 0.3 and s_rp < 0.05))
    run_border = (r_hrv > 0.8 and r_p < 0.10)
    sed_border = ((s_hrv < -0.8 and s_hp < 0.10) or (s_rhr > 0.3 and s_rp < 0.10))

    if not (run_sig or sed_sig or run_border or sed_border):
        return None

    if (run_sig or run_border) and (sed_sig or sed_border):
        mode = "both"
    elif run_sig or run_border:
        mode = "run_only"
    else:
        mode = "sed_only"

    is_lead = (not (run_sig and sed_sig))
    low_step_k = round(low_step_thr / 1000.0, 1)

    metrics = {
        "mode": mode,
        "low_step_thr": low_step_thr,
        "low_step_k": low_step_k,
        "run_48h_hrv": _r(r_hrv, 2),
        "run_48h_hrv_p": _r(r_p, 4),
        "run_48h_hrv_n": int(m_run_hrv2["n"]),
        "run_48h_h1": _r(run_h1, 2),
        "run_48h_h2": _r(run_h2, 2),
        "run_48h_rhr": _r(m_run_rhr2["params"]["any_run_D"], 2),
        "run_48h_rhr_p": _r(m_run_rhr2["p"]["any_run_D"], 4),
        "run_48h_ss": _r(m_run_ss2["params"]["any_run_D"], 2),
        "run_48h_ss_p": _r(m_run_ss2["p"]["any_run_D"], 4),
        "miles_48h_slope": _r(m_mi_hrv2["params"]["miles_D"], 2),
        "miles_48h_p": _r(m_mi_hrv2["p"]["miles_D"], 4),
        "sed_72h_hrv": _r(s_hrv, 2),
        "sed_72h_hrv_p": _r(s_hp, 4),
        "sed_72h_hrv_n": int(m_sed_h["n"]),
        "sed_72h_h1": _r(sed_h1, 2),
        "sed_72h_h2": _r(sed_h2, 2),
        "sed_72h_rhr": _r(s_rhr, 2),
        "sed_72h_rhr_p": _r(s_rp, 5),
        "sed_72h_rhr_n": int(m_sed_r["n"]),
        "sed_72h_ss": _r(m_sed_s["params"]["sed_D"], 2),
        "sed_72h_ss_p": _r(m_sed_s["p"]["sed_D"], 4),
    }

    stats_bullets = [
        (
            f"48h run rebound (controlling D+1 miles, D+1 stress, D+2 bedtime, 28d mileage, DOW, Year; n={metrics['run_48h_hrv_n']}): "
            f"HRV {metrics['run_48h_hrv']:+.2f} ms (p={_fmt_p(metrics['run_48h_hrv_p'])}; +{metrics['miles_48h_slope']:.2f} ms/mile p={_fmt_p(metrics['miles_48h_p'])}), "
            f"RHR {metrics['run_48h_rhr']:+.2f} bpm (p={_fmt_p(metrics['run_48h_rhr_p'])}), sleep stress {metrics['run_48h_ss']:+.2f} (p={_fmt_p(metrics['run_48h_ss_p'])})."
        ),
        (
            f"72h low-step dip (<={low_step_thr:,} steps; controlling D+1 & D+2 steps, 28d mileage, DOW, Year): "
            f"HRV {metrics['sed_72h_hrv']:+.2f} ms (n={metrics['sed_72h_hrv_n']}, p={_fmt_p(metrics['sed_72h_hrv_p'])}), "
            f"RHR {metrics['sed_72h_rhr']:+.2f} bpm (n={metrics['sed_72h_rhr_n']}, p={_fmt_p(metrics['sed_72h_rhr_p'])}), "
            f"sleep stress {metrics['sed_72h_ss']:+.2f} (p={_fmt_p(metrics['sed_72h_ss_p'])})."
        ),
        (
            f"Chronological half-splits: 48h run rebound HRV {metrics['run_48h_h1']:+.2f} / {metrics['run_48h_h2']:+.2f} ms; "
            f"72h low-step HRV {metrics['sed_72h_h1']:+.2f} / {metrics['sed_72h_h2']:+.2f} ms."
        ),
    ]

    return {
        "id": "run_couch_wave",
        "order": 4,
        "kicker": "Multi-day wave",
        "badge": "Early lead" if is_lead else None,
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
    X_h = np.column_stack(x_parts + ([dd] if dd.shape[1] else []))
    m_hrv = ols_hc3(X_h, c_hrv["hrv"].values, x_names + nd)
    c_hrv["pred_hrv"] = m_hrv["yhat"]

    monthly: list[dict[str, Any]] = []
    for ym, g in c_hrv.groupby("ym", sort=True):
        if len(g) < 5:
            continue
        monthly.append({
            "ym": str(ym),
            "n": int(len(g)),
            "actual_hrv": _r(g["hrv"].mean(), 1),
            "pred_hrv": _r(g["pred_hrv"].mean(), 1),
            "mi28": _r(g["run_miles_28d"].mean(), 1),
        })
    if len(monthly) < 6:
        return None

    # RHR decomposition
    rhr_req = ["rhr", "run_miles_28d", "day_steps"] + (["wx_daylight_h"] if has_wx else [])
    c_rhr = c.dropna(subset=rhr_req).copy()
    m_rhr_all = None
    if len(c_rhr) >= 180:
        d_d, n_d = add_dummies(c_rhr, "dow_num", "d")
        d_y, n_y = add_dummies(c_rhr, "year", "y")
        r_parts = [c_rhr["run_miles_28d"].values, c_rhr["day_steps"].values / 1000.0]
        r_names = ["mi28", "steps_k"]
        if has_wx:
            r_parts.insert(0, c_rhr["wx_daylight_h"].values)
            r_names.insert(0, "daylight_h")
        Xr = np.column_stack(r_parts + ([d_d] if d_d.shape[1] else []) + ([d_y] if d_y.shape[1] else []))
        m_rhr_all = ols_hc3(Xr, c_rhr["rhr"].values, r_names + n_d + n_y)

    hrv_r2 = float(m_hrv["r2"])
    rhr_r2 = float(m_rhr_all["r2"]) if m_rhr_all else 0.0
    p_vals = [float(m_hrv["p"][k]) for k in x_names if k in m_hrv["p"]]
    if m_rhr_all:
        p_vals.extend(float(m_rhr_all["p"][k]) for k in ("mi28", "daylight_h") if k in m_rhr_all["p"])
    if (hrv_r2 < 0.12 and rhr_r2 < 0.12) or (not any(p < 0.01 for p in p_vals)):
        return None

    # Optional within-month dew point check
    dew_hrv, dew_p, dew_n = None, None, 0
    if "wx_night_dew_f" in c.columns and "sleep_stress" in c.columns and "bed_h18" in c.columns:
        ch_dew = c.dropna(subset=["hrv", "sleep_stress", "wx_night_dew_f", "day_stress_avg", "bed_h18", "run_miles_28d"]).copy()
        if len(ch_dew) >= 120 and ch_dew["month"].nunique() >= 6:
            dy_d, ny_d = add_dummies(ch_dew, "year", "y")
            dm_d, nm_d = add_dummies(ch_dew, "month", "m")
            dd_d, nd_d = add_dummies(ch_dew, "dow_num", "d")
            Xd = np.column_stack([ch_dew["wx_night_dew_f"], ch_dew["day_stress_avg"], ch_dew["bed_h18"], ch_dew["run_miles_28d"], dy_d, dm_d, dd_d])
            m_dew_h = ols_hc3(Xd, ch_dew["hrv"].values, ["dew", "stress", "bed", "mi28"] + ny_d + nm_d + nd_d)
            dew_hrv = _r(m_dew_h["params"]["dew"] * 10.0, 2)
            dew_p = _r(m_dew_h["p"]["dew"], 4)
            dew_n = int(m_dew_h["n"])

    peak_m = max(monthly, key=lambda r: r["actual_hrv"])
    low_m = min(monthly, key=lambda r: r["actual_hrv"])
    last_m = monthly[-1]

    has_runs = float(c_hrv["run_miles_28d"].max()) > 5.0
    hrv_mi100 = _r(m_hrv["params"]["mi28"] * 100.0, 2) if has_runs else None
    hrv_mi100_p = _r(m_hrv["p"]["mi28"], 5) if has_runs else None
    hrv_daylight = _r(m_hrv["params"]["daylight_h"], 2) if has_wx else None
    hrv_daylight_p = _r(m_hrv["p"]["daylight_h"], 4) if has_wx else None
    hrv_stress_p = _r(m_hrv["p"]["day_stress"], 4)

    is_lead = (len(monthly) < 12) or (hrv_r2 < 0.18 and rhr_r2 < 0.18)

    metrics = {
        "has_wx": has_wx,
        "has_runs": has_runs,
        "n_months": int(len(monthly)),
        "hrv_n": int(m_hrv["n"]),
        "hrv_r2": _r(hrv_r2, 3),
        "hrv_r2_pct": _r(hrv_r2 * 100.0, 1),
        "hrv_mi100": hrv_mi100,
        "hrv_mi100_p": hrv_mi100_p,
        "hrv_daylight_h": hrv_daylight,
        "hrv_daylight_p": hrv_daylight_p,
        "hrv_stress_coef": _r(m_hrv["params"]["day_stress"], 2),
        "hrv_stress_p": hrv_stress_p,
        "rhr_n": int(m_rhr_all["n"]) if m_rhr_all else 0,
        "rhr_r2": _r(rhr_r2, 3) if m_rhr_all else None,
        "rhr_mi100": _r(m_rhr_all["params"]["mi28"] * 100.0, 2) if (m_rhr_all and has_runs) else None,
        "rhr_mi100_p": _r(m_rhr_all["p"]["mi28"], 5) if (m_rhr_all and has_runs) else None,
        "rhr_daylight_h": _r(m_rhr_all["params"]["daylight_h"], 3) if (m_rhr_all and has_wx) else None,
        "rhr_daylight_p": _r(m_rhr_all["p"]["daylight_h"], 5) if (m_rhr_all and has_wx) else None,
        "rhr_steps_1k": _r(m_rhr_all["params"]["steps_k"], 3) if m_rhr_all else None,
        "rhr_steps_p": _r(m_rhr_all["p"]["steps_k"], 3) if m_rhr_all else None,
        "dew_n": dew_n,
        "dew_hrv_per_10f": dew_hrv,
        "dew_hrv_p": dew_p,
        "peak_ym": peak_m["ym"],
        "peak_hrv": peak_m["actual_hrv"],
        "low_ym": low_m["ym"],
        "low_hrv": low_m["actual_hrv"],
        "last_ym": last_m["ym"],
        "last_hrv": last_m["actual_hrv"],
    }

    hrv_bits = []
    if hrv_mi100 is not None:
        hrv_bits.append(f"running {hrv_mi100:+.1f} ms/100mi (p={_fmt_p(hrv_mi100_p)})")
    if hrv_daylight is not None:
        hrv_bits.append(f"daylight {hrv_daylight:+.2f} ms/h (p={_fmt_p(hrv_daylight_p)})")
    hrv_bits.append(f"day stress {metrics['hrv_stress_coef']:+.2f} ms/pt (p={_fmt_p(hrv_stress_p)})")

    stats_bullets = [
        (
            f"Monthly HRV decomposition across {metrics['n_months']} months (n={metrics['hrv_n']}, R\u00b2={metrics['hrv_r2']:.3f}): "
            + ", ".join(hrv_bits)
            + f". Range: low {low_m['ym']} ({low_m['actual_hrv']} ms) to peak {peak_m['ym']} ({peak_m['actual_hrv']} ms)."
        ),
    ]
    if m_rhr_all is not None:
        r_bits = []
        if metrics["rhr_mi100"] is not None:
            r_bits.append(f"{metrics['rhr_mi100']:+.2f} bpm per +100 mi/28d (p={_fmt_p(metrics['rhr_mi100_p'])})")
        if metrics["rhr_daylight_h"] is not None:
            r_bits.append(f"{metrics['rhr_daylight_h']:+.3f} bpm per hour of daylight (p={_fmt_p(metrics['rhr_daylight_p'])})")
        r_bits.append(f"{metrics['rhr_steps_1k']:+.3f} bpm per 1k steps (p={_fmt_p(metrics['rhr_steps_p'])})")
        stats_bullets.append(f"Resting HR model (n={metrics['rhr_n']}, R\u00b2={metrics['rhr_r2']:.3f}): " + ", ".join(r_bits) + ".")
    if dew_hrv is not None:
        stats_bullets.append(
            f"Within-month dry-air check (n={dew_n}): every 10\u00b0F change in overnight dew point shifts HRV "
            f"by {dew_hrv:+.2f} ms (p={_fmt_p(dew_p)})."
        )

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
    if "hrv_dev" not in df.columns or "day_stress_avg_dev" not in df.columns or "bed_h18_dev" not in df.columns:
        return None
    if "cal_n" not in df.columns or (df["cal_n"].fillna(0) > 0).sum() < 15:
        return None

    candidates: list[tuple[str, str]] = [
        ("cal_late", "Late plan (8p+)"),
        ("cal_busy_day", "Busy day (3+h)"),
        ("cal_social", "Social day"),
        ("cal_work", "Work meetings"),
        ("cal_build", "Build / meetup"),
        ("cal_exercise", "Workout event"),
    ]
    base_known = {c for c, _ in candidates}
    for col in sorted(df.columns):
        if col.startswith("cal_") and col not in base_known and col not in (
            "cal_n", "cal_busy_h", "cal_first_h", "cal_last_end_h", "cal_early",
            "cal_evening", "cal_allday_travel", "cal_travel", "cal_titles", "cal_text", "cal_late_social",
        ):
            lbl = col[4:].replace("_", " ").strip().title()
            candidates.append((col, lbl))

    ct = pd.DataFrame({
        "date": df["date"],
        "dow": df["dow_num"],
        "clean_pair": clean & clean.shift(-1).fillna(False),
        "hrv1": df["hrv_dev"].shift(-1),
        "ss1": df["sleep_stress_dev"].shift(-1) if "sleep_stress_dev" in df.columns else np.nan,
        "day_stress": df["day_stress_avg_dev"],
        "bed1": df["bed_h18_dev"].shift(-1),
        "miles": df["run_miles"].fillna(0.0),
    })
    if "cal_busy_h" in df.columns:
        ct["cal_busy_day"] = (df["cal_busy_h"].fillna(0.0) >= 3.0).astype(float)
    for col, _ in candidates:
        if col != "cal_busy_day" and col in df.columns:
            ct[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    ctc = ct[ct["clean_pair"] & ct["hrv1"].notna() & ct["day_stress"].notna() & ct["bed1"].notna()].sort_values("date").copy()
    if len(ctc) < 60:
        return None

    rows: list[dict[str, Any]] = []
    for col, lbl in candidates:
        if col not in ctc.columns:
            continue
        n_exp = int((ctc[col] > 0).sum())
        if n_exp < 12 or (len(ctc) - n_exp) < 20:
            continue
        ds_ef, ds_se, ds_p = _safe_ols_coef(ctc, [col, "bed1", "miles"], "day_stress", col, dummy_cols=["dow"])
        h_ef, h_se, h_p = _safe_ols_coef(ctc, [col, "bed1", "miles"], "hrv1", col, dummy_cols=["dow"])
        ss_ef, _, ss_p = _safe_ols_coef(ctc.dropna(subset=["ss1"]), [col, "bed1", "miles"], "ss1", col, dummy_cols=["dow"]) if ctc["ss1"].notna().sum() >= 60 else (None, None, None)
        if ds_ef is None or h_ef is None:
            continue

        sig_score = 0
        if ds_p is not None and ds_p < 0.05 and abs(ds_ef) >= 1.0:
            sig_score += 2
        if h_p is not None and h_p < 0.05 and abs(h_ef) >= 1.5:
            sig_score += 2
        if ss_p is not None and ss_p < 0.05 and ss_ef is not None and abs(ss_ef) >= 1.2:
            sig_score += 1

        rows.append({
            "key": col,
            "label": lbl,
            "n": n_exp,
            "day_stress": round(ds_ef, 2),
            "day_stress_se": round(ds_se, 2) if ds_se is not None else None,
            "day_stress_p": round(ds_p, 4) if ds_p is not None else None,
            "hrv_next": round(h_ef, 2),
            "hrv_next_se": round(h_se, 2) if h_se is not None else None,
            "hrv_next_p": round(h_p, 4) if h_p is not None else None,
            "ss_next": round(ss_ef, 2) if ss_ef is not None else None,
            "ss_next_p": round(ss_p, 4) if ss_p is not None else None,
            "_sig": sig_score,
        })

    if len(rows) < 2 or not any(r["_sig"] >= 2 for r in rows):
        return None

    # Keep up to 4 rows, ensuring significant ones stay included, sorted best HRV -> worst HRV
    rows.sort(key=lambda r: (-r["_sig"], -r["n"]))
    kept = rows[:4]
    kept.sort(key=lambda r: -(r["hrv_next"] or 0.0))
    for r in kept:
        r.pop("_sig", None)

    best_row = max(kept, key=lambda r: (r["hrv_next"] or 0.0) - (r["day_stress"] or 0.0))
    worst_row = min(kept, key=lambda r: (r["hrv_next"] or 0.0) - (r["day_stress"] or 0.0))
    is_lead = sum(1 for r in kept if (r["day_stress_p"] or 1.0) < 0.05 or (r["hrv_next_p"] or 1.0) < 0.05) < 2

    metrics = {
        "n_pairs": int(len(ctc)),
        "best_label": best_row["label"],
        "best_ds": best_row["day_stress"],
        "best_hrv": best_row["hrv_next"],
        "worst_label": worst_row["label"],
        "worst_ds": worst_row["day_stress"],
        "worst_hrv": worst_row["hrv_next"],
        "worst_ss": worst_row["ss_next"],
    }

    stats_bullets = [
        (
            f"{r['label']} (n={r['n']} clean nights, DOW/bedtime/run-miles adjusted): "
            f"daytime stress {r['day_stress']:+.2f} pts (p={_fmt_p(r['day_stress_p'])}), "
            f"next-night HRV {r['hrv_next']:+.2f} ms (p={_fmt_p(r['hrv_next_p'])})"
            + (f", next-night sleep stress {r['ss_next']:+.2f} (p={_fmt_p(r['ss_next_p'])})." if r["ss_next"] is not None else ".")
        )
        for r in kept
    ]

    return {
        "id": "calendar_recovery",
        "order": 6,
        "kicker": "Schedule & recovery",
        "badge": "Early lead" if is_lead else None,
        "chart_data": {"rows": kept},
        "metrics": metrics,
        "stats_bullets": stats_bullets,
    }


# ------------------------------------------------------------------ Card 7: Run Economy, Heat Cliff & Rest Spacing
def _card_7_run_economy_cliff(runs_df: pd.DataFrame) -> dict[str, Any] | None:
    if runs_df is None or runs_df.empty:
        return None
    need = ("is_outdoor", "hr_ok", "ef_pct_vs_60d", "morn_away", "morn_ev_exclude", "run_wx_temp_f", "run_wx_dew_f", "miles", "start_h", "days_since_run")
    if any(c not in runs_df.columns for c in need):
        return None

    R = runs_df.copy()
    R["year"] = R["date"].dt.year
    home = R[
        (R["is_outdoor"] == True)  # noqa: E712
        & (R["hr_ok"] == True)  # noqa: E712
        & R["ef_pct_vs_60d"].notna()
        & (R["morn_away"].fillna(0) == 0)
        & (~R["morn_ev_exclude"].fillna(False).astype(bool))
    ].sort_values("date").copy()
    if len(home) < 40:
        return None
    home["elev_per_mi"] = home["elev_m"].fillna(0) / np.maximum(home["miles"], 0.5)

    hm = home.dropna(subset=["ef_pct_vs_60d", "run_wx_temp_f", "run_wx_dew_f", "miles", "start_h", "days_since_run", "elev_per_mi"]).copy()
    if len(hm) < 40:
        return None

    # Adaptive thermal threshold based on available warm runs
    hot_thr = None
    for cand in (80, 75, 70):
        if int((hm["run_wx_temp_f"] >= cand).sum()) >= 12:
            hot_thr = cand
            break
    if hot_thr is None:
        return None

    bin_defs = [
        (0, 50, "<50\u00b0"),
        (50, 60, "55\u00b0"),
        (60, 70, "65\u00b0"),
        (70, 75, "72\u00b0"),
        (75, 80, "78\u00b0"),
        (80, 120, "80\u00b0+"),
    ]
    temp_bins: list[dict[str, Any]] = []
    for lo, hi, lbl in bin_defs:
        g = hm[(hm["run_wx_temp_f"] > lo) & (hm["run_wx_temp_f"] <= hi)]
        if len(g) < 4:
            continue
        em, elo, ehi = _boot_mean_ci(g["ef_pct_vs_60d"])
        pm, plo, phi = _boot_mean_ci(g["pace150_sec_vs_60d"]) if "pace150_sec_vs_60d" in g.columns else (None, None, None)
        temp_bins.append({
            "label": lbl,
            "range": f"{lo}-{hi}F",
            "n": int(len(g)),
            "ef_pct": em,
            "ef_ci": [elo, ehi],
            "p150_sec": pm,
            "p150_ci": [plo, phi],
        })
    if len(temp_bins) < 3:
        return None

    # Readiness check
    readiness_bins = []
    r_rho, r_p = None, None
    hr = home.dropna(subset=["morn_readiness"]).copy()
    if len(hr) >= 30:
        hr["r_bin"] = pd.cut(hr["morn_readiness"], bins=[0, 35, 60, 100], labels=["Low <35", "Med 35-60", "High 60+"])
        for lbl in ("Low <35", "Med 35-60", "High 60+"):
            g = hr[hr["r_bin"] == lbl]
            readiness_bins.append({
                "label": lbl,
                "n": int(len(g)),
                "ef_pct": _r(g["ef_pct_vs_60d"].mean(), 2) if len(g) else 0.0,
            })
        rho_val, p_val = stats.spearmanr(hr["morn_readiness"], hr["ef_pct_vs_60d"])
        r_rho, r_p = _r(rho_val, 3), _r(p_val, 3)

    hm["is_hot"] = (hm["run_wx_temp_f"] >= float(hot_thr)).astype(float)
    hm["is_morning"] = (hm["start_h"] < 9.5).astype(float)
    hm["is_rest3"] = (hm["days_since_run"] >= 3.0).astype(float)

    dy, ny = add_dummies(hm, "year", "y")
    names = ["temp_hot", "dew_f", "miles", "elev_per_mi", "morning", "rest3"] + ny
    X = np.column_stack([hm["is_hot"], hm["run_wx_dew_f"], hm["miles"], hm["elev_per_mi"], hm["is_morning"], hm["is_rest3"], dy])
    m = ols_hc3(X, hm["ef_pct_vs_60d"].values, names)

    hp = hm.dropna(subset=["pace150_sec_vs_60d"]).copy() if "pace150_sec_vs_60d" in hm.columns else hm.iloc[0:0]
    mp = None
    if len(hp) >= 30 and (hp["is_hot"] == 1).sum() >= 6:
        dyp, nyp = add_dummies(hp, "year", "y")
        mp = ols_hc3(
            np.column_stack([hp["is_hot"], hp["run_wx_dew_f"], hp["miles"], hp["elev_per_mi"], hp["is_morning"], hp["is_rest3"], dyp]),
            hp["pace150_sec_vs_60d"].values,
            ["temp_hot", "dew_f", "miles", "elev_per_mi", "morning", "rest3"] + nyp,
        )

    hot_ef_p = float(m["p"]["temp_hot"])
    hot_p150_p = float(mp["p"]["temp_hot"]) if mp else 1.0
    morn_p = float(m["p"]["morning"])
    rest_p = float(m["p"]["rest3"])
    if not (hot_ef_p < 0.05 or hot_p150_p < 0.05 or morn_p < 0.05 or rest_p < 0.05):
        return None

    tr, te = _half_split(hm)
    h1_hot, _, _ = _safe_ols_coef(tr, ["is_hot", "run_wx_dew_f", "miles", "elev_per_mi", "is_morning", "is_rest3"], "ef_pct_vs_60d", "is_hot")
    h2_hot, _, _ = _safe_ols_coef(te, ["is_hot", "run_wx_dew_f", "miles", "elev_per_mi", "is_morning", "is_rest3"], "ef_pct_vs_60d", "is_hot")

    hot_runs = hm[hm["is_hot"] == 1]
    hot_p150_raw = _r(hot_runs["pace150_sec_vs_60d"].mean(), 1) if ("pace150_sec_vs_60d" in hot_runs.columns and hot_runs["pace150_sec_vs_60d"].notna().sum() >= 5) else None
    hot_p150_adj = _r(mp["params"]["temp_hot"], 1) if mp else None

    factors = [
        {"label": "2+ rest days", "ef_pct": _r(m["params"]["rest3"], 2), "p": _r(rest_p, 4), "tone": "good"},
        {"label": "Before 9:30 AM", "ef_pct": _r(m["params"]["morning"], 2), "p": _r(morn_p, 4), "tone": "good"},
    ]
    if len(readiness_bins) == 3:
        factors.append({"label": "High vs Low Readiness", "ef_pct": _r((readiness_bins[2]["ef_pct"] or 0.0) - (readiness_bins[0]["ef_pct"] or 0.0), 2), "p": r_p, "tone": "muted"})
    factors.append({"label": f"{hot_thr}\u00b0F+ heat", "ef_pct": _r(m["params"]["temp_hot"], 2), "p": _r(hot_ef_p, 4), "tone": "bad"})

    is_lead = (len(hm) < 80) or (hot_ef_p >= 0.05 and hot_p150_p >= 0.05)

    metrics = {
        "hot_thr": hot_thr,
        "n_runs_total": int(len(home)),
        "n_model": int(len(hm)),
        "n_readiness": int(len(hr)),
        "readiness_rho": r_rho,
        "readiness_p": r_p,
        "hot_n": int(len(hot_runs)),
        "hot_ef": _r(m["params"]["temp_hot"], 2),
        "hot_ef_p": _r(hot_ef_p, 4),
        "hot_p150_raw": hot_p150_raw,
        "hot_p150_adj": hot_p150_adj,
        "hot_p150_p": _r(hot_p150_p, 4) if mp else None,
        "morning_n": int(hm["is_morning"].sum()),
        "morning_ef": _r(m["params"]["morning"], 2),
        "morning_p": _r(morn_p, 4),
        "rest3_n": int(hm["is_rest3"].sum()),
        "rest3_ef": _r(m["params"]["rest3"], 2),
        "rest3_p": _r(rest_p, 4),
        "h1_hot": _r(h1_hot, 2),
        "h2_hot": _r(h2_hot, 2),
    }

    stats_bullets = []
    if len(readiness_bins) == 3:
        stats_bullets.append(
            f"Garmin Training Readiness check (n={metrics['n_readiness']} reliable outdoor runs): "
            f"Low <35 ({readiness_bins[0]['n']}) {readiness_bins[0]['ef_pct']:+.2f}% EF, "
            f"Med 35\u201360 ({readiness_bins[1]['n']}) {readiness_bins[1]['ef_pct']:+.2f}%, "
            f"High 60+ ({readiness_bins[2]['n']}) {readiness_bins[2]['ef_pct']:+.2f}% "
            f"(Spearman rho={r_rho:+.3f}, p={_fmt_p(r_p)})."
        )
    pace_bit = f" and {hot_p150_raw:+.1f} sec/mi ({hot_p150_adj:+.1f} dew-adjusted)" if (hot_p150_raw is not None and hot_p150_adj is not None) else ""
    stats_bullets.append(
        f"Joint model controlling for 60-day fitness, distance, elevation/mile, dew point, and year (n={metrics['n_model']}): "
        f"{hot_thr}\u00b0F+ heat {metrics['hot_ef']:+.2f}% EF (p={_fmt_p(metrics['hot_ef_p'])}{pace_bit}, n={metrics['hot_n']}); "
        f"before 9:30 AM (n={metrics['morning_n']}) {metrics['morning_ef']:+.2f}% (p={_fmt_p(metrics['morning_p'])}); "
        f"2+ rest days (n={metrics['rest3_n']}) {metrics['rest3_ef']:+.2f}% (p={_fmt_p(metrics['rest3_p'])})."
    )
    if h1_hot is not None and h2_hot is not None:
        stats_bullets.append(f"Chronological half-split on {hot_thr}\u00b0F+ heat shift: {h1_hot:+.2f}% / {h2_hot:+.2f}%.")

    return {
        "id": "run_economy_cliff",
        "order": 7,
        "kicker": "Run performance",
        "badge": "Early lead" if is_lead else None,
        "chart_data": {"hot_thr": hot_thr, "temp_bins": temp_bins, "factors": factors, "readiness_bins": readiness_bins},
        "metrics": metrics,
        "stats_bullets": stats_bullets,
    }


# ------------------------------------------------------------------ Card 8: Evening-Before Sick Warning
def _collect_episode_onsets(df: pd.DataFrame, sick_labels_path: Path | None = None) -> list[tuple[str, int]]:
    date_to_idx = {d: i for i, d in enumerate(df["date"])}
    raw_dates: list[str] = []

    sl_path = Path(sick_labels_path) if sick_labels_path is not None else config.SICK_LABELS_PATH
    if sl_path.is_file():
        try:
            labels = json.loads(sl_path.read_text(encoding="utf-8"))
            for ep in (labels if isinstance(labels, list) else []):
                ds = ep.get("onset") or ep.get("start")
                if ds:
                    raw_dates.append(str(ds)[:10])
        except Exception:  # noqa: BLE001
            pass

    if config.EVENTS_PATH.is_file():
        try:
            evs = json.loads(config.EVENTS_PATH.read_text(encoding="utf-8"))
            for ep in (evs if isinstance(evs, list) else []):
                if ep.get("kind") == "illness" and ep.get("start"):
                    raw_dates.append(str(ep["start"])[:10])
        except Exception:  # noqa: BLE001
            pass

    if "ev_tags" in df.columns:
        tags = df["ev_tags"].fillna("").astype(str)
        in_ill_like = tags.str.contains("illness_like", regex=False).values
        for i, flag in enumerate(in_ill_like):
            if flag and (i == 0 or not in_ill_like[i - 1]):
                raw_dates.append(df.iloc[i]["date"].date().isoformat())

    # Deduplicate onsets within 7 days of an earlier onset
    dedup: list[tuple[str, int]] = []
    for ds in sorted(set(raw_dates)):
        ts = pd.Timestamp(ds)
        if ts not in date_to_idx:
            continue
        ei = date_to_idx[ts]
        if ei < 3:
            continue
        if dedup and (ei - dedup[-1][1]) < 7:
            continue
        dedup.append((ds, ei))
    return dedup


def _card_8_evening_sick_warning(df: pd.DataFrame, clean: pd.Series, sick_labels_path: Path | None = None) -> dict[str, Any] | None:
    if "day_stress_avg_g2dev" not in df.columns or "hrv_g2dev" not in df.columns:
        return None
    eps_all = _collect_episode_onsets(df, sick_labels_path=sick_labels_path)
    eps_eval = [
        (ds, ei) for ds, ei in eps_all
        if pd.notna(df.loc[ei - 1, "day_stress_avg_g2dev"])
    ]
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

    if d1_stress_diff < 4.0 or (not (p_str < 0.05 or auc_str >= 0.72)):
        return None

    bv_bb = df.loc[clean_far, "day_bb_low_g2dev"].dropna().values if "day_bb_low_g2dev" in df.columns else np.array([])
    ep_bb = np.array(
        [df.loc[ei - 1, "day_bb_low_g2dev"] for _, ei in eps_eval if "day_bb_low_g2dev" in df.columns and pd.notna(df.loc[ei - 1, "day_bb_low_g2dev"])],
        dtype=float,
    )
    if len(ep_bb) >= 3 and len(bv_bb) >= 30:
        d1_bb_diff = float(np.mean(ep_bb) - np.mean(bv_bb))
        _, p_bb = stats.ttest_ind(ep_bb, bv_bb, equal_var=False)
        auc_bb = roc_auc(np.r_[np.ones(len(ep_bb)), np.zeros(len(bv_bb))], -np.r_[ep_bb, bv_bb])
    else:
        d1_bb_diff, p_bb, auc_bb = None, None, None

    thr = 9 if d1_stress_diff >= 8.0 else 6
    flag = (df["day_stress_avg_g2dev"] >= thr) & (df["run_miles"].fillna(0) < 8.0)
    hits = sum(bool(flag.iloc[ei - 1]) for _, ei in eps_eval)
    fa_arr = flag.values & clean_far
    fa_runs = sum(fa_arr[i] and (i == 0 or not fa_arr[i - 1]) for i in range(len(fa_arr)))
    hit_pct = round(100.0 * hits / len(eps_eval), 0)
    fa_mo = round(fa_runs / max(mo_clean, 1e-6), 2)

    offsets = [-3, -2, -1, 0]
    episodes_out: list[dict[str, Any]] = []
    for ds, ei in eps_eval:
        pts = []
        for off in offsets:
            row = df.iloc[ei + off]
            pts.append({
                "offset": off,
                "label": "Sick AM" if off == 0 else ("Eve -1" if off == -1 else f"Day {off}"),
                "day_stress_dev": _r(row["day_stress_avg_g2dev"], 1),
                "hrv_dev": _r(row["hrv_g2dev"], 1),
            })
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

    is_lead = len(eps_eval) < 12 or p_str >= 0.01

    metrics = {
        "n_episodes": int(len(eps_eval)),
        "d1_stress_diff": _r(d1_stress_diff, 1),
        "d1_stress_p": _r(p_str, 4),
        "d1_stress_auc": _r(auc_str, 3),
        "d1_bb_diff": _r(d1_bb_diff, 1) if d1_bb_diff is not None else None,
        "d1_bb_p": _r(p_bb, 4) if p_bb is not None else None,
        "d1_bb_auc": _r(auc_bb, 3) if auc_bb is not None else None,
        "rule_thr": thr,
        "rule_hits": int(hits),
        "rule_n": int(len(eps_eval)),
        "rule_pct": hit_pct,
        "rule_fa": fa_mo,
    }

    bb_txt = (
        f" and Body Battery floor drops {metrics['d1_bb_diff']:+.1f} pts (p={_fmt_p(metrics['d1_bb_p'])}, AUC={metrics['d1_bb_auc']:.3f})"
        if metrics["d1_bb_diff"] is not None
        else ""
    )
    stats_bullets = [
        (
            f"{metrics['n_episodes']} evaluable episodes: on the evening before onset (Day -1), daytime stress averages "
            f"{metrics['d1_stress_diff']:+.1f} pts above baseline (p={_fmt_p(metrics['d1_stress_p'])}, AUC={metrics['d1_stress_auc']:.3f}){bb_txt}."
        ),
        (
            f"7 PM rule (daytime stress >= +{thr} above baseline, no 8+ mi run): catches {hits} of {len(eps_eval)} "
            f"episodes ({hit_pct:.0f}%) at {fa_mo:.2f} false alarms/month."
        ),
    ]

    return {
        "id": "evening_sick_warning",
        "order": 8,
        "kicker": "Early warning",
        "badge": "Early lead" if is_lead else None,
        "chart_data": {"mean_timeline": mean_timeline, "episodes": episodes_out, "n_episodes": len(eps_eval)},
        "metrics": metrics,
        "stats_bullets": stats_bullets,
    }


def compute_cards(
    cache_dir: Path | None = None,
    data_dir: Path | None = None,
    sick_labels_path: Path | None = None,
) -> dict[str, Any]:
    """Compute all supported deep insight cards from cached tables."""
    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    _ = data_dir  # retained for explicit caller signature

    df = pd.read_csv(cdir / "daily_full.csv", parse_dates=["date"], low_memory=False)
    df = df.sort_values("date").reset_index(drop=True)
    clean = df["clean_home"].fillna(False).astype(bool) if "clean_home" in df.columns else pd.Series(True, index=df.index)

    runs_path = cdir / "runs_full.csv"
    if runs_path.is_file() and runs_path.stat().st_size > 10:
        try:
            runs_df = pd.read_csv(runs_path, parse_dates=["date"], low_memory=False)
        except Exception:  # noqa: BLE001
            runs_df = pd.DataFrame()
    else:
        runs_df = pd.DataFrame()

    builders = (
        lambda: _card_1_weekend_bedtime(df, clean),
        lambda: _card_2_stressor_budget(df, clean),
        lambda: _card_3_prebed_forecaster(df, clean),
        lambda: _card_4_run_couch_wave(df, clean),
        lambda: _card_5_baseline_map(df, clean),
        lambda: _card_6_calendar_recovery(df, clean),
        lambda: _card_7_run_economy_cliff(runs_df),
        lambda: _card_8_evening_sick_warning(df, clean, sick_labels_path=sick_labels_path),
    )

    cards: list[dict[str, Any]] = []
    for fn in builders:
        try:
            card = fn()
        except Exception:  # noqa: BLE001  a failed card must never drop the others
            card = None
        if card is not None:
            cards.append(card)

    rel_n = 0
    if not runs_df.empty and all(c in runs_df.columns for c in ("is_outdoor", "hr_ok", "ef_pct_vs_60d", "morn_away", "morn_ev_exclude")):
        rel_outdoor = runs_df[
            (runs_df["is_outdoor"] == True)  # noqa: E712
            & (runs_df["hr_ok"] == True)  # noqa: E712
            & runs_df["ef_pct_vs_60d"].notna()
            & (runs_df["morn_away"].fillna(0) == 0)
            & (~runs_df["morn_ev_exclude"].fillna(False).astype(bool))
        ]
        rel_n = int(len(rel_outdoor))

    return _json_safe({
        "schema_version": 2,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "dataset_start": df["date"].min().date().isoformat() if len(df) else "",
        "dataset_end": df["date"].max().date().isoformat() if len(df) else "",
        "n_days": int(len(df)),
        "n_clean_home": int(clean.sum()),
        "n_hrv_nights": int((clean & df["hrv"].notna()).sum()) if "hrv" in df.columns else 0,
        "n_runs_outdoor_hr_ok": rel_n,
        "cards": cards,
    })


def export_cards(
    out_path: Path | None = None,
    cache_dir: Path | None = None,
    data_dir: Path | None = None,
    sick_labels_path: Path | None = None,
    rebuild_cache: bool = False,
) -> dict[str, Any]:
    """Rebuild cache if needed, compute gated cards, and write JSON under config.WORK."""
    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    ddir = Path(data_dir) if data_dir is not None else config.DATA
    ensure_cache(cache_dir=cdir, data_dir=ddir, force=rebuild_cache)
    payload = compute_cards(cache_dir=cdir, data_dir=ddir, sick_labels_path=sick_labels_path)
    dest = Path(out_path) if out_path is not None else _default_cards_path()
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.chmod(dest, 0o600)
    return payload

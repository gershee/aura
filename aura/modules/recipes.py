"""Module: best-night vs worst-night recipes.

On clean home nights, "best" = top quintile of sleep score, "worst" = bottom quintile (same for
overnight HRV as a second lens). For each candidate ingredient the night before / the day before
we compute best-vs-worst differences with block-bootstrap CIs and FDR, then turn the surviving
ingredients into a recipe, and check it: P(best night | recipe) vs the base rate, with n.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..findings import Finding, fmt_ci
from ..stats import bh_fdr, compare, confidence

INGREDIENTS = [   # col, label, unit, lag (0 = same night, 1 = the day/night before), decimals
    ("bed_h18", "bedtime (hours after 18:00)", "h", 0, 2),
    ("in_bed_h", "time in bed", "h", 0, 2),
    ("wake_h", "wake time", "h", 0, 2),
    ("day_steps", "steps the day before", "", 1, 0),
    ("run_miles", "miles run the day before", "mi", 1, 1),
    ("run_load", "training load the day before", "", 1, 0),
    ("day_stress_avg", "daytime stress the day before", "", 1, 1),
    ("day_bb_high", "Body Battery peak the day before", "", 1, 0),
    ("day_bb_low", "Body Battery low the day before", "", 1, 0),
    ("score", "previous night's score", "pts", 1, 1),
    ("in_bed_h", "previous night's time in bed", "h", 1, 2),
    ("awake_min", "previous night's awake minutes", "min", 1, 1),
    ("run_miles_7d", "7-day mileage", "mi", 1, 1),
    ("cal_late_social", "calendar evening out the day before (share)", "", 1, 2),
    ("run_evening", "evening run the day before (share)", "", 1, 2),
    ("nap_min", "nap minutes that day", "min", 1, 0),
]


def _clock(h18):
    h = (h18 + 18) % 24
    return f"{int(h):02d}:{int(round((h % 1) * 60)):02d}"


def _lens(df: pd.DataFrame, mask: pd.Series, target: str, label: str) -> tuple[list[Finding], dict]:
    y = df[target].where(mask)
    v = y.dropna()
    if len(v) < 60:
        return [], {}
    lo_q, hi_q = v.quantile(0.2), v.quantile(0.8)
    best = (y >= hi_q)
    worst = (y <= lo_q)
    sel = best | worst
    tests = []
    for col, lab, unit, lag, nd in INGREDIENTS:
        if col not in df:
            continue
        x = df[col].shift(lag) if lag else df[col]
        if lag:
            x = x.where(mask.shift(lag, fill_value=False))
        xx = x.where(sel)
        eff = compare(xx.values, best.where(sel).astype(float).values)   # best (exposed) vs worst (control)
        if eff is not None:
            tests.append((col, lab, unit, lag, nd, eff))
    qs = bh_fdr([t[5].p for t in tests])
    for t, q in zip(tests, qs):
        t[5].q = q
    sig = [t for t in tests if t[5].q is not None and t[5].q < 0.10 and t[5].ci_excludes_zero()]
    sig.sort(key=lambda t: -abs(t[5].g or 0))
    lines = []
    for col, lab, unit, lag, nd, e in sig:
        g = e.g if e.g is not None else float("nan")
        if col == "bed_h18":
            lines.append(f"bedtime {_clock(e.mean_exp)} on best nights vs {_clock(e.mean_ctl)} on worst (g={g:+.2f}, {fmt_ci(e.ci, 2, 'h')}, q={e.q:.2f})")
        elif col == "wake_h":
            lines.append(f"wake time {int(e.mean_exp):02d}:{int((e.mean_exp % 1) * 60):02d} vs {int(e.mean_ctl):02d}:{int((e.mean_ctl % 1) * 60):02d} (g={g:+.2f}, q={e.q:.2f})")
        elif col in ("cal_late_social", "run_evening"):
            lines.append(f"{lab} {100 * e.mean_exp:.0f}% vs {100 * e.mean_ctl:.0f}% (q={e.q:.2f})")
        else:
            lines.append(f"{lab} {e.mean_exp:,.{nd}f}{unit} vs {e.mean_ctl:,.{nd}f}{unit} (g={g:+.2f}, {fmt_ci(e.ci, nd, unit)}, q={e.q:.2f})")
    n_best, n_worst = int(best.sum()), int(worst.sum())
    fmt_thr = (lambda v: f"{v:+.0f}") if target.endswith("_dev") else (lambda v: f"{v:.0f}")
    head = (f"Your best nights ({label} {fmt_thr(hi_q)} or above, n={n_best}) vs worst ({label} {fmt_thr(lo_q)} or below, n={n_worst}) on clean home nights differ in: "
            + ("; ".join(lines) if lines else "nothing that survives FDR - the ingredients we can see do not separate them") + ".")
    if any(t[0] == "run_miles_7d" for t in sig):
        head += " (7-day mileage separates training blocks from non-running periods, i.e. regimes rather than single nights.)"
    # recipe check: compound condition from the top same-night controllables (bedtime, time in bed) + previous-day items
    recipe_bits, cond = [], pd.Series(True, index=df.index)
    for col, lab, unit, lag, nd, e in sig[:3]:
        if col in ("score", "awake_min") and lag == 1:
            continue   # previous night is not a lever
        x = df[col].shift(lag) if lag else df[col]
        thr = (e.mean_exp + e.mean_ctl) / 2
        if e.diff > 0:
            cond &= x >= thr
            recipe_bits.append(f"{lab} >= {(_clock(thr) if col == 'bed_h18' else f'{thr:,.{nd}f}{unit}')}")
        else:
            cond &= x <= thr
            recipe_bits.append(f"{lab} <= {(_clock(thr) if col == 'bed_h18' else f'{thr:,.{nd}f}{unit}')}")
    rec_txt = ""
    if recipe_bits:
        inr = mask & cond & y.notna()
        base = float((y[mask & y.notna()] >= hi_q).mean())
        p_in = float((y[inr] >= hi_q).mean()) if inr.sum() >= 8 else None
        p_worst_in = float((y[inr] <= lo_q).mean()) if inr.sum() >= 8 else None
        if p_in is not None:
            rec_txt = (f" Recipe check - nights with {' and '.join(recipe_bits)}: {100 * p_in:.0f}% were best-quintile nights "
                       f"(base rate 20%) and {100 * p_worst_in:.0f}% were worst-quintile (base 20%), n={int(inr.sum())}.")
    f = Finding(id=f"recipe_{target}", module="recipes", title=f"Best vs worst nights by {label}: the recipe",
                text=head + rec_txt, confidence=("high" if sig and min(e[5].n_exp for e in sig) >= 15 else "medium" if sig else "null"),
                direction="good" if sig else "neutral", actionable=bool(recipe_bits),
                details=[f"{'*' if (t[5].q is not None and t[5].q < 0.10 and t[5].ci_excludes_zero()) else ' '} {t[1]}: best {t[5].mean_exp:,.{t[4]}f} vs worst {t[5].mean_ctl:,.{t[4]}f} {t[2]}  g={(t[5].g if t[5].g is not None else float('nan')):+.2f} n={t[5].n_exp}/{t[5].n_ctl} q={(t[5].q if t[5].q is not None else float('nan')):.2f}"
                         for t in sorted(tests, key=lambda t: -abs(t[5].g or 0))],
                chart={"type": "recipe", "items": [(t[1], t[5].g, t[5].q) for t in tests if t[5].g is not None]},
                extra={"hi_q": float(hi_q), "lo_q": float(lo_q), "n_best": n_best, "n_worst": n_worst})
    return [f], {"sig": [(t[0], t[3]) for t in sig]}


def run(df: pd.DataFrame) -> tuple[list[Finding], dict]:
    mask = df["clean_home"].astype(bool)
    f1, c1 = _lens(df, mask, "score", "sleep score")
    f2, c2 = _lens(df, mask, "hrv_dev", "overnight HRV vs your own 5-week baseline (ms)")
    return f1 + f2, {"score": c1, "hrv": c2}

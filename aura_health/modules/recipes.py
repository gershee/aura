"""Module: best-night vs worst-night recipes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..findings import Finding, SkippedModule, fmt_ci
from ..schema import fmt_clock
from ..stats import bh_fdr, compare

INGREDIENTS = [
    ("bed_h18", "bedtime", "h", 0, 2),
    ("in_bed_h", "time in bed", "h", 0, 2),
    ("asleep_h", "asleep time", "h", 0, 2),
    ("wake_h", "wake time", "h", 0, 2),
    ("day_steps", "steps the day before", "", 1, 0),
    ("run_miles", "miles run the day before", "mi", 1, 1),
    ("run_load", "training load the day before", "", 1, 0),
    ("day_stress_avg", "daytime stress the day before", "", 1, 1),
    ("day_bb_low", "Body Battery low the day before", "", 1, 0),
    ("run_miles_7d", "7-day mileage", "mi", 1, 1),
    ("run_evening", "evening run the day before", "", 1, 2),
]


def _lens(df: pd.DataFrame, mask: pd.Series, target: str, label: str) -> tuple[list[Finding], dict]:
    if target not in df.columns:
        return [], {}
    y = pd.to_numeric(df[target], errors="coerce").where(mask)
    v = y.dropna()
    if len(v) < 50:
        return [], {}

    lo_q, hi_q = float(v.quantile(0.2)), float(v.quantile(0.8))
    best = y >= hi_q
    worst = y <= lo_q
    sel = best | worst
    tests = []
    for col, lab, unit, lag, nd in INGREDIENTS:
        if col not in df.columns or col == target:
            continue
        x = pd.to_numeric(df[col], errors="coerce").shift(lag) if lag else pd.to_numeric(df[col], errors="coerce")
        if lag:
            x = x.where(mask.shift(lag, fill_value=False))
        xx = x.where(sel)
        eff = compare(xx.to_numpy(dtype=float), best.where(sel).astype(float).to_numpy(dtype=float))
        if eff is not None:
            tests.append((col, lab, unit, lag, nd, eff))

    if not tests:
        return [], {}

    qs = bh_fdr([t[5].p for t in tests])
    for t, q in zip(tests, qs):
        t[5].q = q

    sig = sorted([t for t in tests if t[5].q is not None and t[5].q < 0.10 and t[5].ci_excludes_zero()], key=lambda t: -abs(t[5].g or 0))
    lines = []
    for col, lab, unit, _lag, nd, e in sig:
        g = e.g if e.g is not None else float("nan")
        if col == "bed_h18":
            lines.append(f"bedtime {fmt_clock(e.mean_exp)} on best nights vs {fmt_clock(e.mean_ctl)} on worst (g={g:+.2f}, {fmt_ci(e.ci, 2, 'h')}, q={e.q:.2f})")
        elif col == "run_evening":
            lines.append(f"{lab} {100 * e.mean_exp:.0f}% vs {100 * e.mean_ctl:.0f}% (q={e.q:.2f})")
        else:
            lines.append(f"{lab} {e.mean_exp:,.{nd}f}{unit} vs {e.mean_ctl:,.{nd}f}{unit} (g={g:+.2f}, {fmt_ci(e.ci, nd, unit)}, q={e.q:.2f})")

    n_best, n_worst = int(best.sum()), int(worst.sum())
    fmt_thr = (lambda val: f"{val:+.1f}") if target.endswith("_dev") else (lambda val: f"{val:.1f}")
    head = (
        f"Your best nights ({label} {fmt_thr(hi_q)}+, n={n_best}) vs worst ({fmt_thr(lo_q)} or below, n={n_worst}) "
        f"on clean home nights differ in: "
        + ("; ".join(lines) if lines else "nothing surviving FDR — measured factors do not strongly separate them")
        + "."
    )

    recipe_bits, cond = [], pd.Series(True, index=df.index)
    for col, lab, unit, lag, nd, e in sig[:3]:
        x = pd.to_numeric(df[col], errors="coerce").shift(lag) if lag else pd.to_numeric(df[col], errors="coerce")
        thr = (e.mean_exp + e.mean_ctl) / 2.0
        if e.diff > 0:
            cond &= x >= thr
            recipe_bits.append(f"{lab} >= {(fmt_clock(thr) if col == 'bed_h18' else f'{thr:,.{nd}f}{unit}')}")
        else:
            cond &= x <= thr
            recipe_bits.append(f"{lab} <= {(fmt_clock(thr) if col == 'bed_h18' else f'{thr:,.{nd}f}{unit}')}")

    rec_txt = ""
    if recipe_bits:
        inr = mask & cond & y.notna()
        if inr.sum() >= 8:
            p_in = float((y[inr] >= hi_q).mean())
            p_worst = float((y[inr] <= lo_q).mean())
            rec_txt = (
                f" Recipe check — nights matching {' and '.join(recipe_bits)}: {100 * p_in:.0f}% were best-quintile "
                f"(base rate 20%) and {100 * p_worst:.0f}% were worst-quintile (n={int(inr.sum())})."
            )

    conf = "high" if (sig and min(t[5].n_exp for t in sig) >= 15) else ("medium" if sig else "null")
    f = Finding(
        id=f"recipe_{target}",
        module="recipes",
        title=f"Best vs worst nights by {label}",
        text=head + rec_txt,
        confidence=conf,
        direction="good" if sig else "neutral",
        actionable=bool(recipe_bits),
        details=[
            f"{'*' if (t[5].q is not None and t[5].q < 0.10 and t[5].ci_excludes_zero()) else ' '} "
            f"{t[1]}: best {t[5].mean_exp:,.{t[4]}f} vs worst {t[5].mean_ctl:,.{t[4]}f} {t[2]}"
            for t in sorted(tests, key=lambda t: -abs(t[5].g or 0))
        ],
    )
    return [f], {"sig": [(t[0], t[3]) for t in sig]}


def run(df: pd.DataFrame) -> tuple[list[Finding], dict]:
    if df is None or df.empty:
        return [], {"skipped": SkippedModule("recipes", "Best vs worst nights", "No data available.", ["sleep", "hrv"])}

    mask = df["clean_home"].astype(bool)
    findings: list[Finding] = []
    meta: dict = {}

    if "score" in df.columns and df["score"].where(mask).notna().sum() >= 50:
        f1, c1 = _lens(df, mask, "score", "sleep score")
        findings.extend(f1)
        meta["score"] = c1
    elif "asleep_h" in df.columns and df["asleep_h"].where(mask).notna().sum() >= 50:
        f1, c1 = _lens(df, mask, "asleep_h", "time asleep (h)")
        findings.extend(f1)
        meta["asleep_h"] = c1

    if "hrv_dev" in df.columns and df["hrv_dev"].where(mask).notna().sum() >= 50:
        f2, c2 = _lens(df, mask, "hrv_dev", "overnight HRV vs 5-week baseline (ms)")
        findings.extend(f2)
        meta["hrv"] = c2

    if not findings:
        return [], {
            "skipped": SkippedModule(
                "recipes",
                "Best vs worst nights",
                "Needs at least 50 clean home nights with sleep score/duration or HRV data.",
                ["sleep or hrv"],
            )
        }
    return findings, meta

"""Module: generic .ics calendar load vs daytime stress and next-night recovery."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..findings import Finding, fmt_ci, fmt_q
from ..stats import Effect, bh_fdr, compare, confidence

CAVEAT = "Calendar data only reflects events recorded on your .ics feed."

DAY_OUTCOMES: list[tuple[str, str, str, str, bool, int]] = [
    ("_day_stress_dev", "day_stress_avg", "daytime stress", " pts", False, 1),
    ("_day_bb_low_dev", "day_bb_low", "daytime Body Battery low", " pts", True, 1),
]

NIGHT_OUTCOMES: list[tuple[str, str, str, str, bool, int]] = [
    ("sleep_stress_dev", "sleep_stress", "sleep stress", "", False, 1),
    ("hrv_dev", "hrv", "overnight HRV", " ms", True, 1),
    ("rhr_dev", "rhr", "resting HR", " bpm", False, 1),
    ("score_dev", "score", "sleep score", " pts", True, 1),
]


def _trailing_dev(s: pd.Series, window: int = 28, min_periods: int = 10) -> pd.Series:
    base = s.shift(1).rolling(window, min_periods=min_periods).median()
    return s - base


def run(df: pd.DataFrame, cal_days: pd.DataFrame | None = None) -> tuple[list[Finding], dict[str, Any]]:
    """Run generic calendar-load recovery checks when .ics calendar columns are available."""
    if df is None or df.empty:
        return [], {}

    d = df.sort_values("date").reset_index(drop=True).copy()
    d["date"] = pd.to_datetime(d["date"])

    if cal_days is not None and not cal_days.empty and "date" in cal_days.columns:
        cal = cal_days.copy()
        cal["date"] = pd.to_datetime(cal["date"])
        cal_cols = [c for c in cal.columns if c != "date"]
        d = d.drop(columns=[c for c in cal_cols if c in d.columns])
        d = d.merge(cal, on="date", how="left")

    if "cal_n" not in d.columns or pd.to_numeric(d["cal_n"], errors="coerce").fillna(0).gt(0).sum() < 15:
        return [], {}
    if "clean_home" not in d.columns:
        return [], {}

    if "day_stress_avg" in d.columns:
        d["_day_stress_dev"] = _trailing_dev(pd.to_numeric(d["day_stress_avg"], errors="coerce"))
    if "day_bb_low" in d.columns:
        d["_day_bb_low_dev"] = _trailing_dev(pd.to_numeric(d["day_bb_low"], errors="coerce"))

    mask = d["clean_home"].fillna(False).astype(bool)
    has_cal = d["cal_n"].notna()
    busy_pool = d.loc[has_cal & (pd.to_numeric(d["cal_n"], errors="coerce") >= 1), "cal_busy_h"].dropna() if "cal_busy_h" in d.columns else pd.Series(dtype=float)
    busy_q75 = float(busy_pool.quantile(0.75)) if len(busy_pool) >= 10 else 3.0

    def _bin(cond: pd.Series) -> pd.Series:
        return cond.astype(float).where(has_cal)

    exposures: list[tuple[str, str, pd.Series, tuple[int, ...]]] = []
    if "cal_busy_h" in d.columns:
        exposures.append(("busy_day", f"a busy calendar day (>= {busy_q75:.1f} h)", _bin(pd.to_numeric(d["cal_busy_h"], errors="coerce") >= busy_q75), (0, 1)))
    if "cal_late" in d.columns:
        exposures.append(("late", "a late calendar event (8 PM+)", _bin(d["cal_late"] == 1), (0, 1)))
    for cname, clabel in (("social", "a social calendar day"), ("work", "a work calendar day"), ("build", "a build/project day")):
        col = f"cal_{cname}"
        if col in d.columns:
            exposures.append((cname, clabel, _bin(d[col] == 1), (0, 1)))

    if not exposures:
        return [], {}

    tests: list[tuple[str, str, str, str, bool, int, int, Effect]] = []
    for ename, elabel, eser, lags in exposures:
        for lag in lags:
            outcomes = DAY_OUTCOMES if lag == 0 else NIGHT_OUTCOMES
            x = eser.shift(lag) if lag > 0 else eser
            ok = (mask & mask.shift(lag, fill_value=False)) if lag > 0 else mask
            xe = x.where(ok)
            for dev_col, _raw_col, olabel, unit, good_hi, nd in outcomes:
                if dev_col not in d.columns:
                    continue
                y = pd.to_numeric(d[dev_col], errors="coerce").where(ok)
                eff = compare(y.values, xe.values)
                if eff is not None:
                    tests.append((ename, elabel, olabel, unit, good_hi, nd, lag, eff))

    if not tests:
        return [], {}

    qs = bh_fdr([t[7].p for t in tests])
    for t, q in zip(tests, qs):
        t[7].q = q

    findings: list[Finding] = []
    for ename, elabel, _, _ in exposures:
        rows = [t for t in tests if t[0] == ename]
        if not rows:
            continue
        sig = [t for t in rows if t[7].q is not None and t[7].q < 0.10 and t[7].ci_excludes_zero() and confidence(t[7]) != "null"]
        pick = max(sig or rows, key=lambda t: abs(t[7].g or 0.0))
        _, _, olabel, unit, good_hi, nd, lag, eff = pick
        when = "that day" if lag == 0 else "that night"
        if sig:
            conf = confidence(eff)
            findings.append(
                Finding(
                    id=f"cal_{ename}",
                    module="calendar_load",
                    title=f"{elabel[0].upper() + elabel[1:]} -> {olabel} {when}",
                    text=(
                        f"On {elabel}, your {olabel} {when} shifts {eff.diff:+.{nd}f}{unit} "
                        f"({fmt_ci(eff.ci, nd, unit)}, n={eff.n_exp} vs {eff.n_ctl}, {fmt_q(eff.q)}). {CAVEAT}"
                    ),
                    confidence=conf,
                    effect=eff,
                    n_text=f"n={eff.n_exp} vs {eff.n_ctl} clean days",
                    q=eff.q,
                    direction="good" if ((eff.diff > 0) == good_hi) else "bad",
                )
            )
        else:
            findings.append(
                Finding(
                    id=f"cal_{ename}",
                    module="calendar_load",
                    title=f"{elabel[0].upper() + elabel[1:]}: no reliable effect",
                    text=f"Looked, found nothing: {elabel} shows no reliable effect on stress or recovery ({fmt_q(eff.q)}). {CAVEAT}",
                    confidence="null",
                    effect=eff,
                    q=eff.q,
                )
            )

    return findings, {"n_tests": len(tests)}

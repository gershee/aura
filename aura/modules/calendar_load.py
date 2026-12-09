"""Module: calendar_load — Does my calendar show up in my body?

Tests daytime (same day D) and sleep/recovery (night ending D+1) deviations against
calendar-load exposures over the HRV era (derived from the first non-null HRV date),
on clean_home rows only, with block-bootstrap CIs and module-wide BH FDR.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..findings import Finding, fmt_ci, fmt_q
from ..stats import Effect, bh_fdr, compare, confidence

CAVEAT = "Caveat: a calendar only reflects events that were recorded on it."

# (dev_col, raw_col, label, unit, good_when_higher, decimals)
DAY_OUTCOMES: list[tuple[str, str, str, str, bool, int]] = [
    ("_day_stress_dev", "day_stress_avg", "daytime stress", " pts", False, 1),
    ("_day_bb_low_dev", "day_bb_low", "daytime Body Battery low", " pts", True, 1),
]

NIGHT_OUTCOMES: list[tuple[str, str, str, str, bool, int]] = [
    ("sleep_stress_dev", "sleep_stress", "sleep stress", "", False, 1),
    ("hrv_dev", "hrv", "overnight HRV", " ms", True, 1),
    ("rhr_dev", "rhr", "resting HR", " bpm", False, 1),
    ("score_dev", "score", "sleep score", " pts", True, 1),
    ("bb_change_dev", "bb_change", "Body Battery recharge", " pts", True, 1),
    ("in_bed_h_dev", "in_bed_h", "time in bed", " h", True, 2),
    ("_bed_shift_min", "bed_h18", "bedtime shift", " min", False, 0),
]

WHEN = {
    0: "that day",
    1: "that night",
    2: "two nights later",
    3: "three nights later",
}


@dataclass
class _TestRow:
    exposure: str
    outcome: str
    label: str
    unit: str
    good_hi: bool
    nd: int
    lag: int
    eff: Effect
    raw_exp: float
    raw_ctl: float


def _bed_h18_to_clock(h18: float) -> str:
    if np.isnan(h18):
        return "n/a"
    total_min = int(round(((18.0 + h18) % 24.0) * 60.0)) % (24 * 60)
    return f"{total_min // 60:02d}:{total_min % 60:02d}"


def _trailing_dev(s: pd.Series, window: int = 28, min_periods: int = 10) -> pd.Series:
    """Deviation from trailing 28-day median (excluding the current row)."""
    base = s.shift(1).rolling(window, min_periods=min_periods).median()
    return s - base


def _format_raw_pair(outcome: str, r_exp: float, r_ctl: float, unit: str, nd: int) -> str:
    if outcome == "_bed_shift_min":
        return f"bedtime {_bed_h18_to_clock(r_exp)} vs {_bed_h18_to_clock(r_ctl)}"
    if np.isnan(r_exp) or np.isnan(r_ctl):
        return "raw n/a"
    return f"{r_exp:.{nd}f} vs {r_ctl:.{nd}f}{unit}"


def _build_weekly(cal_days: pd.DataFrame, max_date: pd.Timestamp) -> list[dict[str, Any]]:
    sub = cal_days[cal_days["date"] <= max_date].copy()
    if sub.empty:
        return []
    sub["week_dt"] = sub["date"] - pd.to_timedelta(sub["date"].dt.day_of_week, unit="D")
    g = (
        sub.groupby("week_dt", sort=True)
        .agg(
            events=("cal_n", "sum"),
            busy_h=("cal_busy_h", "sum"),
            evenings=("cal_evening", "sum"),
        )
        .tail(26)
    )
    return [
        {
            "week": idx.strftime("%Y-%m-%d"),
            "events": int(r["events"]),
            "busy_h": round(float(r["busy_h"]), 2),
            "evenings": int(r["evenings"]),
        }
        for idx, r in g.iterrows()
    ]


def _lately_finding(cal_days: pd.DataFrame, max_date: pd.Timestamp) -> Finding | None:
    base_start = max_date - pd.Timedelta(days=365)
    sub = cal_days[(cal_days["date"] >= base_start) & (cal_days["date"] <= max_date)]
    if len(sub) < 28:
        return None
    recent_start = max_date - pd.Timedelta(days=27)
    rec = sub[sub["date"] >= recent_start]
    if rec.empty:
        return None

    rec_weeks = len(rec) / 7.0
    base_weeks = len(sub) / 7.0

    def _rate(frame: pd.DataFrame, col: str, weeks: float) -> float:
        return float(frame[col].sum()) / weeks if weeks > 0 else 0.0

    metrics = [
        ("counted events/wk", "cal_n", 1),
        ("evening events/wk", "cal_evening", 1),
        ("busy hours/wk", "cal_busy_h", 1),
        ("early starts/wk", "cal_early", 1),
    ]
    parts = []
    details = []
    for label, col, nd in metrics:
        rv = _rate(rec, col, rec_weeks)
        bv = _rate(sub, col, base_weeks)
        diff = rv - bv
        parts.append(f"{label}: {rv:.{nd}f} vs {bv:.{nd}f}")
        details.append(f"{label}: last 4 wks {rv:.{nd}f} vs 12-mo avg {bv:.{nd}f} ({diff:+.{nd}f})")

    ev_r, ev_b = _rate(rec, "cal_n", rec_weeks), _rate(sub, "cal_n", base_weeks)
    bh_r, bh_b = _rate(rec, "cal_busy_h", rec_weeks), _rate(sub, "cal_busy_h", base_weeks)
    eve_r, eve_b = _rate(rec, "cal_evening", rec_weeks), _rate(sub, "cal_evening", base_weeks)
    ear_r, ear_b = _rate(rec, "cal_early", rec_weeks), _rate(sub, "cal_early", base_weeks)

    txt = (
        f"Over the last 4 weeks ({recent_start.strftime('%b %d')} - {max_date.strftime('%b %d')}), "
        f"your calendar averaged {ev_r:.1f} events/week (vs {ev_b:.1f} over the last 12 months), "
        f"{bh_r:.1f} busy hours/week (vs {bh_b:.1f}), {eve_r:.1f} evening events/week (vs {eve_b:.1f}), "
        f"and {ear_r:.1f} early starts/week (vs {ear_b:.1f}). {CAVEAT}"
    )
    return Finding(
        id="cal_lately",
        module="calendar_load",
        title="Your calendar load lately",
        text=txt,
        confidence="info",
        n_text=f"last 28 days vs {len(sub)} days in last 12 months",
        direction="neutral",
        actionable=False,
        details=details,
        extra={"recent_weeks": round(rec_weeks, 2), "base_weeks": round(base_weeks, 2)},
    )


def run(df: pd.DataFrame, cal_days: pd.DataFrame | None = None) -> tuple[list[Finding], dict[str, Any]]:
    if df is None or df.empty or cal_days is None or cal_days.empty:
        return [], {"error": "missing daily dataframe or calendar_days"}

    d = df.sort_values("date").reset_index(drop=True).copy()
    cal = cal_days.copy()
    cal["date"] = pd.to_datetime(cal["date"])

    # Compute trailing 28-day deviations on full history before slicing to HRV era
    if "day_stress_avg" in d:
        d["_day_stress_dev"] = _trailing_dev(pd.to_numeric(d["day_stress_avg"], errors="coerce"))
    if "day_bb_low" in d:
        d["_day_bb_low_dev"] = _trailing_dev(pd.to_numeric(d["day_bb_low"], errors="coerce"))
    if "bed_h18" in d:
        d["_bed_shift_min"] = _trailing_dev(pd.to_numeric(d["bed_h18"], errors="coerce")) * 60.0

    # Merge calendar features (drop any colliding cal_* columns from df if present)
    cal_feature_cols = [c for c in cal.columns if c != "date"]
    d = d.drop(columns=[c for c in cal_feature_cols if c in d.columns])
    d = d.merge(cal, on="date", how="left")

    # Slice to HRV era (derived from first non-null hrv date in data)
    hrv_dates = d.loc[d["hrv"].notna(), "date"] if "hrv" in d.columns else pd.Series(dtype="datetime64[ns]")
    hrv_start = hrv_dates.min() if len(hrv_dates) else d["date"].min()
    d = d[d["date"] >= hrv_start].reset_index(drop=True)
    if d.empty or "clean_home" not in d:
        return [], {"error": "no HRV-era rows or missing clean_home"}

    mask = d["clean_home"].fillna(False).astype(bool)
    has_cal = d["cal_n"].notna()

    # Busy-day threshold: 75th percentile of cal_busy_h among HRV-era days with cal_n >= 1
    busy_pool = d.loc[has_cal & (d["cal_n"] >= 1), "cal_busy_h"].dropna()
    busy_q75 = float(busy_pool.quantile(0.75)) if len(busy_pool) >= 10 else 3.0

    def _bin(cond: pd.Series, valid: pd.Series | None = None) -> pd.Series:
        s = cond.astype(float)
        if valid is not None:
            s = s.where(valid)
        return s

    exposures: list[tuple[str, str, pd.Series, tuple[int, ...]]] = [
        ("busy_day", f"a busy calendar day (>= {busy_q75:.1f} busy h, top quarter)", _bin(d["cal_busy_h"] >= busy_q75, has_cal), (0, 1)),
        ("three_plus", "a 3+ event day", _bin(d["cal_n"] >= 3, has_cal), (0, 1)),
        ("early_start", "an early calendar start (< 09:30)", _bin(d["cal_early"] == 1, has_cal), (0, 1)),
        ("evening", "a calendar evening event (18:00+)", _bin(d["cal_evening"] == 1, has_cal), (0, 1)),
        ("late", "a late calendar event (>= 20:00)", _bin(d["cal_late"] == 1, has_cal), (0, 1)),
    ]
    class_labels = [
        ("social", "a social calendar day"),
        ("work", "a work calendar day"),
        ("build", "a build / side-project day"),
        ("travel", "a travel calendar day"),
        ("exercise", "an exercise calendar day"),
    ]
    for cname, clabel in class_labels:
        col = f"cal_{cname}"
        if col in d.columns:
            exposures.append((cname, clabel, _bin(d[col] == 1, has_cal), (0, 1)))
    exposures.append(("weekend", "a weekend day (Sat/Sun)", _bin(d["date"].dt.day_of_week >= 5), (0, 1)))

    tests: list[_TestRow] = []
    for ename, _elabel, eser, lags in exposures:
        for lag in lags:
            outcomes = DAY_OUTCOMES if lag == 0 else NIGHT_OUTCOMES
            # Shift exposure by +lag so exposure on day D aligns with outcome row D+lag
            x = eser.shift(lag) if lag > 0 else eser
            ok = (mask & mask.shift(lag, fill_value=False)) if lag > 0 else mask
            xe = x.where(ok)
            for dev_col, raw_col, olabel, unit, good_hi, nd in outcomes:
                if dev_col not in d or raw_col not in d:
                    continue
                y = pd.to_numeric(d[dev_col], errors="coerce").where(ok)
                eff = compare(y.values, xe.values)
                if eff is None:
                    continue
                raw = pd.to_numeric(d[raw_col], errors="coerce").where(ok)
                r_exp = float(raw[xe == 1].mean()) if (xe == 1).any() else float("nan")
                r_ctl = float(raw[xe == 0].mean()) if (xe == 0).any() else float("nan")
                out_key = raw_col if dev_col.startswith("_") else dev_col
                if dev_col == "_bed_shift_min":
                    out_key = "bed_shift_min"
                tests.append(
                    _TestRow(
                        exposure=ename,
                        outcome=out_key,
                        label=olabel,
                        unit=unit,
                        good_hi=good_hi,
                        nd=nd,
                        lag=lag,
                        eff=eff,
                        raw_exp=r_exp,
                        raw_ctl=r_ctl,
                    )
                )

    # Module-wide Benjamini-Hochberg FDR
    qs = bh_fdr([t.eff.p for t in tests])
    for t, q in zip(tests, qs):
        t.eff.q = q

    findings: list[Finding] = []
    for ename, elabel, eser, _lags in exposures:
        rows = [t for t in tests if t.exposure == ename]
        if not rows:
            n_avail = int((eser.where(mask) == 1).sum())
            findings.append(
                Finding(
                    id=f"cal_{ename}",
                    module="calendar_load",
                    title=f"{elabel[0].upper() + elabel[1:]}: too few clean home days",
                    text=(
                        f"Looked, found nothing: only {n_avail} clean home day(s) matched {elabel} "
                        f"in the HRV record (need at least 3 to test). {CAVEAT}"
                    ),
                    confidence="null",
                    n_text=f"n={n_avail} clean home days",
                    direction="neutral",
                    actionable=True,
                )
            )
            continue

        sig = [
            t for t in rows
            if t.eff.q is not None and t.eff.q < 0.10 and t.eff.ci_excludes_zero() and confidence(t.eff) != "null"
        ]
        pick = max(sig or rows, key=lambda t: abs(t.eff.g or 0.0))
        eff = pick.eff
        when = WHEN[pick.lag]
        n_text = f"n={eff.n_exp} vs {eff.n_ctl} clean home days"
        raw_txt = _format_raw_pair(
            "_bed_shift_min" if pick.outcome == "bed_shift_min" else pick.outcome,
            pick.raw_exp,
            pick.raw_ctl,
            pick.unit,
            pick.nd,
        )

        if sig:
            conf = confidence(eff)
            good = (eff.diff > 0) == pick.good_hi
            if pick.outcome == "bed_shift_min":
                dir_word = "later" if eff.diff > 0 else "earlier"
                delta_phrase = f"{abs(eff.diff):.0f} min {dir_word}"
            else:
                dir_word = "higher" if eff.diff > 0 else "lower"
                delta_phrase = f"{abs(eff.diff):.{pick.nd}f}{pick.unit} {dir_word} ({eff.diff:+.{pick.nd}f}{pick.unit})"
            txt = (
                f"On {elabel}, your {pick.label} {when} is {delta_phrase} than on other days "
                f"relative to your own baseline (raw averages {raw_txt}). "
                f"{n_text}; {fmt_ci(eff.ci, pick.nd, pick.unit)}; {fmt_q(eff.q)}. {CAVEAT}"
            )
            title = f"{elabel[0].upper() + elabel[1:]} -> {pick.label} {when}"
            direction = "good" if good else "bad"
        else:
            conf = "null"
            n_min = min(eff.n_exp, eff.n_ctl)
            small_note = " (too few exposed days for a reliable call)" if n_min < 5 else ""
            txt = (
                f"Looked, found nothing: no reliable effect of {elabel} on daytime stress or sleep/recovery "
                f"once slow trends are removed{small_note} (largest: {pick.label} {when} {eff.diff:+.{pick.nd}f}{pick.unit}, "
                f"raw {raw_txt}, {fmt_ci(eff.ci, pick.nd, pick.unit)}, {n_text}, {fmt_q(eff.q)}). {CAVEAT}"
            )
            title = f"{elabel[0].upper() + elabel[1:]}: no reliable effect"
            direction = "neutral"

        details: list[str] = []
        for t in sorted(rows, key=lambda r: (r.lag, r.outcome)):
            e = t.eff
            flag = "*" if (e.q is not None and e.q < 0.10 and e.ci_excludes_zero() and confidence(e) != "null") else " "
            rt = _format_raw_pair(
                "_bed_shift_min" if t.outcome == "bed_shift_min" else t.outcome,
                t.raw_exp,
                t.raw_ctl,
                t.unit,
                t.nd,
            )
            details.append(
                f"{flag} lag {t.lag} ({WHEN[t.lag]}): {t.label} {e.diff:+.{t.nd}f}{t.unit} "
                f"[{e.ci[0]:+.{t.nd}f}, {e.ci[1]:+.{t.nd}f}] raw {rt} n={e.n_exp}/{e.n_ctl} {fmt_q(e.q)}"
            )

        findings.append(
            Finding(
                id=f"cal_{ename}",
                module="calendar_load",
                title=title,
                text=txt,
                confidence=conf,
                effect=eff,
                n_text=n_text,
                q=eff.q,
                direction=direction,
                actionable=True,
                details=details,
                extra={"exposure": ename, "outcome": pick.outcome, "lag": pick.lag},
            )
        )

    max_date = pd.Timestamp(d["date"].max())
    lately = _lately_finding(cal, max_date)
    if lately is not None:
        findings.append(lately)

    table = [
        {
            "exposure": t.exposure,
            "outcome": t.outcome,
            "lag": t.lag,
            "diff": round(float(t.eff.diff), 4),
            "ci": [round(float(t.eff.ci[0]), 4), round(float(t.eff.ci[1]), 4)],
            "n_exp": int(t.eff.n_exp),
            "n_ctl": int(t.eff.n_ctl),
            "q": round(float(t.eff.q), 4) if t.eff.q is not None else None,
            "unit": t.unit.strip(),
        }
        for t in tests
    ]

    ctx: dict[str, Any] = {
        "table": table,
        "weekly": _build_weekly(cal, max_date),
        "charts": {},
    }
    return findings, ctx

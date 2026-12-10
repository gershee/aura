"""Aura v3 — self-contained, phone-first HTML report + FINDINGS markdown.

Editorial, calm, high-contrast design supporting light and dark mode via CSS variables
and `prefers-color-scheme`. Zero external fonts, CDNs, or JS libraries. All health data
stays strictly local.
"""
from __future__ import annotations

import datetime as dt
import html
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config, deep_insights
from .findings import Finding
from . import report_training as _rt

EN_DASH = "\u2013"

NEW_MODULES = ("calendar_load", "weather", "travel", "rhythm", "recovery", "fitness")
EXISTING_MODULES = ("lagged", "thresholds", "recipes", "anomaly", "regimes", "runfit", "sleeparch")
DEEPER_MODULES = ("lagged", "thresholds", "recipes", "regimes", "runfit", "sleeparch")

MODULE_LABELS = {
    "calendar_load": "Calendar",
    "weather": "Weather",
    "travel": "Travel",
    "rhythm": "Weekly rhythm",
    "recovery": "Recovery",
    "fitness": "Fitness",
    "lagged": "Delayed effects",
    "thresholds": "Personal thresholds",
    "recipes": "Best vs worst nights",
    "anomaly": "Health watch",
    "regimes": "Long-term regimes",
    "runfit": "Running (detail)",
    "sleeparch": "Sleep architecture",
}

MODULE_NOTES = {
    "lagged": "Exposure on day D tested against nights D+1..D+3 on clean home windows, baseline-adjusted against your 5-week median.",
    "thresholds": "One-breakpoint fits; a threshold is only claimed when the bend beats a straight line (BIC).",
    "recipes": "Top-quintile vs bottom-quintile clean home nights across daytime and bedtime factors.",
    "regimes": "Binary-segmentation changepoints on 7-day medians across your full history.",
    "runfit": "Detailed running mileage, optical HR reliability, aerobic efficiency, and durability.",
    "sleeparch": "Sleep staging, night-time awakenings by hour, weekday and seasonal patterns.",
}

_NAN_RE = re.compile(r"(?<![A-Za-z])[+-]?nan(?![A-Za-z])", re.IGNORECASE)
_NONE_RE = re.compile(r"(?<![A-Za-z])(?:None|NaT)(?![A-Za-z])")
_PATH_RE = re.compile(r"(?:/(?:Users|home)/\S+|[A-Za-z]:\\\S+)")


# ------------------------------------------------------------------ safe formatting
def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, (bool, np.bool_)):
        return False
    if isinstance(v, (float, np.floating)):
        return math.isnan(float(v)) or math.isinf(float(v))
    if isinstance(v, (int, np.integer)):
        return False
    if isinstance(v, str):
        return v.strip().lower() in ("", "nan", "none", "nat")
    try:
        res = pd.isna(v)
        if isinstance(res, (bool, np.bool_)):
            return bool(res)
    except Exception:
        pass
    return False


def _clean_text(s: Any) -> str:
    if _is_missing(s):
        return ""
    txt = str(s)
    txt = _NAN_RE.sub(EN_DASH, txt)
    txt = _NONE_RE.sub(EN_DASH, txt)
    return txt


def _humanize_visible(s: Any) -> str:
    txt = _clean_text(s)
    if not txt:
        return ""
    txt = _PATH_RE.sub("", txt)
    txt = re.sub(r"\bhr_ok\b", "reliable-HR", txt)
    txt = re.sub(r"\billness_like\b", "illness-like", txt)
    txt = re.sub(r"\baftermath\b", "post-event recovery", txt)
    txt = txt.replace("->", "\u2192").replace(">=", "\u2265").replace("<=", "\u2264")
    return " ".join(txt.split())


def esc(s: Any) -> str:
    return html.escape(_clean_text(s), quote=True)


def esc_vis(s: Any) -> str:
    return html.escape(_humanize_visible(s), quote=True)


def _fmt_clock_12h(hhmm: Any) -> str:
    s = _clean_text(hhmm).strip()
    m = re.match(r"^(\d{1,2}):(\d{2})$", s)
    if not m:
        return s
    hr, mn = int(m.group(1)) % 24, int(m.group(2))
    ampm = "AM" if hr < 12 else "PM"
    hr12 = hr % 12 or 12
    return f"{hr12}:{mn:02d} {ampm}" if mn else f"{hr12} {ampm}"


def _parse_sick_text(sick_str: Any) -> dict[str, str]:
    raw = _clean_text(sick_str).strip()
    if not raw:
        return {"level": "", "label": "", "advice": "", "reliability": "", "raw": ""}
    low = raw.lower()
    if "likely fighting something" in low:
        level, label = "likely", "Likely fighting something"
    elif "watch -" in low or "watch:" in low or "a bit off" in low:
        level, label = "watch", "Watch"
    elif "clear -" in low or "looks like your normal" in low:
        level, label = "clear", "Clear"
    else:
        level, label = "info", "Health check"
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    advice = ""
    reliability = ""
    for ln in lines:
        if ln.lower().startswith("how reliable:"):
            reliability = ln
        elif any(k in ln.lower() for k in ("take it easy", "go easy", "if you feel bad", "re-check")):
            advice = ln
    return {"level": level, "label": label, "advice": advice, "reliability": reliability, "raw": raw}


def _canonical_vo2(ctx: dict | None) -> float | None:
    if not isinstance(ctx, dict):
        return None
    tr_vo2 = (_ctx_ok(ctx, "training") or {}).get("vo2") or []
    for row in reversed(tr_vo2):
        v = _num(row.get("vo2"))
        if v is not None:
            return v
    fit_vo2 = (_ctx_ok(ctx, "fitness") or {}).get("vo2") or []
    for row in reversed(fit_vo2):
        v = _num(row.get("vo2"))
        if v is not None:
            return v
    return None


def _num(v: Any) -> float | None:
    if _is_missing(v):
        return None
    try:
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except Exception:
        return None


def _fmt(v: Any, nd: int = 1, unit: str = "", sign: bool = False) -> str:
    f = _num(v)
    if f is None:
        return EN_DASH
    if abs(f) < 0.5 * (10 ** (-nd)):
        f = 0.0
    fmt_s = f"{f:+.{nd}f}" if (sign and f != 0.0) else f"{f:.{nd}f}"
    if sign and f == 0.0:
        fmt_s = f"0{'.' + '0' * nd if nd > 0 else ''}"
    return f"{fmt_s}{unit}"


def _fmt_pace(v: Any) -> str:
    f = _num(v)
    if f is None or f <= 0:
        return EN_DASH
    mins = int(f)
    secs = int(round((f - mins) * 60))
    if secs == 60:
        mins += 1
        secs = 0
    return f"{mins}:{secs:02d}"


def _fmt_date(d: Any, fmt: str = "%b %-d, %Y") -> str:
    if _is_missing(d):
        return EN_DASH
    try:
        ts = pd.Timestamp(d)
        if pd.isna(ts):
            return EN_DASH
        try:
            return ts.strftime(fmt)
        except ValueError:
            return ts.strftime(fmt.replace("%-d", "%d").replace("%-m", "%m"))
    except Exception:
        return esc(str(d))


def _ctx_ok(ctx: dict | None, key: str) -> dict | None:
    if not isinstance(ctx, dict):
        return None
    val = ctx.get(key)
    if not isinstance(val, dict) or val.get("error"):
        return None
    return val


def _band_class(band: str | None) -> str:
    b = (band or "").strip().lower()
    if b in ("recovered", "fine", "strained", "depleted"):
        return b
    return "neutral"


def _band_verdict(today: dict) -> str:
    if today.get("verdict"):
        return _clean_text(today["verdict"])
    band = (today.get("band") or "").strip().lower()
    drivers = today.get("drivers") or []
    base = {
        "recovered": "Body is well recovered and ready for normal training.",
        "fine": "Recovery is steady; normal day and easy-to-moderate effort look fine.",
        "strained": "Accumulated strain is showing up; keep today lighter and protect tonight.",
        "depleted": "Recovery debt is high; prioritise rest, early lights-out, and easy movement.",
    }.get(band, "Latest overnight snapshot compared with your recent clean-home normal.")
    if drivers:
        first = _clean_text(drivers[0]).strip()
        if first and len(first) <= 120:
            return first if first.endswith(".") else first + "."
    return base


# ------------------------------------------------------------------ fallback Today
def _fallback_today(df: pd.DataFrame) -> dict:
    """Build a today readout dict directly from df when ctx['recovery'] is absent."""
    if df is None or not len(df):
        return {
            "date": dt.date.today().isoformat(),
            "band": "",
            "debt": None,
            "trend_7d": None,
            "nights_to_clear": None,
            "metrics": [],
            "drivers": [],
            "tonight": [],
            "calendar": None,
            "sick": None,
            "tags": "",
            "_fallback": True,
        }
    rec_rows = df[df["sleep_present"] == 1] if "sleep_present" in df else df
    last = rec_rows.iloc[-1] if len(rec_rows) else df.iloc[-1]
    last_date = pd.Timestamp(last["date"])
    clean_mask = df["clean_home"].astype(bool) if "clean_home" in df else pd.Series(True, index=df.index)
    base_df = df[clean_mask & (df["date"] < last_date - pd.Timedelta(days=2)) & (df["date"] >= last_date - pd.Timedelta(days=90))]
    if len(base_df) < 15:
        base_df = df[clean_mask & (df["date"] < last_date)]

    specs = [
        ("hrv", "Overnight HRV", "ms", True, 0),
        ("rhr", "Resting HR", "bpm", False, 0),
        ("score", "Sleep score", "pts", True, 0),
        ("sleep_stress", "Sleep stress", "", False, 0),
        ("in_bed_h", "Time in bed", "h", True, 1),
        ("bb_change", "BB recharge", "pts", True, 0),
    ]
    metrics = []
    for col, label, unit, hi_good, _nd in specs:
        if col not in df:
            continue
        val = _num(last.get(col))
        s = base_df[col].dropna() if col in base_df else pd.Series(dtype=float)
        usual = _num(s.median()) if len(s) >= 5 else None
        p10 = _num(s.quantile(0.10)) if len(s) >= 5 else None
        p90 = _num(s.quantile(0.90)) if len(s) >= 5 else None
        status = "normal"
        if val is not None and p10 is not None and p90 is not None:
            if hi_good:
                status = "better" if val >= p90 else "off" if val <= p10 else "normal"
            else:
                status = "better" if val <= p10 else "off" if val >= p90 else "normal"
        metrics.append({
            "key": col,
            "label": label,
            "unit": unit,
            "value": val,
            "usual": usual,
            "p10": p10,
            "p90": p90,
            "status": status,
            "better": "high" if hi_good else "low",
        })
    return {
        "date": last_date.date().isoformat(),
        "band": "",
        "debt": None,
        "trend_7d": None,
        "nights_to_clear": None,
        "metrics": metrics,
        "drivers": [],
        "tonight": [],
        "calendar": None,
        "sick": None,
        "tags": _clean_text(last.get("ev_tags")),
        "_fallback": True,
    }


# ------------------------------------------------------------------ headline picker
def pick_top_findings(findings: list[Finding], k_max: int = 7) -> list[Finding]:
    """Rank high/medium findings (new modules first on ties), capping per-module dominance."""
    pool = [f for f in findings if f.confidence in ("high", "medium") and not f.extra.get("no_headline") and f.id != "rec_validation"]
    if len(pool) < 5:
        pool = pool + [f for f in findings if f.confidence == "lead" and f not in pool and f.id != "rec_validation"]

    def sort_key(f: Finding):
        return (-round(f.rank, 4), 0 if f.module in NEW_MODULES else 1, -f.rank, f.id)

    ranked = sorted(pool, key=sort_key)
    out: list[Finding] = []
    per_mod: dict[str, int] = {}
    per_lag: set[tuple] = set()

    for cap in (2, 3):
        for f in ranked:
            if f in out:
                continue
            if per_mod.get(f.module, 0) >= cap:
                continue
            lag_key = (f.extra.get("outcome"), f.extra.get("lag")) if f.module == "lagged" else None
            if lag_key and lag_key in per_lag and per_mod.get("lagged", 0) >= 2:
                continue
            out.append(f)
            per_mod[f.module] = per_mod.get(f.module, 0) + 1
            if lag_key:
                per_lag.add(lag_key)
            if len(out) >= k_max:
                return out
    return out


# ------------------------------------------------------------------ SVG: Hero Ring
def svg_recovery_ring(debt: float | None, band: str) -> str:
    w, h = 136, 136
    cx, cy, r = 68, 68, 54
    circ = 2 * math.pi * r
    bcls = _band_class(band)
    d_val = _num(debt)
    if d_val is None:
        dash = 0.0
        txt = EN_DASH
        aria = "Recovery debt unavailable"
    else:
        clamped = max(0.0, min(100.0, d_val))
        frac = clamped / 100.0
        dash = circ * (max(0.02, frac) if clamped > 0 else 0.0)
        txt = f"{round(clamped):.0f}"
        aria = f"Recovery debt {txt} out of 100, {band}"

    offset = circ - dash
    parts = [
        f'<svg class="ring-svg" viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{esc(aria)}">',
        f'<circle class="ring-track" cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke-width="11"/>',
    ]
    if d_val is not None and dash > 0:
        parts.append(
            f'<circle class="ring-val band-{esc(bcls)}" cx="{cx}" cy="{cy}" r="{r}" fill="none" '
            f'stroke-width="11" stroke-linecap="round" stroke-dasharray="{circ:.2f}" '
            f'stroke-dashoffset="{offset:.2f}" transform="rotate(-90 {cx} {cy})"/>'
        )
    parts.append(f'<text class="ring-num" x="{cx}" y="{cy + 4}" text-anchor="middle">{esc(txt)}</text>')
    parts.append(f'<text class="ring-sub" x="{cx}" y="{cy + 22}" text-anchor="middle">DEBT</text>')
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ SVG: Sparkline
def svg_sparkline(
    dates: list[str],
    values: list[float | None],
    p10: float | None,
    med: float | None,
    p90: float | None,
    label: str,
    unit: str,
    hi_good: bool = True,
    nd: int = 0,
) -> str:
    w, h = 216, 66
    pad_l, pad_r, pad_t, pad_b = 6, 8, 8, 8
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    n = len(values)
    pts = [(i, _num(v)) for i, v in enumerate(values)]
    valid = [(i, v) for i, v in pts if v is not None]
    if len(valid) < 2:
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{esc(label)} sparkline">'
            f'<text class="svg-muted" x="{w / 2:.1f}" y="{h / 2 + 4:.1f}" text-anchor="middle" font-size="11">Not enough recent data</text></svg>'
        )

    all_v = [v for _, v in valid]
    for b in (p10, med, p90):
        if b is not None:
            all_v.append(b)
    lo, hi = min(all_v), max(all_v)
    span = hi - lo or 1.0
    lo -= span * 0.14
    hi += span * 0.14

    def X(i: int) -> float:
        return pad_l + pw * (i / max(n - 1, 1))

    def Y(v: float) -> float:
        return pad_t + ph * (1.0 - (v - lo) / (hi - lo))

    last_i, last_v = valid[-1]
    dot_cls = "svg-accent"
    if p10 is not None and p90 is not None:
        if hi_good:
            dot_cls = "svg-good" if last_v >= p90 else "svg-bad" if last_v <= p10 else "svg-accent"
        else:
            dot_cls = "svg-good" if last_v <= p10 else "svg-bad" if last_v >= p90 else "svg-accent"

    aria = f"{label}: latest {_fmt(last_v, nd, unit)} on {dates[last_i]}"
    parts = [
        f'<svg class="spark-svg" viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{esc(aria)}">',
        f"<title>{esc(aria)}; personal normal {_fmt(p10, nd)} to {_fmt(p90, nd)}{esc(unit)}</title>",
    ]
    if p10 is not None and p90 is not None:
        y_top, y_bot = Y(p90), Y(p10)
        parts.append(
            f'<rect class="svg-band" x="{pad_l}" y="{min(y_top, y_bot):.1f}" '
            f'width="{pw}" height="{max(abs(y_bot - y_top), 1.5):.1f}" rx="3"/>'
        )
    if med is not None:
        ym = Y(med)
        parts.append(f'<line class="svg-grid-dash" x1="{pad_l}" y1="{ym:.1f}" x2="{w - pad_r}" y2="{ym:.1f}"/>')

    # Break polyline across large missing gaps (>3 days)
    segs: list[list[tuple[int, float]]] = []
    cur_seg: list[tuple[int, float]] = []
    for i, v in valid:
        if cur_seg and i - cur_seg[-1][0] > 3:
            segs.append(cur_seg)
            cur_seg = []
        cur_seg.append((i, v))
    if cur_seg:
        segs.append(cur_seg)

    for seg in segs:
        if len(seg) >= 2:
            d_str = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in seg)
            parts.append(f'<polyline class="svg-spark-line" points="{d_str}" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
        else:
            i, v = seg[0]
            parts.append(f'<circle class="svg-accent" cx="{X(i):.1f}" cy="{Y(v):.1f}" r="2"/>')

    lx, ly = X(last_i), Y(last_v)
    parts.append(f'<circle class="{dot_cls} spark-halo" cx="{lx:.1f}" cy="{ly:.1f}" r="6" opacity="0.22"/>')
    parts.append(f'<circle class="{dot_cls}" cx="{lx:.1f}" cy="{ly:.1f}" r="3.4"/>')
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ SVG: Week Rhythm
def svg_week_rhythm(dow_rows: list[dict]) -> str:
    if not dow_rows:
        return ""
    scores = [_num(r.get("score")) for r in dow_rows]
    valid_s = [s for s in scores if s is not None]
    if not valid_s:
        return ""
    w, h = 640, 250
    left, right, top = 42, 16, 24
    score_h = 112
    gap_y = 34
    run_top = top + score_h + gap_y
    run_h = 46
    pw = w - left - right
    n = len(dow_rows)
    col_w = pw / max(n, 1)

    lo = min(valid_s)
    hi = max(valid_s)
    pad = max((hi - lo) * 0.35, 3.5)
    y_lo = max(0.0, math.floor(lo - pad))
    y_hi = min(100.0, math.ceil(hi + pad))
    if y_hi <= y_lo:
        y_lo, y_hi = 50.0, 95.0
    mean_s = sum(valid_s) / len(valid_s)
    best_i = max(range(n), key=lambda i: scores[i] if scores[i] is not None else -1e9)
    worst_i = min(range(n), key=lambda i: scores[i] if scores[i] is not None else 1e9)

    def Ys(v: float) -> float:
        return top + score_h * (1.0 - (v - y_lo) / (y_hi - y_lo))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Mean sleep score and run share by weekday">',
        f'<text class="svg-muted" x="{left}" y="13" font-size="11">Mean sleep score (night after)</text>',
    ]
    for k in range(3):
        v = y_lo + (y_hi - y_lo) * k / 2
        yv = Ys(v)
        parts.append(f'<line class="svg-grid" x1="{left}" y1="{yv:.1f}" x2="{w - right}" y2="{yv:.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{left - 6}" y="{yv + 3.5:.1f}" font-size="10" text-anchor="end">{v:.0f}</text>')

    ym = Ys(mean_s)
    parts.append(f'<line class="svg-grid-dash" x1="{left}" y1="{ym:.1f}" x2="{w - right}" y2="{ym:.1f}"/>')

    # Run share header
    parts.append(f'<text class="svg-muted" x="{left}" y="{run_top - 8}" font-size="11">Run share (% of days) &amp; typical bedtime</text>')
    parts.append(f'<line class="svg-grid" x1="{left}" y1="{run_top + run_h}" x2="{w - right}" y2="{run_top + run_h}"/>')

    for i, r in enumerate(dow_rows):
        day = _clean_text(r.get("dow")) or EN_DASH
        sc = _num(r.get("score"))
        rs = _num(r.get("run_share"))
        # Normalize run_share whether given as 0..1 or 0..100
        rs_pct = (rs * 100.0) if (rs is not None and rs <= 1.0) else rs
        bed = _clean_text(r.get("bed")) or EN_DASH
        steps = _num(r.get("steps"))
        hrv_d = _num(r.get("hrv_dev"))
        rn = r.get("n")

        cx = left + (i + 0.5) * col_w
        bw = min(col_w * 0.54, 44.0)
        x0 = cx - bw / 2

        tip = (
            f"{day}: score {_fmt(sc, 1)}, run days {_fmt(rs_pct, 0, '%')}, "
            f"bed {bed}, HRV dev {_fmt(hrv_d, 1, ' ms', sign=True)}"
            + (f", steps {steps:,.0f}" if steps is not None else "")
            + (f" (n={rn})" if not _is_missing(rn) else "")
        )

        if sc is not None:
            y0 = Ys(sc)
            y1 = top + score_h
            bcls = "svg-good" if i == best_i else "svg-amber" if i == worst_i else "svg-accent"
            parts.append(
                f'<rect class="{bcls}" x="{x0:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{max(y1 - y0, 2):.1f}" rx="4" opacity="0.88">'
                f"<title>{esc(tip)}</title></rect>"
            )
            parts.append(f'<text class="svg-label" x="{cx:.1f}" y="{y0 - 5:.1f}" font-size="11" font-weight="600" text-anchor="middle">{sc:.1f}</text>')

        parts.append(f'<text class="svg-label" x="{cx:.1f}" y="{top + score_h + 15}" font-size="11.5" font-weight="600" text-anchor="middle">{esc(day)}</text>')

        # Run share bar
        if rs_pct is not None:
            rh = max(2.0, run_h * min(max(rs_pct, 0.0), 100.0) / 100.0)
            ry = run_top + run_h - rh
            parts.append(
                f'<rect class="svg-teal" x="{x0:.1f}" y="{ry:.1f}" width="{bw:.1f}" height="{rh:.1f}" rx="3" opacity="0.82">'
                f"<title>{esc(tip)}</title></rect>"
            )
            parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{ry - 3:.1f}" font-size="10" text-anchor="middle">{rs_pct:.0f}%</text>')
        parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{run_top + run_h + 15}" font-size="10" text-anchor="middle">{esc(bed)}</text>')

    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ SVG: Travel Rebound
def svg_travel_rebound(curve: list[dict]) -> str:
    pts = []
    for c in curve or []:
        k = _num(c.get("k"))
        h_val = _num(c.get("hrv"))
        if k is not None and h_val is not None:
            pts.append((
                int(k),
                h_val,
                _num(c.get("hrv_lo")),
                _num(c.get("hrv_hi")),
                _num(c.get("rhr")),
                c.get("n"),
            ))
    if len(pts) < 2:
        return ""
    pts.sort(key=lambda t: t[0])

    w, h = 640, 218
    left, right, top, bottom = 46, 18, 22, 42
    pw, ph = w - left - right, h - top - bottom

    ks = [p[0] for p in pts]
    k_min, k_max = min(ks), max(ks)
    vals = [0.0]
    for _, hv, lo, hi, _, _ in pts:
        vals.append(hv)
        if lo is not None:
            vals.append(lo)
        if hi is not None:
            vals.append(hi)
    y_lo, y_hi = min(vals), max(vals)
    pad = max((y_hi - y_lo) * 0.15, 2.0)
    y_lo, y_hi = y_lo - pad, y_hi + pad

    def X(k: int) -> float:
        return left + pw * (k - k_min) / max(k_max - k_min, 1)

    def Y(v: float) -> float:
        return top + ph * (1.0 - (v - y_lo) / (y_hi - y_lo))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Travel rebound curve: overnight HRV deviation by nights home">',
        f'<text class="svg-muted" x="{left}" y="13" font-size="11">Overnight HRV vs pre-trip normal (ms), shaded 95% CI</text>',
    ]
    for j in range(5):
        v = y_lo + (y_hi - y_lo) * j / 4
        yv = Y(v)
        parts.append(f'<line class="svg-grid" x1="{left}" y1="{yv:.1f}" x2="{w - right}" y2="{yv:.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{left - 6}" y="{yv + 3.5:.1f}" font-size="10" text-anchor="end">{v:+.0f}</text>')

    y0 = Y(0.0)
    parts.append(f'<line class="svg-axis" x1="{left}" y1="{y0:.1f}" x2="{w - right}" y2="{y0:.1f}" stroke-dasharray="4 3"/>')
    parts.append(f'<text class="svg-muted" x="{w - right}" y="{y0 - 4:.1f}" font-size="9.5" text-anchor="end">pre-trip normal</text>')

    # Shaded CI polygon
    ci_pts = [(k, lo, hi) for k, _, lo, hi, _, _ in pts if lo is not None and hi is not None]
    if len(ci_pts) >= 2:
        upper = " ".join(f"{X(k):.1f},{Y(hi):.1f}" for k, _, hi in ci_pts)
        lower = " ".join(f"{X(k):.1f},{Y(lo):.1f}" for k, lo, _ in reversed(ci_pts))
        parts.append(f'<polygon class="svg-band" points="{upper} {lower}"/>')

    line_str = " ".join(f"{X(k):.1f},{Y(hv):.1f}" for k, hv, _, _, _, _ in pts)
    parts.append(f'<polyline class="svg-line-accent" points="{line_str}" fill="none" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>')

    for k, hv, lo, hi, rhr, rn in pts:
        cx, cy = X(k), Y(hv)
        dcls = "svg-bad" if (hi is not None and hi < 0) else "svg-good" if hv >= 0 else "svg-accent"
        tip = (
            f"Night {'0 (return)' if k == 0 else '+' + str(k)}: HRV {_fmt(hv, 1, ' ms', sign=True)}"
            + (f" [{_fmt(lo, 1, '', sign=True)} to {_fmt(hi, 1, ' ms', sign=True)}]" if lo is not None and hi is not None else "")
            + (f", RHR {_fmt(rhr, 1, ' bpm', sign=True)}" if rhr is not None else "")
            + (f" (n={rn})" if not _is_missing(rn) else "")
        )
        parts.append(f'<circle class="{dcls}" cx="{cx:.1f}" cy="{cy:.1f}" r="4.2"><title>{esc(tip)}</title></circle>')
        klab = "Home" if k == 0 else f"+{k}"
        parts.append(f'<text class="svg-label" x="{cx:.1f}" y="{h - 22}" font-size="10.5" text-anchor="middle">{klab}</text>')
        if not _is_missing(rn):
            parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{h - 8}" font-size="9.5" text-anchor="middle">n={rn}</text>')

    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ SVG: Weather Dew/Temp Bins
def svg_weather_bins(bins: list[dict], title: str = "Run economy vs 60-day normal (%) by dew point") -> str:
    rows = []
    for b in bins or []:
        v = _num(b.get("ef_dev_pct"))
        if v is None:
            continue
        ci = b.get("ci")
        ci_pair = (_num(ci[0]), _num(ci[1])) if (isinstance(ci, (list, tuple)) and len(ci) == 2) else (None, None)
        rows.append((_clean_text(b.get("bin")) or EN_DASH, v, ci_pair, b.get("n")))
    if not rows:
        return ""

    w, h = 640, 210
    left, right, top, bottom = 48, 16, 22, 42
    pw, ph = w - left - right, h - top - bottom

    all_v = [0.0]
    for _, v, (lo, hi), _ in rows:
        all_v.append(v)
        if lo is not None:
            all_v.append(lo)
        if hi is not None:
            all_v.append(hi)
    y_lo, y_hi = min(all_v), max(all_v)
    pad = max((y_hi - y_lo) * 0.18, 0.8)
    y_lo, y_hi = y_lo - pad, y_hi + pad

    def Y(v: float) -> float:
        return top + ph * (1.0 - (v - y_lo) / (y_hi - y_lo))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{esc(title)}">',
        f'<text class="svg-muted" x="{left}" y="13" font-size="11">{esc(title)}</text>',
    ]
    for j in range(5):
        v = y_lo + (y_hi - y_lo) * j / 4
        yv = Y(v)
        parts.append(f'<line class="svg-grid" x1="{left}" y1="{yv:.1f}" x2="{w - right}" y2="{yv:.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{left - 6}" y="{yv + 3.5:.1f}" font-size="10" text-anchor="end">{v:+.1f}%</text>')

    y0 = Y(0.0)
    parts.append(f'<line class="svg-axis" x1="{left}" y1="{y0:.1f}" x2="{w - right}" y2="{y0:.1f}"/>')

    n = len(rows)
    col_w = pw / n
    bw = min(col_w * 0.48, 62.0)

    for i, (lab, v, (lo, hi), rn) in enumerate(rows):
        cx = left + (i + 0.5) * col_w
        x0 = cx - bw / 2
        yv = Y(v)
        bcls = "svg-good" if v >= 0 else "svg-bad"
        disp_lab = lab if ("°" in lab or not any(ch.isdigit() for ch in lab)) else f"{lab}°F"
        tip = (
            f"{disp_lab}: {_fmt(v, 2, '%', sign=True)}"
            + (f" (95% CI {_fmt(lo, 2, '', sign=True)} to {_fmt(hi, 2, '%', sign=True)})" if lo is not None and hi is not None else "")
            + (f", n={rn}" if not _is_missing(rn) else "")
        )
        parts.append(
            f'<rect class="{bcls}" x="{x0:.1f}" y="{min(y0, yv):.1f}" width="{bw:.1f}" '
            f'height="{max(abs(yv - y0), 2):.1f}" rx="4" opacity="0.86"><title>{esc(tip)}</title></rect>'
        )
        if lo is not None and hi is not None and abs(hi - lo) > 1e-6:
            ylo, yhi = Y(lo), Y(hi)
            parts.append(f'<line class="svg-whisker" x1="{cx:.1f}" y1="{ylo:.1f}" x2="{cx:.1f}" y2="{yhi:.1f}" stroke-width="1.6"/>')
            parts.append(f'<line class="svg-whisker" x1="{cx - 5:.1f}" y1="{ylo:.1f}" x2="{cx + 5:.1f}" y2="{ylo:.1f}" stroke-width="1.6"/>')
            parts.append(f'<line class="svg-whisker" x1="{cx - 5:.1f}" y1="{yhi:.1f}" x2="{cx + 5:.1f}" y2="{yhi:.1f}" stroke-width="1.6"/>')
        parts.append(f'<text class="svg-label" x="{cx:.1f}" y="{h - 22}" font-size="11" text-anchor="middle">{esc(disp_lab)}</text>')
        if not _is_missing(rn):
            parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{h - 8}" font-size="9.5" text-anchor="middle">n={rn}</text>')

    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ SVG: Fitness Economy (Inverted Y)
def svg_economy_trend(economy: list[dict]) -> str:
    rows = []
    for e in economy or []:
        p = _num(e.get("pace_145_155"))
        if p is None:
            continue
        ci = e.get("ci")
        ci_pair = (_num(ci[0]), _num(ci[1])) if (isinstance(ci, (list, tuple)) and len(ci) == 2) else (None, None)
        rows.append((
            _clean_text(e.get("period")) or EN_DASH,
            p,
            ci_pair,
            e.get("n"),
            _num(e.get("pace_135_145")),
            _num(e.get("pace_155_165")),
        ))
    if len(rows) < 2:
        return ""

    w, h = 640, 224
    left, right, top, bottom = 54, 20, 26, 42
    pw, ph = w - left - right, h - top - bottom

    all_v = []
    for _, p, (lo, hi), _, _, _ in rows:
        all_v.append(p)
        if lo is not None:
            all_v.append(lo)
        if hi is not None:
            all_v.append(hi)
    v_fast = min(all_v)  # smaller min/mi = faster -> TOP
    v_slow = max(all_v)  # larger min/mi = slower -> BOTTOM
    pad = max((v_slow - v_fast) * 0.22, 0.25)
    v_fast -= pad
    v_slow += pad

    def X(i: int) -> float:
        return left + pw * ((i + 0.5) / len(rows))

    def Y(pace: float) -> float:
        # INVERTED: faster (v_fast) at top, slower (v_slow) at bottom
        return top + ph * ((pace - v_fast) / max(v_slow - v_fast, 0.01))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Running economy pace at HR 145 to 155 by half year, faster is up">',
        f'<text class="svg-muted" x="{left}" y="14" font-size="11">Pace at HR 145{EN_DASH}155 bpm (min/mi) &middot; faster &#8593;</text>',
    ]
    for j in range(5):
        v = v_fast + (v_slow - v_fast) * j / 4
        yv = Y(v)
        parts.append(f'<line class="svg-grid" x1="{left}" y1="{yv:.1f}" x2="{w - right}" y2="{yv:.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{left - 7}" y="{yv + 3.5:.1f}" font-size="10" text-anchor="end">{_fmt_pace(v)}</text>')

    line_str = " ".join(f"{X(i):.1f},{Y(p):.1f}" for i, (_, p, _, _, _, _) in enumerate(rows))
    parts.append(f'<polyline class="svg-line-good" points="{line_str}" fill="none" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>')

    dense = len(rows) > 8
    best_i = min(range(len(rows)), key=lambda idx: rows[idx][1])
    worst_i = max(range(len(rows)), key=lambda idx: rows[idx][1])
    last_lbl_x, last_lbl_y = -999.0, -999.0
    if dense:
        parts.append(f'<text class="svg-muted" x="{left - 7}" y="{h - 8}" font-size="9" text-anchor="end">n=</text>')

    for i, (per, p, (lo, hi), rn, p135, p155) in enumerate(rows):
        cx, cy = X(i), Y(p)
        if lo is not None and hi is not None:
            ylo, yhi = Y(lo), Y(hi)
            parts.append(f'<line class="svg-whisker" x1="{cx:.1f}" y1="{ylo:.1f}" x2="{cx:.1f}" y2="{yhi:.1f}" stroke-width="1.6"/>')
            parts.append(f'<line class="svg-whisker" x1="{cx - 4.5:.1f}" y1="{ylo:.1f}" x2="{cx + 4.5:.1f}" y2="{ylo:.1f}" stroke-width="1.6"/>')
            parts.append(f'<line class="svg-whisker" x1="{cx - 4.5:.1f}" y1="{yhi:.1f}" x2="{cx + 4.5:.1f}" y2="{yhi:.1f}" stroke-width="1.6"/>')
        tip = (
            f"{per}: {_fmt_pace(p)}/mi at HR 145-155"
            + (f" (CI {_fmt_pace(lo)}-{_fmt_pace(hi)})" if lo is not None and hi is not None else "")
            + (f", HR 135-145: {_fmt_pace(p135)}" if p135 is not None else "")
            + (f", HR 155-165: {_fmt_pace(p155)}" if p155 is not None else "")
            + (f", n={rn}" if not _is_missing(rn) else "")
        )
        parts.append(f'<circle class="svg-good" cx="{cx:.1f}" cy="{cy:.1f}" r="{4.0 if dense else 4.6}"><title>{esc(tip)}</title></circle>')
        top_y = min(cy, Y(lo) if lo is not None else cy, Y(hi) if hi is not None else cy)
        ly = max(top + 9, top_y - 6)
        show_pace = (
            not dense
            or i in (0, len(rows) - 1, best_i, worst_i)
            or (cx - last_lbl_x >= 44)
            or (abs(ly - last_lbl_y) >= 14)
        )
        if show_pace:
            parts.append(f'<text class="svg-label" x="{cx:.1f}" y="{ly:.1f}" font-size="{9.5 if dense else 10.5}" font-weight="600" text-anchor="middle">{_fmt_pace(p)}</text>')
            last_lbl_x, last_lbl_y = cx, ly
        short_per = re.sub(r"^20(\d\d)-H(\d)$", r"\1H\2", per) if dense else per
        parts.append(f'<text class="svg-label" x="{cx:.1f}" y="{h - 22}" font-size="{9.5 if dense else 10.5}" text-anchor="middle">{esc(short_per)}</text>')
        if not _is_missing(rn):
            n_str = f"{rn}" if dense else f"n={rn}"
            parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{h - 8}" font-size="{9 if dense else 9.5}" text-anchor="middle">{esc(n_str)}</text>')

    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ SVG: VO2 Monthly Line
def svg_vo2_line(vo2_rows: list[dict]) -> str:
    pts = []
    for r in vo2_rows or []:
        m = _clean_text(r.get("month"))
        v = _num(r.get("vo2"))
        if m and v is not None:
            pts.append((m, v))
    if len(pts) < 2:
        return ""

    w, h = 640, 176
    left, right, top, bottom = 42, 18, 22, 28
    pw, ph = w - left - right, h - top - bottom
    vals = [v for _, v in pts]
    lo, hi = min(vals), max(vals)
    pad = max((hi - lo) * 0.2, 1.5)
    lo, hi = math.floor(lo - pad), math.ceil(hi + pad)

    def X(i: int) -> float:
        return left + pw * (i / max(len(pts) - 1, 1))

    def Y(v: float) -> float:
        return top + ph * (1.0 - (v - lo) / max(hi - lo, 1))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Garmin VO2max monthly estimate">',
        f'<text class="svg-muted" x="{left}" y="13" font-size="11">Garmin VO2max estimate (monthly median)</text>',
    ]
    for j in range(4):
        v = lo + (hi - lo) * j / 3
        yv = Y(v)
        parts.append(f'<line class="svg-grid" x1="{left}" y1="{yv:.1f}" x2="{w - right}" y2="{yv:.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{left - 6}" y="{yv + 3.5:.1f}" font-size="10" text-anchor="end">{v:.0f}</text>')

    poly_pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, (_, v) in enumerate(pts))
    area_pts = f"{X(0):.1f},{top + ph:.1f} {poly_pts} {X(len(pts) - 1):.1f},{top + ph:.1f}"
    parts.append(f'<polygon class="svg-area-teal" points="{area_pts}"/>')
    parts.append(f'<polyline class="svg-line-teal" points="{poly_pts}" fill="none" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>')

    by_year = len(pts) > 20
    seen_y: set[str] = set()
    last_lx = -999.0
    peak_i = max(range(len(pts)), key=lambda idx: pts[idx][1])
    for i, (m, v) in enumerate(pts):
        cx, cy = X(i), Y(v)
        is_end = i == len(pts) - 1
        is_peak = i == peak_i
        r_dot = 3.8 if is_end else 3.2 if is_peak else 2.0
        parts.append(f'<circle class="svg-teal" cx="{cx:.1f}" cy="{cy:.1f}" r="{r_dot}" opacity="{1.0 if (is_end or is_peak) else 0.72}"><title>{esc(m)}: VO2max {v:.1f}</title></circle>')
        if by_year:
            yr = m[:4]
            if yr not in seen_y and cx - last_lx >= 48:
                seen_y.add(yr)
                parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{h - 8}" font-size="10" text-anchor="middle">{esc(yr)}</text>')
                last_lx = cx
            else:
                seen_y.add(yr)
        elif cx - last_lx >= 68:
            parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{h - 8}" font-size="10" text-anchor="middle">{esc(m)}</text>')
            last_lx = cx

    if peak_i != len(pts) - 1:
        px, py = X(peak_i), Y(pts[peak_i][1])
        parts.append(f'<text class="svg-muted" x="{px:.1f}" y="{max(top + 9, py - 7):.1f}" font-size="9.5" text-anchor="middle">peak {pts[peak_i][1]:.0f}</text>')
    lx, ly = X(len(pts) - 1), Y(pts[-1][1])
    parts.append(f'<text class="svg-label" x="{min(lx, w - right - 4):.1f}" y="{max(top + 10, ly - 8):.1f}" font-size="11" font-weight="600" text-anchor="end">{pts[-1][1]:.0f}</text>')
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ SVG: Weekly Miles Bars (52w)
def svg_weekly_miles(weekly: list[dict]) -> str:
    rows = []
    for r in (weekly or [])[-52:]:
        wk = _clean_text(r.get("week"))
        mi = _num(r.get("miles"))
        ld = _num(r.get("load"))
        if wk and mi is not None:
            rows.append((wk, max(0.0, mi), ld))
    if len(rows) < 2:
        return ""

    w, h = 640, 176
    left, right, top, bottom = 38, 14, 22, 28
    pw, ph = w - left - right, h - top - bottom
    vals = [m for _, m, _ in rows]
    hi = max(max(vals) * 1.15, 10.0)
    avg = sum(vals) / len(vals)

    def Y(v: float) -> float:
        return top + ph * (1.0 - v / hi)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Weekly running miles over the last 52 weeks">',
        f'<text class="svg-muted" x="{left}" y="13" font-size="11">Weekly running miles (last {len(rows)} weeks &middot; avg {avg:.1f} mi/wk)</text>',
    ]
    for j in range(4):
        v = hi * j / 3
        yv = Y(v)
        parts.append(f'<line class="svg-grid" x1="{left}" y1="{yv:.1f}" x2="{w - right}" y2="{yv:.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{left - 6}" y="{yv + 3.5:.1f}" font-size="10" text-anchor="end">{v:.0f}</text>')

    y_avg = Y(avg)
    parts.append(f'<line class="svg-grid-dash" x1="{left}" y1="{y_avg:.1f}" x2="{w - right}" y2="{y_avg:.1f}"/>')

    bw = pw / len(rows)
    seen_months: set[str] = set()
    last_lx = -999.0
    for i, (wk, mi, ld) in enumerate(rows):
        x0 = left + i * bw + bw * 0.14
        bar_w = max(bw * 0.72, 2.0)
        yv = Y(mi)
        bar_h = max(top + ph - yv, 1.0 if mi > 0 else 0.0)
        tip = f"Week of {wk}: {mi:.1f} mi" + (f", load {ld:.0f}" if ld is not None else "")
        cls = "svg-good" if mi >= avg else "svg-accent"
        if bar_h > 0:
            parts.append(f'<rect class="{cls}" x="{x0:.1f}" y="{yv:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="2" opacity="0.86"><title>{esc(tip)}</title></rect>')
        ym = wk[:7]
        cx_m = x0 + bar_w / 2
        if ym not in seen_months:
            seen_months.add(ym)
            if cx_m - last_lx >= 44:
                try:
                    mlab = pd.Timestamp(wk).strftime("%b")
                except Exception:
                    mlab = ym
                parts.append(f'<text class="svg-muted" x="{cx_m:.1f}" y="{h - 8}" font-size="9.5" text-anchor="middle">{esc(mlab)}</text>')
                last_lx = cx_m

    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ SVG: GitHub-style Sleep Calendar
def svg_calendar_heatmap(
    df: pd.DataFrame,
    col: str,
    title: str,
    breaks: tuple[float, float, float, float],
    legend_labels: tuple[str, str, str, str, str],
    unit: str = "",
    weeks: int = 26,
) -> str:
    if df is None or not len(df) or col not in df:
        return ""
    end_dt = pd.Timestamp(df["date"].max()).normalize()
    # Align end to Sunday of the week containing end_dt, start to Monday (weeks-1) weeks earlier
    days_to_sun = 6 - end_dt.weekday()
    grid_end = end_dt + pd.Timedelta(days=days_to_sun)
    grid_start = grid_end - pd.Timedelta(days=weeks * 7 - 1)

    lookup: dict[pd.Timestamp, tuple[float | None, str, bool]] = {}
    sub = df[(df["date"] >= grid_start) & (df["date"] <= end_dt)]
    for _, r in sub.iterrows():
        d = pd.Timestamp(r["date"]).normalize()
        val = _num(r.get(col))
        tags = _clean_text(r.get("ev_tags"))
        away = bool(_num(r.get("away")) == 1)
        lookup[d] = (val, tags, away)

    cell = 16
    gap = 3
    step = cell + gap
    left = 30
    top = 20
    w = left + weeks * step + 6
    h = top + 7 * step + 6

    b0, b1, b2, b3 = breaks

    def level_cls(v: float | None) -> str:
        if v is None:
            return "cal-empty"
        if v < b0:
            return "cal-n2"
        if v < b1:
            return "cal-n1"
        if v < b2:
            return "cal-0"
        if v < b3:
            return "cal-p1"
        return "cal-p2"

    parts = [
        f'<div class="cal-block"><div class="cal-head"><span class="cal-title">{esc(title)}</span></div>',
        f'<svg class="cal-svg" viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{esc(title)} calendar heatmap over last {weeks} weeks">',
    ]
    for r_i, dlab in ((0, "Mon"), (2, "Wed"), (4, "Fri"), (6, "Sun")):
        y_mid = top + r_i * step + cell * 0.72
        parts.append(f'<text class="svg-muted" x="{left - 5}" y="{y_mid:.1f}" font-size="9.5" text-anchor="end">{dlab}</text>')

    last_month = None
    for wk_i in range(weeks):
        col_x = left + wk_i * step
        mon_dt = grid_start + pd.Timedelta(days=wk_i * 7)
        if mon_dt.month != last_month and mon_dt <= end_dt:
            parts.append(f'<text class="svg-muted" x="{col_x}" y="12" font-size="9.5">{mon_dt.strftime("%b")}</text>')
            last_month = mon_dt.month
        for dow_i in range(7):
            d = mon_dt + pd.Timedelta(days=dow_i)
            if d > end_dt:
                continue
            y = top + dow_i * step
            val, tags, away = lookup.get(d, (None, "", False))
            cls = level_cls(val)
            sign = col.endswith("_dev")
            v_str = _fmt(val, 1 if sign else 0, unit, sign=sign)
            extra_note = ""
            if away:
                extra_note += " · away"
            if tags:
                extra_note += f" · {tags}"
            tip = f"{d.strftime('%Y-%m-%d (%a)')}: {v_str}{extra_note}"
            parts.append(f'<rect class="{cls}" x="{col_x}" y="{y}" width="{cell}" height="{cell}" rx="3"><title>{esc(tip)}</title></rect>')
            if away:
                parts.append(f'<circle class="cal-away-dot" cx="{col_x + cell - 3.5:.1f}" cy="{y + 3.5:.1f}" r="1.5"/>')

    parts.append("</svg>")
    swatches = [
        ("cal-n2", legend_labels[0]),
        ("cal-n1", legend_labels[1]),
        ("cal-0", legend_labels[2]),
        ("cal-p1", legend_labels[3]),
        ("cal-p2", legend_labels[4]),
        ("cal-empty", "no data"),
    ]
    parts.append('<div class="cal-legend">')
    for cls, lab in swatches:
        parts.append(f'<span class="cal-leg-item"><i class="swatch {cls}"></i>{esc(lab)}</span>')
    parts.append("</div></div>")
    return "".join(parts)


# ------------------------------------------------------------------ SVG: Recovery Debt 120d
def svg_recovery_debt(series: list[dict]) -> str:
    rows = []
    for s in (series or [])[-120:]:
        d = _clean_text(s.get("date"))
        debt = _num(s.get("debt"))
        if d and debt is not None:
            rows.append((d, max(0.0, min(100.0, debt)), _num(s.get("hrv")), _num(s.get("rhr")), _num(s.get("score"))))
    if len(rows) < 3:
        return ""

    w, h = 640, 224
    left, right, top, bottom = 36, 62, 16, 28
    pw, ph = w - left - right, h - top - bottom

    def X(i: int) -> float:
        return left + pw * (i / max(len(rows) - 1, 1))

    def Y(v: float) -> float:
        return top + ph * (1.0 - v / 100.0)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Recovery debt score over last {len(rows)} nights with 25, 50, 75 thresholds">',
    ]
    # Subtle horizontal band zones
    zones = [
        (0, 25, "zone-recovered", "recovered"),
        (25, 50, "zone-fine", "fine"),
        (50, 75, "zone-strained", "strained"),
        (75, 100, "zone-depleted", "depleted"),
    ]
    for z_lo, z_hi, zcls, zlab in zones:
        y_top, y_bot = Y(z_hi), Y(z_lo)
        parts.append(f'<rect class="{zcls}" x="{left}" y="{y_top:.1f}" width="{pw}" height="{y_bot - y_top:.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{w - right + 6}" y="{(y_top + y_bot) / 2 + 3.5:.1f}" font-size="9.5">{zlab}</text>')

    for thr in (0, 25, 50, 75, 100):
        yv = Y(thr)
        cls = "svg-grid-dash" if thr in (25, 50, 75) else "svg-grid"
        parts.append(f'<line class="{cls}" x1="{left}" y1="{yv:.1f}" x2="{w - right}" y2="{yv:.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{left - 6}" y="{yv + 3.5:.1f}" font-size="10" text-anchor="end">{thr}</text>')

    poly = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, (_, v, _, _, _) in enumerate(rows))
    area = f"{X(0):.1f},{Y(0):.1f} {poly} {X(len(rows) - 1):.1f},{Y(0):.1f}"
    parts.append(f'<polygon class="svg-area-accent" points="{area}"/>')
    parts.append(f'<polyline class="svg-line-accent" points="{poly}" fill="none" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>')

    # Month ticks & tooltips
    seen_m: set[str] = set()
    last_lx = -999.0
    for i, (d, v, hrv, rhr, sc) in enumerate(rows):
        cx, cy = X(i), Y(v)
        b = "recovered" if v < 25 else "fine" if v < 50 else "strained" if v < 75 else "depleted"
        tip = (
            f"{d}: debt {v:.0f} ({b})"
            + (f", HRV {hrv:.0f} ms" if hrv is not None else "")
            + (f", RHR {rhr:.0f} bpm" if rhr is not None else "")
            + (f", score {sc:.0f}" if sc is not None else "")
        )
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="transparent"><title>{esc(tip)}</title></circle>')
        ym = d[:7]
        if ym not in seen_m:
            seen_m.add(ym)
            if cx - last_lx >= 48:
                try:
                    mlab = pd.Timestamp(d).strftime("%b")
                except Exception:
                    mlab = ym
                parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{h - 8}" font-size="10" text-anchor="middle">{esc(mlab)}</text>')
                last_lx = cx

    last_d, last_v = rows[-1][0], rows[-1][1]
    l_band = "recovered" if last_v < 25 else "fine" if last_v < 50 else "strained" if last_v < 75 else "depleted"
    parts.append(f'<circle class="dot-band-{l_band}" cx="{X(len(rows) - 1):.1f}" cy="{Y(last_v):.1f}" r="4.4"/>')
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ SVG: Calendar Weekly Load
def svg_calendar_weekly(weekly: list[dict]) -> str:
    rows = []
    for r in (weekly or [])[-26:]:
        wk = _clean_text(r.get("week"))
        ev = _num(r.get("events"))
        bh = _num(r.get("busy_h"))
        en = _num(r.get("evenings"))
        if wk and (ev is not None or bh is not None):
            rows.append((wk, ev or 0.0, bh or 0.0, en or 0.0))
    if len(rows) < 2:
        return ""

    w, h = 640, 166
    left, right, top, bottom = 38, 14, 22, 28
    pw, ph = w - left - right, h - top - bottom
    vals = [r[2] for r in rows]
    use_hours = max(vals) > 0
    series = vals if use_hours else [r[1] for r in rows]
    hi = max(max(series) * 1.15, 4.0)
    avg = sum(series) / len(series)

    def Y(v: float) -> float:
        return top + ph * (1.0 - v / hi)

    ylab = f"Calendar busy hours / week (avg {avg:.1f} h)" if use_hours else f"Counted calendar events / week (avg {avg:.1f})"
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{esc(ylab)}">',
        f'<text class="svg-muted" x="{left}" y="13" font-size="11">{esc(ylab)}</text>',
    ]
    for j in range(4):
        v = hi * j / 3
        yv = Y(v)
        parts.append(f'<line class="svg-grid" x1="{left}" y1="{yv:.1f}" x2="{w - right}" y2="{yv:.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{left - 6}" y="{yv + 3.5:.1f}" font-size="10" text-anchor="end">{v:.0f}</text>')
    parts.append(f'<line class="svg-grid-dash" x1="{left}" y1="{Y(avg):.1f}" x2="{w - right}" y2="{Y(avg):.1f}"/>')

    bw = pw / len(rows)
    seen_m: set[str] = set()
    last_lx = -999.0
    for i, (wk, ev, bh, en) in enumerate(rows):
        v = bh if use_hours else ev
        x0 = left + i * bw + bw * 0.16
        bar_w = max(bw * 0.68, 3.0)
        yv = Y(v)
        bar_h = max(top + ph - yv, 1.0 if v > 0 else 0.0)
        tip = f"Week of {wk}: {ev:.0f} events, {bh:.1f} h busy, {en:.0f} evenings"
        if bar_h > 0:
            parts.append(f'<rect class="svg-accent" x="{x0:.1f}" y="{yv:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="2.5" opacity="0.82"><title>{esc(tip)}</title></rect>')
        ym = wk[:7]
        cx_m = x0 + bar_w / 2
        if ym not in seen_m:
            seen_m.add(ym)
            if cx_m - last_lx >= 44:
                try:
                    mlab = pd.Timestamp(wk).strftime("%b")
                except Exception:
                    mlab = ym
                parts.append(f'<text class="svg-muted" x="{cx_m:.1f}" y="{h - 8}" font-size="9.5" text-anchor="middle">{esc(mlab)}</text>')
                last_lx = cx_m
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ SVG: Theme-aware v2 chart types
def svg_bars_v3(
    labels: list[str],
    values: list[float | None],
    cis: list | None = None,
    ns: list | None = None,
    w: int = 640,
    h: int = 216,
    cls: str = "svg-accent",
    highlight: int | None = None,
    ylab: str = "",
    baseline: float | None = None,
) -> str:
    clean_vals = [_num(v) for v in values]
    present = [v for v in clean_vals if v is not None]
    if not present:
        return ""
    lo = min(present + ([baseline] if baseline is not None else []))
    hi = max(present + ([baseline] if baseline is not None else []))
    if cis:
        for c in cis:
            if c and len(c) == 2:
                c0, c1 = _num(c[0]), _num(c[1])
                if c0 is not None and c1 is not None:
                    lo, hi = min(lo, c0), max(hi, c1)
    pad = (hi - lo) * 0.16 or 1.0
    lo, hi = lo - pad, hi + pad
    left, right, top, bottom = 44, 14, 20, 42
    pw, ph = w - left - right, h - top - bottom
    n = len(labels)
    bw = pw / max(n, 1)

    def Y(v: float) -> float:
        return top + ph * (1.0 - (v - lo) / (hi - lo))

    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{esc(ylab or "Bar chart")}">']
    if ylab:
        parts.append(f'<text class="svg-muted" x="{left}" y="12" font-size="11">{esc(ylab)}</text>')
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        yv = Y(v)
        parts.append(f'<line class="svg-grid" x1="{left}" y1="{yv:.1f}" x2="{w - right}" y2="{yv:.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{left - 6}" y="{yv + 3.5:.1f}" font-size="10" text-anchor="end">{v:.0f}</text>')
    if baseline is not None:
        parts.append(f'<line class="svg-grid-dash" x1="{left}" y1="{Y(baseline):.1f}" x2="{w - right}" y2="{Y(baseline):.1f}"/>')

    for i, (lab, v) in enumerate(zip(labels, clean_vals)):
        if v is None:
            continue
        x0 = left + i * bw + bw * 0.18
        bar_w = bw * 0.64
        cx = x0 + bar_w / 2
        y0, y1 = Y(v), Y(lo)
        bcls = "svg-amber" if (highlight is not None and i == highlight) else cls
        tip = f"{lab}: {_fmt(v, 1)}" + (f" (n={ns[i]})" if ns and i < len(ns) and not _is_missing(ns[i]) else "")
        parts.append(f'<rect class="{bcls}" x="{x0:.1f}" y="{min(y0, y1):.1f}" width="{bar_w:.1f}" height="{max(abs(y1 - y0), 2):.1f}" rx="3.5" opacity="0.88"><title>{esc(tip)}</title></rect>')
        if cis and i < len(cis) and cis[i] and len(cis[i]) == 2:
            c0, c1 = _num(cis[i][0]), _num(cis[i][1])
            if c0 is not None and c1 is not None:
                parts.append(f'<line class="svg-whisker" x1="{cx:.1f}" y1="{Y(c0):.1f}" x2="{cx:.1f}" y2="{Y(c1):.1f}" stroke-width="1.5"/>')
        parts.append(f'<text class="svg-label" x="{cx:.1f}" y="{h - 24}" font-size="10.5" text-anchor="middle">{esc(lab)}</text>')
        if ns and i < len(ns) and not _is_missing(ns[i]):
            parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{h - 10}" font-size="9.5" text-anchor="middle">n={ns[i]}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_series_v3(
    dates: list[str],
    values: list[float | None],
    w: int = 640,
    h: int = 198,
    line_cls: str = "svg-line-accent",
    dot_cls: str = "svg-accent",
    segments: list[dict] | None = None,
    shifts: list[dict] | None = None,
    episodes: list[dict] | None = None,
    ylab: str = "",
    thresholds: list[tuple[float, str]] | None = None,
    dots: bool = False,
) -> str:
    pts = []
    for d, v in zip(dates, values):
        fv = _num(v)
        if fv is not None and not _is_missing(d):
            pts.append((d, fv))
    if len(pts) < 3:
        return ""
    xs = [pd.Timestamp(d).value for d, _ in pts]
    vs = [v for _, v in pts]
    x0, x1 = min(xs), max(xs)
    lo, hi = min(vs), max(vs)
    pad = (hi - lo) * 0.12 or 1.0
    lo, hi = lo - pad, hi + pad
    left, right, top, bottom = 42, 14, 20, 26
    pw, ph = w - left - right, h - top - bottom

    def X(t) -> float:
        return left + pw * (pd.Timestamp(t).value - x0) / max(x1 - x0, 1)

    def Y(v: float) -> float:
        return top + ph * (1.0 - (v - lo) / (hi - lo))

    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{esc(ylab or "Time series chart")}">']
    if ylab:
        parts.append(f'<text class="svg-muted" x="{left}" y="12" font-size="10.5">{esc(ylab)}</text>')
    for k in range(4):
        v = lo + (hi - lo) * k / 3
        yv = Y(v)
        parts.append(f'<line class="svg-grid" x1="{left}" y1="{yv:.1f}" x2="{w - right}" y2="{yv:.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{left - 6}" y="{yv + 3.5:.1f}" font-size="10" text-anchor="end">{v:.0f}</text>')
    if episodes:
        for e in episodes:
            a, b = X(e["start"]), X(e["end"])
            if b < left or a > w - right:
                continue
            a_c, b_c = max(left, a), min(w - right, b)
            e_cls_str = (e.get("class") or "").lower()
            ecls = "svg-ep-bad" if "illness" in e_cls_str else "svg-ep-neutral"
            tip = f"{e.get('start')} to {e.get('end')}: {e.get('class', '')}"
            parts.append(f'<rect class="{ecls}" x="{a_c:.1f}" y="{top}" width="{max(b_c - a_c, 3):.1f}" height="{ph}"><title>{esc(tip)}</title></rect>')
    if thresholds:
        for thr, tcls in thresholds:
            if lo < thr < hi:
                parts.append(f'<line class="{tcls}" x1="{left}" y1="{Y(thr):.1f}" x2="{w - right}" y2="{Y(thr):.1f}" stroke-dasharray="4 3"/>')
    if dots:
        for d, v in pts:
            parts.append(f'<circle class="{dot_cls}" cx="{X(d):.1f}" cy="{Y(v):.1f}" r="2.4" opacity="0.78"><title>{esc(d)}: {v:.2f}</title></circle>')
    else:
        path = " ".join(f"{X(d):.1f},{Y(v):.1f}" for d, v in pts)
        parts.append(f'<polyline class="{line_cls}" points="{path}" fill="none" stroke-width="1.8" stroke-linejoin="round"/>')
    if segments:
        for s in segments:
            sm = _num(s.get("mean"))
            if sm is None:
                continue
            a, b = max(left, X(s["start"])), min(w - right, X(s["end"]))
            parts.append(f'<line class="svg-line-amber" x1="{a:.1f}" y1="{Y(sm):.1f}" x2="{b:.1f}" y2="{Y(sm):.1f}" stroke-width="2.5"/>')
    if shifts:
        for sh in shifts:
            sx = X(sh["date"])
            if left <= sx <= w - right:
                parts.append(f'<line class="svg-line-amber" x1="{sx:.1f}" y1="{top}" x2="{sx:.1f}" y2="{top + ph}" stroke-dasharray="3 3" opacity="0.75"/>')

    span_days = (x1 - x0) / 86400e9
    ticks = pd.date_range(pd.Timestamp(x0), pd.Timestamp(x1), freq="YS" if span_days > 900 else "MS" if span_days > 120 else "2W")
    for t in ticks:
        tx = X(t)
        if left <= tx <= w - right:
            lab = t.strftime("%Y") if span_days > 900 else t.strftime("%b") if span_days > 120 else t.strftime("%d %b")
            parts.append(f'<text class="svg-muted" x="{tx:.1f}" y="{h - 7}" font-size="10" text-anchor="middle">{lab}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_lagbars_v3(cells: dict, kind: str, w: int = 640, h: int = 232) -> str:
    outcomes = ["hrv", "rhr", "score", "rem_pct", "deep_min", "awake_min", "sleep_stress", "bb_change"]
    short_names = {
        "hrv": "HRV",
        "rhr": "RHR",
        "score": "Score",
        "rem_pct": "REM %",
        "deep_min": "Deep",
        "awake_min": "Awake",
        "sleep_stress": "Stress",
        "bb_change": "BB+",
    }
    lags = [0, 1] if kind == "night" else [1, 2, 3]
    rows = []
    for o in outcomes:
        for l in lags:
            c = cells.get(f"{l}:{o}")
            if not c:
                continue
            diff, ci, q, lab, unit = c
            d_val = _num(diff)
            if d_val is None or not ci or _num(ci[0]) is None or _num(ci[1]) is None:
                continue
            hw = (_num(ci[1]) - _num(ci[0])) / 2.0 or 1.0
            rows.append((o, l, d_val / hw, _num(q), lab, unit, d_val))
    if not rows:
        return ""
    present = [o for o in outcomes if any(r[0] == o for r in rows)]
    left, right, top, bottom = 10, 10, 22, 46
    pw, ph = w - left - right, h - top - bottom
    gw = pw / len(present)
    bw = gw / (len(lags) + 1)
    ymax = max(3.0, max(abs(r[2]) for r in rows) * 1.12)

    def Y(z: float) -> float:
        return top + ph * (1.0 - (z + ymax) / (2.0 * ymax))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Lagged effects across outcomes">',
        f'<text class="svg-muted" x="{left}" y="13" font-size="10">Effect / CI half-width (solid = q&lt;0.10 &amp; |bar|&gt;1; green = better, red = worse)</text>',
        f'<line class="svg-axis" x1="{left}" y1="{Y(0):.1f}" x2="{w - right}" y2="{Y(0):.1f}"/>',
    ]
    for z in (-1, 1):
        parts.append(f'<line class="svg-grid-dash" x1="{left}" y1="{Y(z):.1f}" x2="{w - right}" y2="{Y(z):.1f}"/>')
    parts.append(f'<text class="svg-muted" x="{w - right}" y="{Y(1) - 3:.1f}" font-size="9.5" text-anchor="end">CI edge</text>')

    for gi, o in enumerate(present):
        gx = left + gi * gw
        parts.append(f'<text class="svg-label" x="{gx + gw / 2:.1f}" y="{h - 28}" font-size="10.5" text-anchor="middle">{esc(short_names.get(o, o))}</text>')
        for li, l in enumerate(lags):
            r = next((r for r in rows if r[0] == o and r[1] == l), None)
            if r is None:
                continue
            z, q, diff, unit = r[2], r[3], r[6], r[5]
            x = gx + bw * (li + 0.5)
            sig = q is not None and q < 0.10 and abs(z) > 1.0
            good_hi = o in ("hrv", "score", "rem_pct", "deep_min", "bb_change")
            bcls = ("svg-good" if (diff > 0) == good_hi else "svg-bad") if sig else "svg-neutral"
            y0, y1 = Y(0), Y(z)
            q_txt = _fmt(q, 2)
            tip = f"{r[4]} lag {l}: {diff:+.1f}{unit} (q={q_txt})"
            parts.append(
                f'<rect class="{bcls}" x="{x:.1f}" y="{min(y0, y1):.1f}" width="{bw * 0.78:.1f}" '
                f'height="{max(abs(y1 - y0), 1.5):.1f}" opacity="{0.92 if sig else 0.34}" rx="2.5">'
                f"<title>{esc(tip)}</title></rect>"
            )
            parts.append(f'<text class="svg-muted" x="{x + bw * 0.39:.1f}" y="{h - 14}" font-size="9" text-anchor="middle">{"same" if l == 0 else "+" + str(l)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_hours_v3(hours, home, away, n_home, n_away, w: int = 640, h: int = 198) -> str:
    if not hours:
        return ""
    hi = max(max(home or [0]), max(away or [0])) * 1.18 or 1.0
    left, right, top, bottom = 36, 12, 22, 32
    pw, ph = w - left - right, h - top - bottom
    bw = pw / len(hours)
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Awake minutes by clock hour, home vs away">',
        f'<text class="svg-muted" x="{left}" y="13" font-size="10.5">Awake min/night by clock hour &middot; blue home (n={n_home}), amber away (n={n_away})</text>',
    ]
    for k in range(4):
        v = hi * k / 3
        yv = top + ph * (1 - k / 3)
        parts.append(f'<line class="svg-grid" x1="{left}" y1="{yv:.1f}" x2="{w - right}" y2="{yv:.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{left - 5}" y="{yv + 3.5:.1f}" font-size="9.5" text-anchor="end">{v:.0f}</text>')
    for i, hr in enumerate(hours):
        x = left + i * bw
        hv = _num(home[i]) or 0.0
        hh = ph * hv / hi
        parts.append(
            f'<rect class="svg-accent" x="{x + bw * 0.1:.1f}" y="{top + ph - hh:.1f}" width="{bw * 0.38:.1f}" height="{hh:.1f}" rx="2" opacity="0.88">'
            f"<title>{int(hr)}:00 home {hv:.1f} min</title></rect>"
        )
        if n_away and away and i < len(away):
            av = _num(away[i]) or 0.0
            ah = ph * av / hi
            parts.append(
                f'<rect class="svg-amber" x="{x + bw * 0.52:.1f}" y="{top + ph - ah:.1f}" width="{bw * 0.38:.1f}" height="{ah:.1f}" rx="2" opacity="0.85">'
                f"<title>{int(hr)}:00 away {av:.1f} min</title></rect>"
            )
        parts.append(f'<text class="svg-label" x="{x + bw / 2:.1f}" y="{h - 12}" font-size="10" text-anchor="middle">{int(hr)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_recipe_v3(items: list, w: int = 640) -> str:
    clean = []
    for it in items or []:
        if len(it) < 3:
            continue
        lab, g, q = _clean_text(it[0]), _num(it[1]), _num(it[2])
        if lab and g is not None:
            clean.append((lab, g, q))
    if not clean:
        return ""
    clean = sorted(clean, key=lambda t: -abs(t[1]))[:10]
    row_h = 24
    top, bottom = 22, 16
    left, right = 186, 44
    h = top + len(clean) * row_h + bottom
    pw = w - left - right
    gmax = max(1.0, max(abs(t[1]) for t in clean) * 1.15)
    x0 = left + pw / 2

    def X(g: float) -> float:
        return x0 + (pw / 2) * (g / gmax)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Effect size separating best and worst nights">',
        f'<text class="svg-muted" x="{left}" y="13" font-size="10.5">Effect size (Hedges g: higher on best nights &#8594;)</text>',
        f'<line class="svg-axis" x1="{x0:.1f}" y1="{top}" x2="{x0:.1f}" y2="{h - bottom}"/>',
    ]
    for i, (lab, g, q) in enumerate(clean):
        yc = top + i * row_h + row_h / 2
        sig = q is not None and q < 0.10
        cls = ("svg-good" if g > 0 else "svg-bad") if sig else "svg-neutral"
        xg = X(g)
        short_lab = lab if len(lab) <= 28 else lab[:26] + "..."
        parts.append(f'<text class="svg-label" x="{left - 8}" y="{yc + 3.5:.1f}" font-size="10.5" text-anchor="end">{esc(short_lab)}</text>')
        parts.append(
            f'<rect class="{cls}" x="{min(x0, xg):.1f}" y="{yc - 6.5:.1f}" width="{max(abs(xg - x0), 2):.1f}" height="13" rx="3" opacity="{0.88 if sig else 0.35}">'
            f"<title>{esc(lab)}: g={g:+.2f}, q={_fmt(q, 2)}</title></rect>"
        )
        lx = xg + 5 if g >= 0 else xg - 5
        anc = "start" if g >= 0 else "end"
        parts.append(f'<text class="svg-muted" x="{lx:.1f}" y="{yc + 3.5:.1f}" font-size="9.5" text-anchor="{anc}">{g:+.2f}</text>')
    parts.append("</svg>")
    return "".join(parts)


def chart_for(f: Finding) -> str:
    c = f.chart
    if not isinstance(c, dict):
        return ""
    t = c.get("type")
    if t == "lagbars":
        return svg_lagbars_v3(c.get("cells") or {}, c.get("kind", "day"))
    if t == "bins":
        bins = [b for b in (c.get("bins") or []) if (b.get("n") or 0) >= 3 and _num(b.get("mean")) is not None]
        if len(bins) < 3:
            return ""
        return svg_bars_v3(
            [str(b["bin"]) for b in bins],
            [b["mean"] for b in bins],
            [b.get("ci") for b in bins],
            [b.get("n") for b in bins],
            ylab=f"{c.get('ylab', '')} ({c.get('yunit', '')}) by {c.get('xlab', '')}",
        )
    if t == "regimes":
        d, v = c.get("dates") or [], c.get("values") or []
        if len(d) > 800:
            step = max(1, len(d) // 800)
            d, v = d[::step], v[::step]
        return svg_series_v3(
            d,
            v,
            segments=c.get("segments"),
            shifts=c.get("shifts"),
            ylab=f"{c.get('label', '')} ({c.get('unit', '')}), 7-day median; amber = regime means",
        )
    if t == "composite":
        d, v = c.get("dates") or [], c.get("values") or []
        if not d:
            return ""
        cutoff = (pd.Timestamp(d[-1]) - pd.Timedelta(days=240)).strftime("%Y-%m-%d")
        keep = [i for i, x in enumerate(d) if x >= cutoff]
        return svg_series_v3(
            [d[i] for i in keep],
            [v[i] for i in keep],
            line_cls="svg-line-accent",
            episodes=c.get("episodes"),
            ylab="Autonomic stress composite (z vs trailing 4 wks, last 8 mo)",
            thresholds=[(1.5, "svg-line-bad")],
        )
    if t == "weekly":
        return svg_series_v3(c.get("dates") or [], c.get("values") or [], line_cls="svg-line-good", ylab="Running miles per week")
    if t == "scatter":
        return svg_series_v3(c.get("dates") or [], c.get("values") or [], dot_cls="svg-amber", dots=True, ylab=c.get("label", ""))
    if t == "hours":
        return svg_hours_v3(c.get("hours") or [], c.get("home") or [], c.get("away") or [], c.get("n_home", 0), c.get("n_away", 0))
    if t == "dow":
        rows = c.get("rows") or []
        return svg_bars_v3(
            [r[0] for r in rows],
            [r[1] for r in rows],
            None,
            [r[2] for r in rows],
            ylab="Mean sleep score by wake day (clean home nights)",
        )
    if t == "bars_simple":
        return svg_bars_v3(c.get("labels") or [], c.get("values") or [], ylab=c.get("ylab", ""))
    if t == "recipe":
        return svg_recipe_v3(c.get("items") or [])
    return ""


# ------------------------------------------------------------------ Phone-first SVGs (360px viewBox, >=12px text)
def svg_sparkline_14d(
    dates: list[str],
    values: list[float | None],
    p10: float | None,
    med: float | None,
    p90: float | None,
    label: str,
    unit: str,
    hi_good: bool = True,
    nd: int = 0,
) -> str:
    """Minimalist 14-day sparkline without internal tiny text (labels live in HTML)."""
    w, h = 180, 44
    pad_l, pad_r, pad_t, pad_b = 6, 8, 6, 6
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    n = len(values)
    pts = [(i, _num(v)) for i, v in enumerate(values)]
    valid = [(i, v) for i, v in pts if v is not None]
    if len(valid) < 2:
        return f'<svg class="spark-svg" viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{esc(label)}"></svg>'

    all_v = [v for _, v in valid] + [b for b in (p10, med, p90) if b is not None]
    lo, hi = min(all_v), max(all_v)
    span = hi - lo or 1.0
    lo -= span * 0.14
    hi += span * 0.14

    X = lambda i: pad_l + pw * (i / max(n - 1, 1))
    Y = lambda v: pad_t + ph * (1.0 - (v - lo) / (hi - lo))

    last_i, last_v = valid[-1]
    dot_cls = "svg-accent"
    if p10 is not None and p90 is not None:
        if hi_good:
            dot_cls = "svg-good" if last_v >= p90 else "svg-bad" if last_v <= p10 else "svg-accent"
        else:
            dot_cls = "svg-good" if last_v <= p10 else "svg-bad" if last_v >= p90 else "svg-accent"

    aria = f"{label}: latest {_fmt(last_v, nd, unit)} on {dates[last_i]}"
    parts = [f'<svg class="spark-svg" viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{esc(aria)}">']
    if p10 is not None and p90 is not None:
        y_top, y_bot = Y(p90), Y(p10)
        parts.append(f'<rect class="svg-band" x="{pad_l}" y="{min(y_top, y_bot):.1f}" width="{pw}" height="{max(abs(y_bot - y_top), 2.0):.1f}" rx="3"/>')
    if med is not None:
        parts.append(f'<line class="svg-grid-dash" x1="{pad_l}" y1="{Y(med):.1f}" x2="{w - pad_r}" y2="{Y(med):.1f}"/>')

    segs: list[list[tuple[int, float]]] = []
    cur: list[tuple[int, float]] = []
    for i, v in valid:
        if cur and i - cur[-1][0] > 3:
            segs.append(cur)
            cur = []
        cur.append((i, v))
    if cur:
        segs.append(cur)
    for seg in segs:
        if len(seg) >= 2:
            d_str = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in seg)
            parts.append(f'<polyline class="svg-spark-line" points="{d_str}" fill="none" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>')
        else:
            i, v = seg[0]
            parts.append(f'<circle class="svg-accent" cx="{X(i):.1f}" cy="{Y(v):.1f}" r="2.2"/>')
    lx, ly = X(last_i), Y(last_v)
    parts.append(f'<circle class="{dot_cls}" cx="{lx:.1f}" cy="{ly:.1f}" r="6" opacity="0.22"/>')
    parts.append(f'<circle class="{dot_cls}" cx="{lx:.1f}" cy="{ly:.1f}" r="3.6"/>')
    parts.append("</svg>")
    return "".join(parts)


def svg_calendar_12w(df: pd.DataFrame, col: str = "score", weeks: int = 12) -> str:
    if df is None or not len(df) or col not in df:
        return ""
    end_dt = pd.Timestamp(df["date"].max()).normalize()
    grid_end = end_dt + pd.Timedelta(days=6 - end_dt.weekday())
    grid_start = grid_end - pd.Timedelta(days=weeks * 7 - 1)

    lookup: dict[pd.Timestamp, tuple[float | None, bool]] = {}
    sub = df[(df["date"] >= grid_start) & (df["date"] <= end_dt)]
    for _, r in sub.iterrows():
        lookup[pd.Timestamp(r["date"]).normalize()] = (_num(r.get(col)), bool(_num(r.get("away")) == 1))

    cell, gap = 21, 4
    step = cell + gap
    left, top = 40, 22
    w, h = 360, top + 7 * step + 4
    breaks = (65.0, 72.0, 80.0, 86.0)

    def level_cls(v: float | None) -> str:
        if v is None:
            return "cal-empty"
        if v < breaks[0]:
            return "cal-n2"
        if v < breaks[1]:
            return "cal-n1"
        if v < breaks[2]:
            return "cal-0"
        if v < breaks[3]:
            return "cal-p1"
        return "cal-p2"

    parts = [f'<svg class="cal-svg" viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="12-week sleep score rhythm">']
    for r_i, dlab in ((0, "Mon"), (2, "Wed"), (4, "Fri"), (6, "Sun")):
        y_mid = top + r_i * step + cell * 0.72
        parts.append(f'<text class="svg-muted" x="{left - 6}" y="{y_mid:.1f}" font-size="12" text-anchor="end">{dlab}</text>')

    last_m = None
    last_mx = -99
    for wk_i in range(weeks):
        col_x = left + wk_i * step
        mon_dt = grid_start + pd.Timedelta(days=wk_i * 7)
        if mon_dt.month != last_m and mon_dt <= end_dt:
            if col_x - last_mx >= 36:
                parts.append(f'<text class="svg-muted" x="{col_x}" y="14" font-size="12">{mon_dt.strftime("%b")}</text>')
                last_mx = col_x
            last_m = mon_dt.month
        for dow_i in range(7):
            d = mon_dt + pd.Timedelta(days=dow_i)
            if d > end_dt:
                continue
            y = top + dow_i * step
            val, away = lookup.get(d, (None, False))
            tip = f"{d.strftime('%b %-d (%a)')}: {_fmt(val, 0, ' pts')}" + (" (away)" if away else "")
            parts.append(f'<rect class="{level_cls(val)}" x="{col_x}" y="{y}" width="{cell}" height="{cell}" rx="4"><title>{esc(tip)}</title></rect>')
            if away:
                parts.append(f'<circle class="cal-away-dot" cx="{col_x + cell - 4:.1f}" cy="{y + 4:.1f}" r="2"/>')
    parts.append("</svg>")
    swatches = [("cal-n2", "<65"), ("cal-n1", "65\u201371"), ("cal-0", "72\u201379"), ("cal-p1", "80\u201385"), ("cal-p2", "86+")]
    leg = '<div class="cal-legend">' + "".join(f'<span class="cal-leg-item"><i class="swatch {c}"></i>{esc(l)}</span>' for c, l in swatches) + '<span class="cal-leg-item">dot = away</span></div>'
    return f'<div class="cal-block">{"".join(parts)}{leg}</div>'


def _compact_clock(hhmm: Any) -> str:
    m = re.match(r"^(\d{1,2}):(\d{2})$", _clean_text(hhmm).strip())
    if not m:
        return ""
    hr, mn = int(m.group(1)) % 24, int(m.group(2))
    suf = "a" if hr < 12 else "p"
    hr12 = hr % 12 or 12
    return f"{hr12}:{mn:02d}{suf}"


def svg_week_lollipop(dow_rows: list[dict]) -> str:
    rows = [r for r in (dow_rows or []) if _num(r.get("score")) is not None]
    if len(rows) < 7:
        return ""
    w, h = 360, 166
    left, right, top, bottom = 12, 12, 24, 44
    pw, ph = w - left - right, h - top - bottom
    scores = [float(r["score"]) for r in rows]
    y_lo = max(50.0, math.floor(min(scores) - 4))
    y_hi = min(100.0, math.ceil(max(scores) + 4))
    best_i = max(range(len(rows)), key=lambda i: scores[i])
    worst_i = min(range(len(rows)), key=lambda i: scores[i])
    mean_s = sum(scores) / len(scores)
    col_w = pw / len(rows)

    Y = lambda v: top + ph * (1.0 - (v - y_lo) / max(y_hi - y_lo, 1.0))
    base_y = top + ph

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Sleep score and bedtime by day of week">',
        f'<text class="svg-muted" x="{left}" y="14" font-size="12">Avg sleep score by night (typical bedtime below)</text>',
        f'<line class="svg-grid-dash" x1="{left}" y1="{Y(mean_s):.1f}" x2="{w - right}" y2="{Y(mean_s):.1f}"/>',
    ]
    for i, r in enumerate(rows):
        sc = float(r["score"])
        cx = left + (i + 0.5) * col_w
        cy = Y(sc)
        cls = "svg-good" if i == best_i else "svg-amber" if i == worst_i else "svg-accent"
        stroke_cls = "svg-line-good" if i == best_i else "svg-line-amber" if i == worst_i else "svg-line-accent"
        parts.append(f'<line class="{stroke_cls}" x1="{cx:.1f}" y1="{base_y:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" stroke-width="2.6" opacity="0.55"/>')
        parts.append(f'<circle class="{cls}" cx="{cx:.1f}" cy="{cy:.1f}" r="6.2"/>')
        parts.append(f'<text class="svg-label" x="{cx:.1f}" y="{cy - 10:.1f}" font-size="12" font-weight="700" text-anchor="middle">{sc:.0f}</text>')
        day = _clean_text(r.get("dow"))
        parts.append(f'<text class="svg-label" x="{cx:.1f}" y="{h - 26}" font-size="12" font-weight="600" text-anchor="middle">{esc(day)}</text>')
        bed = _compact_clock(r.get("bed"))
        if bed:
            parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{h - 9}" font-size="12" text-anchor="middle">{esc(bed)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_bedtime_cliff(bins: list[dict], slope_hi: float = 7.4, bend_hhmm: str = "") -> str:
    rows = [(b.get("bin"), _num(b.get("mean"))) for b in (bins or []) if _num(b.get("mean")) is not None]
    if len(rows) < 4:
        return ""
    w, h = 360, 152
    left, right, top, bottom = 34, 16, 24, 28
    pw, ph = w - left - right, h - top - bottom
    vals = [v for _, v in rows]
    lo = math.floor(min(vals) - 3)
    hi = math.ceil(max(vals) + 4)

    X = lambda i: left + pw * (i / max(len(rows) - 1, 1))
    Y = lambda v: top + ph * (1.0 - (v - lo) / max(hi - lo, 1.0))

    bend_short = _compact_clock(bend_hhmm) or "cliff"
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Sleep score by bedtime showing drop-off">',
        f'<text class="svg-muted" x="{left}" y="14" font-size="12">Sleep score by lights-out time</text>',
    ]
    for v in (round(lo + (hi - lo) * 0.15), round((lo + hi) / 2), round(hi - (hi - lo) * 0.15)):
        yv = Y(v)
        parts.append(f'<line class="svg-grid" x1="{left}" y1="{yv:.1f}" x2="{w - right}" y2="{yv:.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{left - 6}" y="{yv + 4:.1f}" font-size="12" text-anchor="end">{v:.0f}</text>')

    bend_idx = next((i for i, (lbl, _) in enumerate(rows) if "23:30" in str(lbl) or "00:00" in str(lbl)), len(rows) // 2)
    bx = X(bend_idx)
    by = Y(rows[bend_idx][1])
    parts.append(f'<line class="svg-line-amber" x1="{bx:.1f}" y1="{top}" x2="{bx:.1f}" y2="{top + ph}" stroke-dasharray="4 3" stroke-width="1.5"/>')

    poly = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, (_, v) in enumerate(rows))
    parts.append(f'<polyline class="svg-line-accent" points="{poly}" fill="none" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>')
    for i, (lbl, v) in enumerate(rows):
        if i == bend_idx:
            continue
        cls = "svg-bad" if i > bend_idx else "svg-accent"
        parts.append(f'<circle class="{cls}" cx="{X(i):.1f}" cy="{Y(v):.1f}" r="3.8"/>')

    parts.append(f'<circle class="svg-amber" cx="{bx:.1f}" cy="{by:.1f}" r="6" stroke="var(--surface)" stroke-width="2"/>')
    cliff_lbl = f"{bend_short} cliff" if bend_short != "cliff" else "Bedtime cliff"
    parts.append(f'<text class="svg-label" x="{bx - 8:.1f}" y="{by - 11:.1f}" font-size="12" font-weight="700" text-anchor="end">{esc(cliff_lbl)}</text>')
    parts.append(f'<text class="svg-bad" x="{left + 6:.1f}" y="{top + ph - 10:.1f}" font-size="12" font-weight="600" text-anchor="start">-{slope_hi:.1f} pts/hr past {esc(bend_short)}</text>')

    tick_map = {0: str(rows[0][0]), 2: str(rows[min(2, len(rows) - 1)][0]), bend_idx: str(rows[bend_idx][0]), len(rows) - 1: str(rows[-1][0])}
    for idx, tlab in tick_map.items():
        if 0 <= idx < len(rows):
            anc = "start" if idx == 0 else "end" if idx == len(rows) - 1 else "middle"
            parts.append(f'<text class="svg-muted" x="{X(idx):.1f}" y="{h - 7}" font-size="12" text-anchor="{anc}">{esc(tlab)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_run_rebound_steps(rec_data: dict) -> str:
    buckets = (rec_data or {}).get("buckets") or []
    by_b = {b.get("bucket"): b for b in buckets}
    lag2 = ((rec_data or {}).get("long_lag2_hrv") or {}).get("diff")
    items: list[tuple[str, float, str]] = []
    for key, fallback_lab in (("short", "Short"), ("medium", "Medium"), ("long", "Long")):
        b = by_b.get(key) or {}
        d = _num((b.get("effects_vs_no_run") or {}).get("hrv_dev", {}).get("diff"))
        lab = _clean_text(b.get("label")) or fallback_lab
        if len(lab) > 12:
            lab = fallback_lab
        if d is not None:
            cls = "svg-amber" if key == "long" else "svg-accent"
            items.append((lab, d, cls))
    if _num(lag2) is not None:
        items.append(("Night +2", float(lag2), "svg-good"))
    if len(items) < 3:
        return ""

    w, h = 360, 152
    left, right, top, bottom = 14, 14, 24, 34
    pw, ph = w - left - right, h - top - bottom
    vals = [x[1] for x in items] + [0.0]
    lo, hi = min(vals) - 2.8, max(vals) + 2.4
    Y = lambda v: top + ph * (1.0 - (v - lo) / max(hi - lo, 1.0))
    y0 = Y(0.0)
    col_w = pw / len(items)
    bw = min(col_w * 0.56, 46.0)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Next-night HRV change by run distance and Night +2 rebound">',
        f'<text class="svg-muted" x="{left}" y="15" font-size="12">Overnight HRV vs rest days (ms)</text>',
        f'<line class="svg-axis" x1="{left}" y1="{y0:.1f}" x2="{w - right}" y2="{y0:.1f}"/>',
    ]
    if len(items) == 4:
        div_x = left + 3 * col_w
        parts.append(f'<line class="svg-grid-dash" x1="{div_x:.1f}" y1="{top}" x2="{div_x:.1f}" y2="{top + ph}"/>')
    for i, (lab, v, cls) in enumerate(items):
        cx = left + (i + 0.5) * col_w
        x0 = cx - bw / 2
        yv = Y(v)
        parts.append(f'<rect class="{cls}" x="{x0:.1f}" y="{min(y0, yv):.1f}" width="{bw:.1f}" height="{max(abs(yv - y0), 3.0):.1f}" rx="4" opacity="0.88"/>')
        v_y = yv - 6 if v >= 0 else yv + 14
        parts.append(f'<text class="svg-label" x="{cx:.1f}" y="{v_y:.1f}" font-size="12" font-weight="700" text-anchor="middle">{v:+.1f}</text>')
        parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{h - 10}" font-size="12" text-anchor="middle">{esc(lab)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_16w_miles(weekly: list[dict], plan_weeks: list[dict]) -> str:
    hist = [(r.get("week_start"), _num(r.get("miles")) or 0.0, bool(r.get("partial"))) for r in (weekly or [])]
    plan = [(wk.get("start"), _num(wk.get("target_miles")) or 0.0, bool(wk.get("is_current")), bool(wk.get("is_cutback"))) for wk in (plan_weeks or [])]
    cur_done = {a: b for a, b, p in hist if p}
    hist = [x for x in hist if not x[2]][-10:]
    plan = plan[:6]
    rows = [("h", a, b, False, False) for a, b, _ in hist] + [("p", a, b, c, d) for a, b, c, d in plan]
    if len(rows) < 4:
        return ""
    w, h = 360, 106
    left, right, top, bottom = 28, 10, 20, 22
    pw, ph = w - left - right, h - top - bottom
    hi = max(max(r[2] for r in rows) * 1.15, 10.0)
    bw = pw / len(rows)
    Y = lambda v: top + ph * (1.0 - v / hi)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="16-week running mileage: past 10 weeks and next 6 planned">',
        f'<text class="svg-muted" x="{left}" y="14" font-size="12">Miles/week: last {len(hist)} wks vs next {len(plan)} planned</text>',
        f'<line class="svg-grid" x1="{left}" y1="{Y(0):.1f}" x2="{w - right}" y2="{Y(0):.1f}"/>',
        f'<line class="svg-grid" x1="{left}" y1="{Y(hi):.1f}" x2="{w - right}" y2="{Y(hi):.1f}"/>',
        f'<text class="svg-muted" x="{left - 5}" y="{Y(0) + 4:.1f}" font-size="12" text-anchor="end">0</text>',
        f'<text class="svg-muted" x="{left - 5}" y="{Y(hi) + 9:.1f}" font-size="12" text-anchor="end">{hi:.0f}</text>',
    ]
    split_x = left + len(hist) * bw
    parts.append(f'<line class="svg-grid-dash" x1="{split_x:.1f}" y1="{top}" x2="{split_x:.1f}" y2="{top + ph}"/>')
    last_m = ""
    last_mx = -99.0
    for i, (kind, wk, mi, cur, cut) in enumerate(rows):
        x0 = left + i * bw + bw * 0.14
        bwid = max(bw * 0.72, 4.0)
        yv = Y(mi)
        bh = max(top + ph - yv, 1.5 if mi > 0 else 0.0)
        if kind == "h":
            parts.append(f'<rect class="svg-accent" x="{x0:.1f}" y="{yv:.1f}" width="{bwid:.1f}" height="{bh:.1f}" rx="2.5" opacity="0.85"/>')
        else:
            sty = "fill:var(--accent-soft);stroke:var(--accent);stroke-width:1.8" if cur else ("fill:none;stroke:var(--muted);stroke-width:1.3;stroke-dasharray:2 2" if cut else "fill:none;stroke:var(--accent);stroke-width:1.4;stroke-dasharray:3 2")
            parts.append(f'<rect style="{sty}" x="{x0:.1f}" y="{yv:.1f}" width="{bwid:.1f}" height="{bh:.1f}" rx="2.5"/>')
            if cur and cur_done.get(wk):
                dv = cur_done[wk]
                parts.append(f'<rect class="svg-accent" x="{x0:.1f}" y="{Y(dv):.1f}" width="{bwid:.1f}" height="{max(top + ph - Y(dv), 2):.1f}" rx="2.5"/>')
        ym = str(wk)[:7]
        if ym != last_m and (x0 - last_mx) >= 54:
            last_m = ym
            last_mx = x0
            parts.append(f'<text class="svg-muted" x="{x0 + bwid / 2:.1f}" y="{h - 6}" font-size="12" text-anchor="middle">{esc(_fmt_date(wk, "%b"))}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_80_20_bar(easy: float, steady: float, hard: float) -> str:
    tot = (easy or 0.0) + (steady or 0.0) + (hard or 0.0)
    if tot <= 0:
        return ""
    w, h = 360, 72
    left, right = 10, 10
    pw = w - left - right
    segs = [("Easy", easy, "var(--good)"), ("Steady", steady, "var(--teal)"), ("Hard", hard, "var(--bad)")]
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Running time by heart-rate zone vs 80/20 target">',
        f'<text class="svg-muted" x="{left}" y="14" font-size="12">Effort mix: {100 * easy / tot:.0f}% easy \u00b7 {100 * steady / tot:.0f}% steady \u00b7 {100 * hard / tot:.0f}% hard</text>',
    ]
    x = left
    tx = left + pw * 0.80
    for lab, v, col in segs:
        wd = pw * (v / tot)
        parts.append(f'<rect x="{x:.1f}" y="22" width="{max(wd, 0):.1f}" height="24" fill="{col}" opacity="0.88" rx="2"/>')
        if wd > 36:
            lbl_x = x + wd / 2
            if x < tx < x + wd and abs(lbl_x - tx) < 34:
                lbl_x = (x + tx) / 2
            parts.append(f'<text x="{lbl_x:.1f}" y="38.5" font-size="12" font-weight="700" text-anchor="middle" fill="#fff">{100 * v / tot:.0f}%</text>')
        x += wd
    parts.append(f'<line x1="{tx:.1f}" y1="18" x2="{tx:.1f}" y2="52" stroke="var(--ink)" stroke-width="1.8" stroke-dasharray="3 2"/>')
    parts.append(f'<text class="svg-muted" x="{tx:.1f}" y="66" font-size="12" text-anchor="end">80% easy target</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_stress_diverging(rows: list[tuple[str, float, str]]) -> str:
    """Horizontal diverging bars on next-night sleep stress change."""
    if not rows:
        return ""
    row_h = 28
    top, bottom = 26, 12
    label_x = 104
    plot_left, right = 152, 46
    w = 360
    h = top + len(rows) * row_h + bottom
    pw = w - plot_left - right
    neg_max = max(2.8, max((-v for _, v, _ in rows if v < 0), default=2.0) * 1.15)
    pos_max = max(3.0, max((v for _, v, _ in rows if v > 0), default=3.0) * 1.15)
    x0 = plot_left + pw * (neg_max / (neg_max + pos_max))

    def X(val: float) -> float:
        return x0 + (val / (pos_max if val >= 0 else neg_max)) * ((w - right - x0) if val >= 0 else (x0 - plot_left))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Next-night sleep stress shift by daytime factor">',
        f'<text class="svg-muted" x="{x0:.1f}" y="15" font-size="12" text-anchor="middle">\u2190 calmer \u00b7 more wired \u2192</text>',
        f'<line class="svg-axis" x1="{x0:.1f}" y1="{top}" x2="{x0:.1f}" y2="{h - bottom}"/>',
    ]
    for i, (lab, v, cls) in enumerate(rows):
        yc = top + i * row_h + row_h / 2
        xv = X(v)
        parts.append(f'<text class="svg-label" x="{label_x}" y="{yc + 4:.1f}" font-size="12" text-anchor="end">{esc(lab)}</text>')
        parts.append(f'<rect class="{cls}" x="{min(x0, xv):.1f}" y="{yc - 7:.1f}" width="{max(abs(xv - x0), 3):.1f}" height="14" rx="3" opacity="0.88"/>')
        lx = xv + 5 if v >= 0 else xv - 5
        anc = "start" if v >= 0 else "end"
        parts.append(f'<text class="svg-muted" x="{lx:.1f}" y="{yc + 4:.1f}" font-size="12" font-weight="600" text-anchor="{anc}">{v:+.1f}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_travel_clean(curve: list[dict]) -> str:
    pts = []
    for c in curve or []:
        k = _num(c.get("k"))
        hv = _num(c.get("hrv"))
        if k is not None and 0 <= int(k) <= 5 and hv is not None:
            pts.append((int(k), hv))
    if len(pts) < 3:
        return ""
    pts.sort(key=lambda t: t[0])
    w, h = 360, 144
    left, right, top, bottom = 36, 18, 24, 28
    pw, ph = w - left - right, h - top - bottom
    vals = [p[1] for p in pts] + [0.0]
    y_lo, y_hi = min(vals) - 1.8, max(vals) + 2.0
    k_min, k_max = pts[0][0], pts[-1][0]
    X = lambda k: left + pw * (k - k_min) / max(k_max - k_min, 1)
    Y = lambda v: top + ph * (1.0 - (v - y_lo) / max(y_hi - y_lo, 1.0))

    y0 = Y(0.0)
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Overnight HRV recovery over first 5 nights home">',
        f'<text class="svg-muted" x="{left}" y="15" font-size="12">Overnight HRV vs pre-trip normal (ms)</text>',
        f'<line class="svg-grid-dash" x1="{left}" y1="{y0:.1f}" x2="{w - right}" y2="{y0:.1f}"/>',
        f'<text class="svg-muted" x="{left + 4}" y="{y0 - 6:.1f}" font-size="12" text-anchor="start">pre-trip normal</text>',
    ]
    poly = " ".join(f"{X(k):.1f},{Y(hv):.1f}" for k, hv in pts)
    parts.append(f'<polyline class="svg-line-accent" points="{poly}" fill="none" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>')
    for k, hv in pts:
        cx, cy = X(k), Y(hv)
        cls = "svg-good" if hv >= -1.0 else "svg-amber"
        parts.append(f'<circle class="{cls}" cx="{cx:.1f}" cy="{cy:.1f}" r="5"/>')
        lbl_y = cy + 16 if (k in (0, 2) and hv < -2.0) else cy - 9
        parts.append(f'<text class="svg-label" x="{cx:.1f}" y="{lbl_y:.1f}" font-size="12" font-weight="600" text-anchor="middle">{hv:+.1f}</text>')
        klab = "Home" if k == 0 else f"+{k}n"
        parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{h - 7}" font-size="12" text-anchor="middle">{klab}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_humidity_bars(dry_pct: float, humid_pct: float) -> str:
    w, h = 360, 108
    left, right, top = 128, 52, 24
    pw = w - left - right
    hi = max(dry_pct, humid_pct, 5.0) * 1.15
    rows = [("Dry (<60\u00b0F dew)", dry_pct, "svg-good"), ("Humid (60\u00b0F+)", humid_pct, "svg-amber")]
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Second-half heart-rate drift on 40+ min runs">',
        '<text class="svg-muted" x="8" y="15" font-size="12">2nd-half HR drift on 40+ min runs</text>',
    ]
    for i, (lab, v, cls) in enumerate(rows):
        yc = top + i * 36 + 18
        bw = max(4.0, pw * (v / hi))
        parts.append(f'<text class="svg-label" x="{left - 8}" y="{yc + 4:.1f}" font-size="12" text-anchor="end">{esc(lab)}</text>')
        parts.append(f'<rect class="{cls}" x="{left}" y="{yc - 9:.1f}" width="{bw:.1f}" height="18" rx="4" opacity="0.88"/>')
        parts.append(f'<text class="svg-label" x="{left + bw + 7:.1f}" y="{yc + 4:.1f}" font-size="12" font-weight="700">{v:.1f}%</text>')
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ HTML components
def _conf_chip(conf: str) -> str:
    label = {
        "high": "high",
        "medium": "medium",
        "lead": "lead",
        "null": "no effect",
        "info": "context",
    }.get(conf, conf)
    cls = conf if conf in ("high", "medium", "lead", "null", "info") else "info"
    return f'<span class="chip chip-{cls}">{esc(label)}</span>'


def _n_badge(f: Finding) -> str:
    if f.n_text:
        return f'<span class="chip chip-muted">{esc(f.n_text)}</span>'
    if f.effect and not _is_missing(f.effect.n_exp):
        if not _is_missing(f.effect.n_ctl):
            return f'<span class="chip chip-muted">n={int(f.effect.n_exp)} vs {int(f.effect.n_ctl)}</span>'
        return f'<span class="chip chip-muted">n={int(f.effect.n_exp)}</span>'
    return ""


_SENT_SPLIT = re.compile(r"(?<=[a-z0-9)%\]])\.\s+(?=[A-Z(])")
_BOILER = (re.compile(r",? both measured against your own surrounding 5-week baseline"),
           re.compile(r" relative to your own baseline"),
           re.compile(r"\s*\(raw averages [^)]*\)"))


def _lede(f: Finding) -> str:
    """Short plain-English takeaway: module-provided lede, else the first sentence minus baseline boilerplate."""
    if f.extra.get("lede"):
        return _clean_text(f.extra["lede"])
    t = _clean_text(f.text)
    for rx in _BOILER:
        t = rx.sub("", t)
    first = _SENT_SPLIT.split(t, maxsplit=1)[0].strip()
    if len(first) > 260:
        cut = first[:240].rsplit(" ", 1)[0]
        first = cut.rstrip(",;:") + "…"
    return first if first.endswith((".", "…", ")")) else first + "."


def _finding_card(f: Finding, show_module: bool = True, include_chart: bool = True, compact: bool = False) -> str:
    dir_cls = f"dir-{f.direction}" if f.direction in ("good", "bad", "neutral") else "dir-neutral"
    mod_tag = f'<span class="mod-pill">{esc_vis(MODULE_LABELS.get(f.module, f.module))}</span>' if show_module else ""
    chips = f'<div class="card-meta">{mod_tag}{_conf_chip(f.confidence)}{_n_badge(f)}</div>'
    ch = chart_for(f) if include_chart else ""
    lede = _lede(f)
    full = _clean_text(f.text)
    stats_html = (f'<details class="num-details"><summary>See the numbers</summary><p class="full-text">{esc_vis(full)}</p></details>'
                  if full and full != lede else "")
    det_html = ""
    if f.details:
        items = "".join(f"<li>{esc_vis(d)}</li>" for d in f.details[:40])
        det_html = f'<details class="num-details"><summary>Breakdown ({len(f.details)})</summary><ul class="num-list">{items}</ul></details>'
    return (
        f'<article class="card {dir_cls}{" compact" if compact else ""}">'
        f"{chips}"
        f"<h3>{esc_vis(f.extra.get('plain_title') or f.title)}</h3>"
        f'<p class="lede">{esc_vis(lede)}</p>'
        + (f'<div class="chart">{ch}</div>' if ch else "")
        + stats_html
        + det_html
        + "</article>"
    )


def _vital_range_row(m: dict) -> str:
    lab = _clean_text(m.get("label") or m.get("key"))
    if m.get("key") == "hrv":
        lab = "Overnight HRV"
    unit = _clean_text(m.get("unit"))
    val = _num(m.get("value"))
    usual = _num(m.get("usual"))
    p10 = _num(m.get("p10"))
    p90 = _num(m.get("p90"))
    status = _clean_text(m.get("status")).lower()
    scls = status if status in ("better", "normal", "off") else "normal"
    slabel = {"better": "Strong", "normal": "Normal", "off": "Off"}.get(scls, "Normal")
    nd = 1 if (unit in ("h", "/min") or m.get("key") in ("in_bed_h", "resp_avg")) else 0
    u_sp = (" " + unit) if (unit and not unit.startswith("/")) else unit
    val_s = _fmt(val, nd, u_sp)
    usu_s = _fmt(usual, nd, u_sp)

    bar_html = ""
    if val is not None and p10 is not None and p90 is not None and p90 > p10:
        span = p90 - p10
        lo = min(p10 - span * 0.45, val - span * 0.12)
        hi = max(p90 + span * 0.45, val + span * 0.12)
        denom = max(hi - lo, 1e-6)
        pct = lambda x: max(2.0, min(98.0, 100.0 * (x - lo) / denom))
        b_left = pct(p10)
        b_width = max(4.0, pct(p90) - b_left)
        v_pos = pct(val)
        u_pos = pct(usual) if usual is not None else None
        tick = f'<span class="vbar-usual" style="left:{u_pos:.1f}%"></span>' if u_pos is not None else ""
        bar_html = (
            '<div class="vbar-track">'
            f'<span class="vbar-band" style="left:{b_left:.1f}%;width:{b_width:.1f}%"></span>'
            f"{tick}"
            f'<span class="vbar-dot dot-{scls}" style="left:{v_pos:.1f}%"></span>'
            "</div>"
        )
    norm_txt = (
        f"Usual {usu_s} (normal {_fmt(p10, nd)}{EN_DASH}{_fmt(p90, nd)}{u_sp})"
        if (p10 is not None and p90 is not None)
        else f"Usual {usu_s}"
    )
    return (
        '<div class="vital-row">'
        '<div class="vital-top">'
        f'<span class="vital-lab">{esc(lab)}</span>'
        '<span class="vital-right">'
        f'<strong class="vital-val">{esc(val_s)}</strong>'
        f'<span class="vital-badge badge-{scls}">{esc(slabel)}</span>'
        "</span></div>"
        f"{bar_html}"
        f'<div class="vital-sub">{esc(norm_txt)}</div>'
        "</div>"
    )


def _today_action_text(today: dict, sick_info: dict, train_ctx: dict | None, rhythm_ctx: dict | None) -> str:
    plan_today = ((train_ctx or {}).get("plan") or {}).get("today") or {}
    do_txt = _clean_text(plan_today.get("do"))
    if do_txt:
        do_txt = re.sub(r"\bsick check reads LIKELY\b", "morning check flags strain", do_txt)
        do_txt = re.sub(r"\bsick check reads WATCH\b", "morning check reads watch", do_txt)
        do_txt = re.sub(r"\b(?:is|reads)\s+CLEAR\b", "is clear", do_txt)
        do_txt = re.sub(r"\bif CLEAR\b", "if clear", do_txt)
        do_txt = _humanize_visible(do_txt)
    else:
        tonight = [t for t in (today.get("tonight") or []) if _clean_text(t)]
        do_txt = _humanize_visible(" ".join(tonight[:2])) if tonight else _humanize_visible(sick_info.get("advice"))
    bed = ((rhythm_ctx or {}).get("targets") or {}).get("bed")
    if bed and "lights-out" not in do_txt.lower() and "lights out" not in do_txt.lower():
        do_txt = f"{do_txt.rstrip('.')}. Aim for lights out by {_fmt_clock_12h(bed)}."
    elif bed:
        do_txt = do_txt.replace("early lights-out", f"lights out by {_fmt_clock_12h(bed)}")
    return do_txt


def _render_hero_today(
    df: pd.DataFrame,
    rec_ctx: dict | None,
    train_ctx: dict | None = None,
    rhythm_ctx: dict | None = None,
) -> str:
    today = (rec_ctx or {}).get("today") if isinstance(rec_ctx, dict) else None
    if not isinstance(today, dict) or not today.get("metrics"):
        today = _fallback_today(df)
    is_fb = bool(today.get("_fallback"))
    band = _clean_text(today.get("band"))
    bcls = _band_class(band)
    debt = _num(today.get("debt"))
    ntc = _num(today.get("nights_to_clear"))
    off_n = today.get("last_night_off")
    date_str = _fmt_date(today.get("date"))
    sick_info = _parse_sick_text(today.get("sick"))

    # Status-first headline
    if sick_info["level"] == "likely":
        headline = "Take it easy today"
    elif band == "depleted":
        headline = "Prioritize rest today"
    elif band == "strained" or sick_info["level"] == "watch":
        headline = "Go easy today"
    elif band == "recovered":
        headline = "Ready for full training"
    elif band == "fine":
        headline = "Steady day ahead"
    else:
        headline = "Last night's snapshot" if is_fb else "Today's check-in"

    # Muted status badges
    pills: list[str] = []
    badge_bits = []
    if sick_info["label"]:
        badge_bits.append(sick_info["label"])
    if off_n is not None and int(off_n) > 0:
        badge_bits.append(f"{int(off_n)} of 5 signals off")
    elif band:
        badge_bits.append(band.capitalize())
    if badge_bits:
        pcls = "warn" if (sick_info["level"] in ("likely", "watch") or bcls in ("strained", "depleted")) else "good"
        pills.append(f'<span class="stat-pill {pcls}">{esc(" \u00b7 ".join(badge_bits))}</span>')
    if ntc is not None:
        if ntc <= 0:
            pills.append('<span class="stat-pill good">Recovered</span>')
        else:
            n_int = int(round(ntc))
            pills.append(f'<span class="stat-pill neutral">~{n_int} {"night" if n_int == 1 else "nights"} to recover</span>')
    if debt is not None:
        pills.append(f'<span class="stat-pill neutral">Strain {round(debt):.0f}/100</span>')

    action_txt = _today_action_text(today, sick_info, train_ctx, rhythm_ctx)
    action_html = (
        f'<div class="today-action"><div class="eyebrow">Today&#x27;s call</div><p>{esc_vis(action_txt)}</p></div>'
        if action_txt
        else ""
    )

    # 4 clean vital range-bar rows
    by_key = {m.get("key"): m for m in (today.get("metrics") or []) if m.get("key")}
    vital_keys = ("hrv", "rhr", "sleep_stress", "in_bed_h")
    vital_rows = [_vital_range_row(by_key[k]) for k in vital_keys if k in by_key]
    if not vital_rows:
        vital_rows = [_vital_range_row(m) for m in (today.get("metrics") or [])[:4]]
    vitals_html = f'<div class="vital-list">{"".join(vital_rows)}</div>' if vital_rows else ""

    # Calendar context (avoid contradicting Training's late-evening check)
    cal_line = _clean_text(today.get("calendar"))
    cal_note_train = _clean_text(((train_ctx or {}).get("plan") or {}).get("calendar_note")).lower()
    if cal_line and "no late-evening events" in cal_note_train:
        cal_line = re.sub(r"\s*\(evening event scheduled\)", "", cal_line).strip()
    cal_html = f'<div class="ctx-strip"><span class="ctx-cal">{esc_vis(cal_line)}</span></div>' if cal_line else ""

    return (
        '<section id="today" class="sec">'
        '<div class="hero card">'
        f'<div class="eyebrow">TODAY &middot; {esc(date_str)}</div>'
        f'<h1 class="hero-headline band-text-{esc(bcls)}">{esc(headline)}</h1>'
        f'<div class="hero-pills">{"".join(pills)}</div>'
        f"{action_html}"
        f"{vitals_html}"
        f"{cal_html}"
        "</div></section>"
    )


def _render_sparklines(df: pd.DataFrame) -> str:
    if df is None or not len(df):
        return ""
    end_dt = pd.Timestamp(df["date"].max())
    last30 = df[df["date"] > end_dt - pd.Timedelta(days=30)].copy()
    clean_mask = df["clean_home"].astype(bool) if "clean_home" in df else pd.Series(True, index=df.index)
    base = df[clean_mask & (df["date"] > end_dt - pd.Timedelta(days=365))]
    if len(base) < 30:
        base = df[clean_mask]

    specs = [
        ("hrv", "Overnight HRV", " ms", True, 0),
        ("rhr", "Resting HR", " bpm", False, 0),
        ("score", "Sleep score", "", True, 0),
        ("sleep_stress", "Sleep stress", "", False, 0),
        ("in_bed_h", "Time in bed", " h", True, 1),
    ]
    dates = last30["date"].dt.strftime("%Y-%m-%d").tolist()
    tiles = []
    for col, label, unit, hi_good, nd in specs:
        if col not in df:
            continue
        vals = [_num(v) for v in last30[col].tolist()]
        valid = [v for v in vals if v is not None]
        latest = valid[-1] if valid else None
        s = base[col].dropna() if col in base else pd.Series(dtype=float)
        p10 = _num(s.quantile(0.10)) if len(s) >= 10 else None
        med = _num(s.median()) if len(s) >= 5 else None
        p90 = _num(s.quantile(0.90)) if len(s) >= 10 else None
        svg = svg_sparkline(dates, vals, p10, med, p90, label, unit, hi_good=hi_good, nd=nd)
        band_txt = f"normal {_fmt(p10, nd)}{EN_DASH}{_fmt(p90, nd)}{unit}" if (p10 is not None and p90 is not None) else ""
        tiles.append(
            f'<div class="spark-card">'
            f'<div class="spark-top"><span class="spark-lab">{esc(label)}</span><strong class="spark-val">{esc(_fmt(latest, nd, unit))}</strong></div>'
            f"{svg}"
            f'<div class="spark-foot">{esc(band_txt)}</div>'
            f"</div>"
        )
    if not tiles:
        return ""
    return (
        '<section id="sparklines" class="sec">'
        '<div class="sec-head"><h2>Last 30 nights</h2><span class="sec-note">Shaded band = your p10&#8211;p90 clean-home normal</span></div>'
        f'<div class="spark-grid">{"".join(tiles)}</div>'
        "</section>"
    )


def _render_top_findings(head: list[Finding]) -> str:
    if not head:
        return ""
    cards = "".join(_finding_card(f, show_module=True, include_chart=False) for f in head)
    return (
        '<section id="top-findings" class="sec">'
        '<div class="sec-head"><h2>Top findings</h2><span class="sec-note">Highest-confidence signals across your data</span></div>'
        f"{cards}</section>"
    )


def _render_life_and_body(findings: list[Finding], ctx: dict) -> str:
    rhythm_ctx = _ctx_ok(ctx, "rhythm")
    travel_ctx = _ctx_ok(ctx, "travel")
    weather_ctx = _ctx_ok(ctx, "weather")
    cal_ctx = _ctx_ok(ctx, "calendar_load")

    life_mods = ("calendar_load", "weather", "travel", "rhythm")
    has_ideal_sec = bool(rhythm_ctx and rhythm_ctx.get("ideal_week"))
    life_findings = [
        f for f in findings
        if f.module in life_mods
        and f.confidence != "null"
        and not (has_ideal_sec and f.module == "rhythm" and "ideal" in f.title.lower())
    ]
    life_findings.sort(key=lambda f: (life_mods.index(f.module), -f.rank))

    charts_html = []
    if rhythm_ctx and rhythm_ctx.get("dow"):
        svg = svg_week_rhythm(rhythm_ctx["dow"])
        if svg:
            charts_html.append(f'<div class="card chart-card"><div class="chart-title">Weekly rhythm</div><div class="chart">{svg}</div></div>')

    if travel_ctx and travel_ctx.get("curve"):
        svg = svg_travel_rebound(travel_ctx["curve"])
        if svg:
            trips_det = ""
            trips = travel_ctx.get("trips") or []
            if trips:
                t_items = "".join(
                    f"<li>{esc(t.get('start'))} {EN_DASH} {esc(t.get('end'))} ({esc(t.get('kind'))}, "
                    f"{_fmt(t.get('nights'), 0)} n): HRV k1-3 {_fmt(t.get('hrv_k1_3'), 1, ' ms', sign=True)}, "
                    f"rebound {('>10' if (_num(t.get('rebound')) or 0) > 10 else _fmt(t.get('rebound'), 0))} n</li>"
                    for t in trips[-12:][::-1]
                )
                trips_det = f'<details class="num-details"><summary>Recent trips ({len(trips)})</summary><ul class="num-list">{t_items}</ul></details>'
            charts_html.append(f'<div class="card chart-card"><div class="chart-title">Travel rebound curve</div><div class="chart">{svg}</div>{trips_det}</div>')

    if weather_ctx and weather_ctx.get("dew_bins"):
        svg = svg_weather_bins(weather_ctx["dew_bins"], "Run economy vs 60-day normal (%) by dew point")
        if svg:
            extra_wx = ""
            if weather_ctx.get("temp_bins"):
                tsvg = svg_weather_bins(weather_ctx["temp_bins"], "Run economy vs 60-day normal (%) by temperature")
                if tsvg:
                    extra_wx = f'<details class="num-details"><summary>By air temperature</summary><div class="chart">{tsvg}</div></details>'
            charts_html.append(f'<div class="card chart-card"><div class="chart-title">Weather &amp; running economy</div><div class="chart">{svg}</div>{extra_wx}</div>')

    if cal_ctx and cal_ctx.get("weekly"):
        svg = svg_calendar_weekly(cal_ctx["weekly"])
        if svg:
            charts_html.append(f'<div class="card chart-card"><div class="chart-title">Calendar load (last 26 weeks)</div><div class="chart">{svg}</div></div>')

    if not charts_html and not life_findings:
        return ""

    cards_html = "".join(_finding_card(f, show_module=True, include_chart=True) for f in life_findings)
    return (
        '<section id="life-body" class="sec">'
        '<div class="sec-head"><h2>Your life &amp; your body</h2><span class="sec-note">Calendar, local weather, travel, and weekly rhythm</span></div>'
        f'{"".join(charts_html)}{cards_html}'
        "</section>"
    )


def _render_ideal_week(rhythm_ctx: dict | None) -> str:
    if not rhythm_ctx or not rhythm_ctx.get("ideal_week"):
        return ""
    targets = rhythm_ctx.get("targets") or {}
    chips = []
    if not _is_missing(targets.get("bed")):
        chips.append(f'<span class="target-chip">Lights out <strong>{esc(targets["bed"])}</strong></span>')
    if not _is_missing(targets.get("bed_ceiling")):
        chips.append(f'<span class="target-chip target-warn">Hard ceiling <strong>{esc(targets["bed_ceiling"])}</strong></span>')
    if _num(targets.get("in_bed_h")) is not None:
        chips.append(f'<span class="target-chip">Time in bed <strong>{_fmt(targets["in_bed_h"], 1, " h")}</strong></span>')

    rows = []
    for r in rhythm_ctx["ideal_week"]:
        day = _clean_text(r.get("day")) or EN_DASH
        run = _clean_text(r.get("run")) or EN_DASH
        bed = _clean_text(r.get("bed")) or EN_DASH
        note = _clean_text(r.get("note"))
        r_low = run.lower()
        rcls = "run-long" if "long" in r_low else "run-quality" if ("quality" in r_low or "tempo" in r_low or "hard" in r_low) else "run-rest" if "rest" in r_low else "run-easy"
        rows.append(
            f"<tr>"
            f'<td class="iw-day">{esc(day)}</td>'
            f'<td><span class="run-pill {rcls}">{esc(run)}</span></td>'
            f'<td class="iw-bed">{esc(bed)}</td>'
            f'<td class="iw-note">{esc(note)}</td>'
            f"</tr>"
        )

    return (
        '<section id="ideal-week" class="sec">'
        '<div class="sec-head"><h2>Your ideal week</h2><span class="sec-note">Derived from your clean-home sleep &amp; running data</span></div>'
        + (f'<div class="target-row">{"".join(chips)}</div>' if chips else "")
        + '<div class="card table-card"><div class="table-wrap"><table class="iw-table">'
        '<thead><tr><th>Day</th><th>Run</th><th>Lights out</th><th>Why</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div></div>'
        "</section>"
    )


def _render_fitness(df: pd.DataFrame, findings: list[Finding], fit_ctx: dict | None) -> str:
    charts = []
    if fit_ctx:
        if fit_ctx.get("economy"):
            svg = svg_economy_trend(fit_ctx["economy"])
            if svg:
                charts.append(f'<div class="card chart-card"><div class="chart-title">Running economy trend</div><div class="chart">{svg}</div></div>')
        if fit_ctx.get("vo2"):
            svg = svg_vo2_line(fit_ctx["vo2"])
            if svg:
                charts.append(f'<div class="card chart-card"><div class="chart-title">VO2max trend</div><div class="chart">{svg}</div></div>')
        if fit_ctx.get("weekly"):
            svg = svg_weekly_miles(fit_ctx["weekly"])
            if svg:
                charts.append(f'<div class="card chart-card"><div class="chart-title">Weekly mileage (52 weeks)</div><div class="chart">{svg}</div></div>')
    elif df is not None and "run_miles" in df:
        wk = df.set_index("date")["run_miles"].resample("W-MON").sum().tail(52)
        if wk.sum() > 0:
            wrows = [{"week": d.strftime("%Y-%m-%d"), "miles": float(v), "load": None} for d, v in wk.items()]
            svg = svg_weekly_miles(wrows)
            if svg:
                charts.append(f'<div class="card chart-card"><div class="chart-title">Weekly mileage (52 weeks)</div><div class="chart">{svg}</div></div>')

    fit_findings = [f for f in findings if f.module == "fitness" and f.confidence != "null"]
    if not fit_findings:
        # Surface top runfit summary findings if fitness module isn't present yet
        fit_findings = [f for f in findings if f.module == "runfit" and f.confidence != "null" and f.id in ("run_ef_trend", "run_hr_reliability")]
    fit_findings.sort(key=lambda f: -f.rank)

    if not charts and not fit_findings:
        return ""
    cards = "".join(_finding_card(f, show_module=True, include_chart=True) for f in fit_findings)
    return (
        '<section id="fitness" class="sec">'
        '<div class="sec-head"><h2>Fitness</h2><span class="sec-note">Aerobic economy, VO2max, and training volume</span></div>'
        f'{"".join(charts)}{cards}'
        "</section>"
    )


def _render_sleep_calendar(df: pd.DataFrame) -> str:
    if df is None or not len(df):
        return ""
    h1 = svg_calendar_heatmap(
        df,
        "score",
        "Sleep score (last 26 weeks)",
        breaks=(65.0, 72.0, 80.0, 86.0),
        legend_labels=("<65", "65-71", "72-79", "80-85", "86+"),
        unit=" pts",
    )
    h2 = svg_calendar_heatmap(
        df,
        "hrv_dev",
        "Overnight HRV vs 5-week normal (last 26 weeks)",
        breaks=(-8.0, -3.0, 3.0, 8.0),
        legend_labels=("-8+", "-8..-3", "-3..+3", "+3..+8", "+8+ ms"),
        unit=" ms",
    )
    if not h1 and not h2:
        return ""
    return (
        '<section id="sleep-calendar" class="sec">'
        '<div class="sec-head"><h2>Sleep calendar</h2><span class="sec-note">Last 26 weeks &middot; dot marks away night</span></div>'
        f'<div class="card cal-card">{h1}{h2}</div>'
        "</section>"
    )


def _render_recovery_debt(findings: list[Finding], rec_ctx: dict | None) -> str:
    svg = svg_recovery_debt(rec_ctx.get("series") or []) if rec_ctx else ""
    rec_findings = [f for f in findings if f.module == "recovery" and f.confidence != "null" and f.id != "rec_today" and f.title.lower() != "today"]
    if not svg and not rec_findings:
        return ""
    cards = "".join(_finding_card(f, show_module=False, include_chart=False, compact=True) for f in rec_findings)
    return (
        '<section id="recovery-debt" class="sec">'
        '<div class="sec-head"><h2>Recovery debt</h2><span class="sec-note">120-night strain &amp; sleep-shortfall tracker</span></div>'
        + (f'<div class="card chart-card"><div class="chart">{svg}</div></div>' if svg else "")
        + cards
        + "</section>"
    )


def _render_health_watch(findings: list[Finding]) -> str:
    anom = [f for f in findings if f.module == "anomaly" and f.confidence != "null"]
    if not anom:
        return ""
    anom.sort(key=lambda f: (0 if f.id == "anom_summary" else 1, -f.rank))
    cards = "".join(_finding_card(f, show_module=False, include_chart=True) for f in anom)
    return (
        '<section id="health-watch" class="sec">'
        '<div class="sec-head"><h2>Health watch</h2><span class="sec-note">Autonomic stress &amp; early-warning detector</span></div>'
        f"{cards}</section>"
    )


def _render_deeper_patterns(findings: list[Finding]) -> str:
    drawers = []
    for mod in DEEPER_MODULES:
        fs = [f for f in findings if f.module == mod and f.confidence != "null"]
        if not fs:
            continue
        fs.sort(key=lambda f: -f.rank)
        n_sig = sum(1 for f in fs if f.confidence in ("high", "medium"))
        sig_txt = f"{n_sig} strong" if n_sig else f"{len(fs)} items"
        note = MODULE_NOTES.get(mod, "")
        body = (f'<p class="drawer-note">{esc(note)}</p>' if note else "") + "".join(
            _finding_card(f, show_module=False, include_chart=True) for f in fs
        )
        drawers.append(
            f'<details class="mod-drawer">'
            f'<summary><span class="drawer-title">{esc(MODULE_LABELS.get(mod, mod))}</span>'
            f'<span class="drawer-count">{len(fs)} &middot; {esc(sig_txt)}</span></summary>'
            f'<div class="drawer-body">{body}</div>'
            f"</details>"
        )
    if not drawers:
        return ""
    return (
        '<section id="deeper" class="sec">'
        '<div class="sec-head"><h2>Deeper patterns</h2><span class="sec-note">Tap a section to expand charts &amp; tables</span></div>'
        f'{"".join(drawers)}'
        "</section>"
    )


def _render_nulls(findings: list[Finding]) -> str:
    nulls = [f for f in findings if f.confidence == "null"]
    if not nulls:
        return ""
    items = []
    for f in nulls:
        mod = MODULE_LABELS.get(f.module, f.module)
        items.append(
            f'<li><span class="null-head"><strong>{esc(f.title)}</strong> '
            f'<span class="null-mod">{esc(mod)}</span></span>'
            f'<span class="null-txt">{esc(f.text)}</span></li>'
        )
    return (
        '<section id="nulls" class="sec">'
        '<div class="sec-head"><h2>Looked, found nothing</h2><span class="sec-note">Tested with FDR control; no reliable effect</span></div>'
        f'<div class="card null-card"><ul class="null-list">{"".join(items)}</ul></div>'
        "</section>"
    )


def _default_questions(df: pd.DataFrame, ctx: dict) -> list[str]:
    """Generate generic, data-driven open questions from the current run's data."""
    qs: list[str] = []
    eps = (ctx.get("anomaly") or {}).get("episodes", []) if isinstance(ctx, dict) else []
    if df is not None and len(df):
        max_dt = pd.Timestamp(df["date"].max())
        recent_unexpl = [
            e for e in eps
            if e.get("class") == "illness-like"
            and str(e.get("start") or "") >= (max_dt - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
        ]
        for e in recent_unexpl[:2]:
            qs.append(
                f"What was going on around {e['start']} to {e['end']}? Resting HR and HRV looked consistent with fighting something; "
                f"if you remember being ill (or not), add it to your events.json or sick_labels.json."
            )
        if "clean_home" in df.columns and "very_late_bed" in df.columns:
            late = df[(df["clean_home"]) & (df["very_late_bed"] == 1) & (df["date"] >= max_dt - pd.Timedelta(days=60))]
            for _, r in late.tail(2).iterrows():
                cal_t = _clean_text(r.get("cal_text")) or "nothing recorded"
                qs.append(
                    f"Night ending {pd.Timestamp(r['date']).date()} (bed {_clean_text(r.get('bed_clock'))}, score {_fmt(r.get('score'), 0)}): "
                    f"what kept you up? Calendar: {cal_t}."
                )
    runs_df = (ctx.get("runfit") or {}).get("runs") if isinstance(ctx, dict) else None
    if isinstance(runs_df, pd.DataFrame) and len(runs_df) and "hr_ok" in runs_df.columns:
        checked = runs_df[runs_df["hr_ok"].notna()]
        if len(checked) >= 5 and (checked["hr_ok"] == False).mean() > 0.25:  # noqa: E712
            qs.append(
                "A notable share of runs failed automated optical-HR reliability checks. Snugger watch fit or occasional chest-strap runs would sharpen running-economy trends."
            )
    if config.LAT is None or config.LON is None:
        qs.append("Set AURA_LAT and AURA_LON in your environment or .env to enable local weather and humidity analysis.")
    if not config.CALENDAR_ICS:
        qs.append("Point AURA_CALENDAR_ICS at an exported .ics file to test how schedule load and late evenings affect recovery.")
    if not qs:
        qs.append("Tag notable trips, illnesses, or late nights in events.json to keep your clean-home baseline sharp.")
    return qs[:5]


def _safe_questions(df: pd.DataFrame, ctx: dict) -> list[str]:
    extra = list(ctx.get("questions_extra") or []) if isinstance(ctx, dict) else []
    try:
        base = _default_questions(df, ctx)
    except Exception:  # noqa: BLE001
        base = []
    return (extra + base)[:7]


def _render_questions_and_coverage(df: pd.DataFrame, ctx: dict, cov: pd.DataFrame | None) -> str:
    qs = _safe_questions(df, ctx)
    q_html = "".join(f"<li>{esc(q)}</li>" for q in qs) if qs else ""
    cov_html = ""
    if cov is not None and len(cov):
        hdr = "<tr><th>Year</th>" + "".join(f"<th>{esc(c.replace('_', ' '))}</th>" for c in cov.columns) + "</tr>"
        rows = "".join(
            "<tr><td>" + esc(str(y)) + "</td>"
            + "".join(f"<td>{int(v) if not _is_missing(v) else EN_DASH}</td>" for v in r)
            + "</tr>"
            for y, r in zip(cov.index, cov.values)
        )
        cov_html = (
            '<details class="mod-drawer cov-drawer">'
            '<summary><span class="drawer-title">Data coverage by year</span>'
            f'<span class="drawer-count">{len(cov)} years</span></summary>'
            f'<div class="drawer-body"><div class="table-wrap"><table class="cov-table"><thead>{hdr}</thead><tbody>{rows}</tbody></table></div></div>'
            "</details>"
        )
    return (
        '<section id="questions" class="sec">'
        '<div class="sec-head"><h2>Open questions</h2></div>'
        f'<div class="card"><ul class="q-list">{q_html}</ul></div>'
        f"{cov_html}"
        "</section>"
    )


# ------------------------------------------------------------------ Phone-first 4-section IA
def _render_week_and_month(
    df: pd.DataFrame,
    findings: list[Finding],
    rec_ctx: dict | None,
    train_ctx: dict | None,
    rhythm_ctx: dict | None,
) -> str:
    by_id = {f.id: f for f in findings}
    today = (rec_ctx or {}).get("today") or {}
    head = (train_ctx or {}).get("headline") or {}
    plan_ctx = (train_ctx or {}).get("plan") or {}
    weeks = (plan_ctx.get("plan") or {}).get("weeks") or []

    story_bits: list[str] = []
    rec_30 = by_id.get("rec_last30")
    avg_debt = None
    if rec_30:
        m_avg = re.search(r"averaged ([\d.]+)/100", rec_30.text)
        if m_avg:
            avg_debt = float(m_avg.group(1))
    off_n = today.get("last_night_off")
    if avg_debt is not None and off_n:
        story_bits.append(f"Over the last 30 nights your recovery strain averaged {avg_debt:.0f}/100; last night spiked with {int(off_n)} of 5 signals off.")
    elif avg_debt is not None:
        story_bits.append(f"Over the last 30 nights your recovery strain averaged {avg_debt:.0f}/100.")
    base_mi = _num(head.get("last4_mean")) or _num(plan_ctx.get("base_miles"))
    cur_mi = _num(head.get("current_week_miles_so_far"))
    mean_26 = _num(head.get("mean_weekly_miles"))
    if base_mi is not None and cur_mi is not None:
        mean_bit = f" (vs {mean_26:.1f} mi/wk 6-month avg)" if mean_26 is not None else ""
        story_bits.append(f"Your 4-week running base sits at {base_mi:.1f} mi/wk{mean_bit} with {cur_mi:.1f} mi already logged this week.")
    if weeks:
        ds = weeks[0].get("days") or []
        cond = next((d for d in ds if "conditional" in str(d.get("label") or "").lower()), None)
        if cond:
            story_bits.append(f"Because today flags strain, the rest of the week shifts to rest with an optional {_fmt(cond.get('miles'), 1)} mi easy run {cond.get('dow')} if morning recovery clears.")
        else:
            story_bits.append(f"This week targets {_fmt(weeks[0].get('target_miles'), 1)} miles total.")
    story_html = f'<p class="week-story">{esc_vis(" ".join(story_bits))}</p>' if story_bits else ""

    strip_html = ""
    if df is not None and len(df):
        end_dt = pd.Timestamp(df["date"].max())
        last14 = df[df["date"] > end_dt - pd.Timedelta(days=14)].copy()
        clean_mask = df["clean_home"].astype(bool) if "clean_home" in df else pd.Series(True, index=df.index)
        base = df[clean_mask & (df["date"] > end_dt - pd.Timedelta(days=365))]
        if len(base) < 30:
            base = df[clean_mask]
        dates = last14["date"].dt.strftime("%Y-%m-%d").tolist()
        rows = []
        for col, label, unit, hi_good, nd in (
            ("hrv", "Overnight HRV", " ms", True, 0),
            ("rhr", "Resting HR", " bpm", False, 0),
            ("sleep_stress", "Sleep stress", "", False, 0),
        ):
            if col not in df:
                continue
            vals = [_num(v) for v in last14[col].tolist()]
            valid = [v for v in vals if v is not None]
            latest = valid[-1] if valid else None
            s = base[col].dropna() if col in base else pd.Series(dtype=float)
            p10 = _num(s.quantile(0.10)) if len(s) >= 10 else None
            med = _num(s.median()) if len(s) >= 5 else None
            p90 = _num(s.quantile(0.90)) if len(s) >= 10 else None
            svg = svg_sparkline_14d(dates, vals, p10, med, p90, label, unit, hi_good=hi_good, nd=nd)
            rng_txt = f"usual {_fmt(p10, nd)}{EN_DASH}{_fmt(p90, nd)}{unit}" if (p10 is not None and p90 is not None) else ""
            rows.append(
                '<div class="strip-row">'
                f'<div class="strip-meta"><span class="strip-lab">{esc(label)}</span><span class="strip-rng">{esc(rng_txt)}</span></div>'
                f'<div class="strip-chart">{svg}</div>'
                f'<div class="strip-val">{esc(_fmt(latest, nd, unit))}</div>'
                "</div>"
            )
        if rows:
            strip_html = (
                '<div class="card">'
                '<div class="card-head-row"><div class="chart-title">Last 14 nights</div><span class="sec-note">Shaded band = your usual range</span></div>'
                f'<div class="strip-list">{"".join(rows)}</div>'
                "</div>"
            )

    week_strip_html = ""
    if weeks:
        ds = weeks[0].get("days") or []
        pills = []
        for d in ds:
            t = str(d.get("type") or "")
            mi = _num(d.get("miles")) or 0.0
            lbl = str(d.get("label") or "").lower()
            if t == "done":
                sub, pcls = f"{mi:.1f}\u2713", "wp-done"
            elif mi > 0:
                sub = f"{mi:.1f}?" if "conditional" in lbl else f"{mi:.1f} mi"
                pcls = "wp-plan"
            else:
                sub, pcls = "Rest", "wp-rest"
            pills.append(f'<div class="week-pill {pcls}"><span class="wp-day">{esc(d.get("dow"))}</span><span class="wp-val">{esc(sub)}</span></div>')

        tg = plan_ctx.get("targets") or {}
        rt_bed = ((rhythm_ctx or {}).get("targets") or {}).get("bed")
        tgt_bits = []
        if tg.get("easy_hr_cap"):
            tgt_bits.append(f"Easy HR \u2264 {tg['easy_hr_cap']} bpm")
        if tg.get("easy_pace"):
            tgt_bits.append(str(tg["easy_pace"]))
        if rt_bed:
            tgt_bits.append(f"Lights out {_fmt_clock_12h(rt_bed)}")
        tgt_html = f'<div class="week-targets">{esc(" \u00b7 ".join(tgt_bits))}</div>' if tgt_bits else ""

        plan_det = _rt.render_plan_details(train_ctx)
        drawer_html = (
            '<details class="mod-drawer" style="margin-top:10px">'
            '<summary><span class="drawer-title">View 12-week training plan</span>'
            f'<span class="drawer-count">{len(weeks)} weeks</span></summary>'
            f'<div class="drawer-body">{plan_det}</div>'
            "</details>"
        ) if plan_det else ""

        week_strip_html = (
            '<div class="card">'
            f'<div class="card-head-row"><div class="chart-title">This week</div><span class="sec-note">{_fmt(weeks[0].get("target_miles"), 1)} mi planned</span></div>'
            f'<div class="week-pills">{"".join(pills)}</div>'
            f"{tgt_html}"
            "</div>"
            f"{drawer_html}"
        )

    cal_svg = svg_calendar_12w(df, "score", weeks=12)
    cal_html = (
        '<div class="card">'
        '<div class="card-head-row"><div class="chart-title">12-week sleep rhythm</div><span class="sec-note">Sleep score</span></div>'
        f"{cal_svg}"
        "</div>"
    ) if cal_svg else ""

    if not any((story_html, strip_html, week_strip_html, cal_html)):
        return ""
    return (
        '<section id="week" class="sec">'
        '<div class="sec-head"><h2>Your week &amp; month</h2></div>'
        f"{story_html}"
        f'<div class="week-desktop-grid"><div class="week-left">{strip_html}{week_strip_html}</div><div class="week-right">{cal_html}</div></div>'
        "</section>"
    )


def _insight_card(
    kicker: str,
    headline: str,
    story: str,
    svg_html: str,
    action: str,
    primary_f: Finding | None = None,
    extra_fs: list[Finding] | None = None,
) -> str:
    num_parts: list[str] = []
    seen_ids: set[str] = set()
    for f in ([primary_f] if primary_f else []) + list(extra_fs or []):
        if f is None or f.id in seen_ids:
            continue
        seen_ids.add(f.id)
        num_parts.append(f'<p class="full-text">{esc_vis(f.text)}</p>')
        if f.details:
            items = "".join(f"<li>{esc_vis(d)}</li>" for d in f.details[:12])
            num_parts.append(f'<ul class="num-list">{items}</ul>')
    num_html = (
        f'<details class="num-details"><summary>See the numbers</summary><div class="num-box">{"".join(num_parts)}</div></details>'
        if num_parts
        else ""
    )
    return (
        '<article class="card insight-card">'
        f'<div class="ins-kicker">{esc(kicker)}</div>'
        f"<h3>{esc_vis(headline)}</h3>"
        + (f'<p class="ins-story">{esc_vis(story)}</p>' if story else "")
        + (f'<div class="chart">{svg_html}</div>' if svg_html else "")
        + (f'<div class="ins-action"><strong>Do this:</strong> {esc_vis(action)}</div>' if action else "")
        + num_html
        + "</article>"
    )


def _build_humidity_card(by_id: dict[str, Finding]) -> str:
    f = by_id.get("wx_run_decoupling")
    if not f:
        return ""
    m = re.search(r"raw ([\d.]+)% vs ([\d.]+)%", f.text)
    if not m:
        return ""
    hi, lo = float(m.group(1)), float(m.group(2))
    svg = svg_humidity_bars(lo, hi)
    headline = f.extra.get("headline") or _lede(f)
    story = f.extra.get("story") or ""
    action = f.extra.get("action") or "Pace humid summer mornings by heart rate and start early."
    return _insight_card("Summer humidity", headline, story, svg, action, f)


def _render_insights(df: pd.DataFrame, findings: list[Finding], ctx: dict) -> tuple[str, str]:
    """Render deep insight cards when supported, else fall back cleanly to standard cards."""
    cards_data = ctx.get("deep_insights") if isinstance(ctx, dict) else None
    if not (isinstance(cards_data, dict) and cards_data.get("cards")):
        try:
            cards_data = deep_insights.load_deep_cards(auto_rebuild=True)
        except Exception:  # noqa: BLE001
            cards_data = None
    if isinstance(cards_data, dict) and cards_data.get("cards"):
        try:
            html_sec = deep_insights.render_deep_insights_section(cards_data, max_visible=6)
            extra_drawer = deep_insights.render_extra_deep_cards_drawer(cards_data, start_index=6)
            if html_sec:
                return html_sec, extra_drawer
        except Exception:  # noqa: BLE001
            pass
    return _render_legacy_insights(df, findings, ctx)


def _render_legacy_insights(df: pd.DataFrame, findings: list[Finding], ctx: dict) -> tuple[str, str]:
    """Return (insights_section_html, seasonal_offseason_card_html)."""
    by_id = {f.id: f for f in findings}
    rhythm_ctx = _ctx_ok(ctx, "rhythm")
    train_ctx = _ctx_ok(ctx, "training")
    travel_ctx = _ctx_ok(ctx, "travel")
    cal_ctx = _ctx_ok(ctx, "calendar_load")

    cards: list[str] = []

    # 1. Weekend rhythm & long runs
    f_rhy = by_id.get("rhythm_dow_effects")
    if f_rhy and rhythm_ctx and rhythm_ctx.get("dow"):
        svg = svg_week_lollipop(rhythm_ctx["dow"])
        cards.append(_insight_card(
            "Weekly rhythm",
            f_rhy.extra.get("headline") or _lede(f_rhy),
            f_rhy.extra.get("story") or "",
            svg,
            f_rhy.extra.get("action") or "Schedule long runs before your best sleep night and protect your weakest night.",
            f_rhy,
            [by_id.get("train_long")] if by_id.get("train_long") else [],
        ))

    # 2. Bedtime cliff & late plans
    f_bed = by_id.get("thr_bed_h18_score")
    if f_bed:
        bins = (f_bed.chart or {}).get("bins") or []
        sm = re.search(r"above it ([+-][\d.]+) pts", f_bed.text)
        bm = re.search(r"bends at about (\d\d:\d\d)", f_bed.text)
        slope_hi = abs(float(sm.group(1))) if sm else 7.4
        bend_hhmm = bm.group(1) if bm else ""
        svg = svg_bedtime_cliff(bins, slope_hi=slope_hi, bend_hhmm=bend_hhmm)
        cards.append(_insight_card(
            "Bedtime cliff",
            f_bed.extra.get("headline") or _lede(f_bed),
            f_bed.extra.get("story") or "",
            svg,
            f_bed.extra.get("action") or "Set a hard bedtime ceiling and keep runs easy after late evenings.",
            f_bed,
            [x for x in (by_id.get("lag_very_late_bed"), by_id.get("cal_late")) if x],
        ))

    # 3. Long-run threshold & 48-hour rebound
    f_rec = by_id.get("train_recovery")
    if f_rec and train_ctx and train_ctx.get("recovery"):
        svg = svg_run_rebound_steps(train_ctx["recovery"])
        cards.append(_insight_card(
            "Run recovery",
            f_rec.extra.get("headline") or _lede(f_rec),
            f_rec.extra.get("story") or "",
            svg,
            f_rec.extra.get("action") or "Follow long runs with rest or an easy shakeout, and finish runs before 6 PM.",
            f_rec,
            [x for x in (by_id.get("lag_long_run"), by_id.get("lag_evening_run")) if x],
        ))

    # 4. Running pattern & 80/20 intensity
    f_vol = by_id.get("train_volume")
    if f_vol and train_ctx:
        plan_wks = ((train_ctx.get("plan") or {}).get("plan") or {}).get("weeks") or []
        svg_m = svg_16w_miles(train_ctx.get("weekly") or [], plan_wks)
        prim = (train_ctx.get("intensity") or {}).get("primary_hr_ok") or {}
        e_p, s_p, h_p = _num(prim.get("easy_share_pct")), _num(prim.get("steady_share_pct")), _num(prim.get("hard_share_pct"))
        svg_i = svg_80_20_bar(e_p, s_p, h_p) if (e_p is not None and s_p is not None and h_p is not None) else ""
        cards.append(_insight_card(
            "Training mix",
            f_vol.extra.get("headline") or _lede(f_vol),
            f_vol.extra.get("story") or "",
            svg_m + svg_i,
            f_vol.extra.get("action") or "Slow easy days into your aerobic zone and cap weekly mileage jumps at 10%.",
            f_vol,
            [x for x in (by_id.get("train_intensity"), by_id.get("train_vo2")) if x],
        ))

    # 5. Daytime stress vs calendar load
    f_hs = by_id.get("lag_high_day_stress")
    if f_hs:
        stress_rows: list[tuple[str, float, str]] = []
        hs_ss = _num(((f_hs.chart or {}).get("cells") or {}).get("1:sleep_stress", [None])[0])
        if hs_ss is not None:
            stress_rows.append(("High day stress", hs_ss, "svg-bad"))
        cal_tbl = (cal_ctx or {}).get("table") or []
        cal_map = {(r.get("exposure"), r.get("lag"), r.get("outcome")): _num(r.get("diff")) for r in cal_tbl}
        for exp, lbl, cls in (
            ("late", "Late 8p+ plan", "svg-amber"),
            ("busy_day", "Busy day (3+h)", "svg-neutral"),
            ("social", "Social day", "svg-accent"),
            ("work", "Work meetings", "svg-neutral"),
            ("build", "Build / meetup", "svg-good"),
        ):
            v = cal_map.get((exp, 1, "sleep_stress_dev"))
            if v is not None:
                stress_rows.append((lbl, v, cls))
        svg = svg_stress_diverging(stress_rows[:5])
        cards.append(_insight_card(
            "Stress & calendar",
            f_hs.extra.get("headline") or _lede(f_hs),
            f_hs.extra.get("story") or "",
            svg,
            f_hs.extra.get("action") or "Check late-afternoon Garmin stress; wind down early when it runs hot.",
            f_hs,
            [x for x in (by_id.get("cal_social"), by_id.get("cal_work"), by_id.get("cal_three_plus")) if x],
        ))

    # 6. Travel hangover
    f_trv = by_id.get("travel_post_overall")
    if f_trv and travel_ctx and travel_ctx.get("curve"):
        svg = svg_travel_clean(travel_ctx["curve"])
        cards.append(_insight_card(
            "Travel rebound",
            f_trv.extra.get("headline") or _lede(f_trv),
            f_trv.extra.get("story") or "",
            svg,
            f_trv.extra.get("action") or "Schedule easy recovery days after multi-timezone trips before resuming quality workouts.",
            f_trv,
            [x for x in (by_id.get("travel_during"), by_id.get("travel_kind_long_haul"), by_id.get("travel_rebound")) if x],
        ))

    # 7. Summer humidity (elevate May-Sep, tuck into Details Oct-Apr)
    hum_card = _build_humidity_card(by_id)
    end_month = pd.Timestamp(df["date"].max()).month if (df is not None and len(df)) else 1
    seasonal_offseason = ""
    if hum_card:
        if 5 <= end_month <= 9:
            cards.append(hum_card)
        else:
            seasonal_offseason = hum_card

    if not cards:
        return "", seasonal_offseason
    n_days = len(df) if df is not None else 0
    note = f"Patterns across {n_days:,} days of your data" if n_days else "Patterns from your data"
    html_sec = (
        '<section id="insights" class="sec">'
        f'<div class="sec-head"><h2>Personal insights</h2><span class="sec-note">{esc(note)}</span></div>'
        f'<div class="insights-grid">{"".join(cards)}</div>'
        "</section>"
    )
    return html_sec, seasonal_offseason


def _render_questions_card(df: pd.DataFrame, ctx: dict) -> str:
    qs = _safe_questions(df, ctx)[:3]
    if not qs:
        return ""
    q_html = "".join(f"<li>{esc_vis(q)}</li>" for q in qs)
    return (
        '<section id="questions" class="sec">'
        '<div class="card questions-card">'
        '<div class="eyebrow">To sharpen the next scan</div>'
        f'<ul class="q-list" style="margin-top:8px">{q_html}</ul>'
        "</div></section>"
    )


_CAL_CAVEAT = "Caveat: a calendar only reflects events that were recorded on it."


def _render_details_section(
    df: pd.DataFrame,
    findings: list[Finding],
    ctx: dict,
    cov: pd.DataFrame | None,
    seasonal_humidity_card: str = "",
) -> str:
    drawers: list[str] = []

    if seasonal_humidity_card:
        if seasonal_humidity_card.lstrip().startswith("<details"):
            drawers.append(seasonal_humidity_card)
        else:
            drawers.append(
                '<details class="mod-drawer">'
                '<summary><span class="drawer-title">Seasonal insight (May\u2013Sep): summer humidity</span>'
                '<span class="drawer-count">1 insight</span></summary>'
                f'<div class="drawer-body">{seasonal_humidity_card}</div>'
                "</details>"
            )

    fit_ctx = _ctx_ok(ctx, "fitness")
    rec_ctx = _ctx_ok(ctx, "recovery")
    vo2_now = _canonical_vo2(ctx)
    fit_parts: list[str] = []
    if vo2_now is not None:
        fit_parts.append(f'<p class="drawer-note">Current watch-estimated VO2max: <strong>{vo2_now:.0f}</strong> (Garmin model estimate, not a lab test).</p>')
    if fit_ctx and fit_ctx.get("vo2"):
        vsvg = svg_vo2_line(fit_ctx["vo2"])
        if vsvg:
            fit_parts.append(f'<div class="card chart-card"><div class="chart-title">VO2max trend</div><div class="chart">{vsvg}</div></div>')
    if fit_ctx and fit_ctx.get("weekly"):
        wsvg = svg_weekly_miles(fit_ctx["weekly"])
        if wsvg:
            fit_parts.append(f'<div class="card chart-card"><div class="chart-title">Weekly mileage (52 weeks)</div><div class="chart">{wsvg}</div></div>')
    if rec_ctx and rec_ctx.get("series"):
        dsvg = svg_recovery_debt(rec_ctx["series"])
        if dsvg:
            fit_parts.append(f'<div class="card chart-card"><div class="chart-title">120-night recovery strain</div><div class="chart">{dsvg}</div></div>')
    reg_fs = [f for f in findings if f.module == "regimes" and f.confidence != "null"]
    for f in reg_fs:
        fit_parts.append(_finding_card(f, show_module=False, include_chart=True, compact=True))
    if fit_parts:
        y0 = int(pd.Timestamp(df["date"].min()).year) if (df is not None and len(df)) else ""
        y1 = int(pd.Timestamp(df["date"].max()).year) if (df is not None and len(df)) else ""
        yr_span = f" ({y0}\u2013{y1})" if (y0 and y1 and y0 != y1) else (f" ({y0})" if y0 else "")
        drawers.append(
            '<details class="mod-drawer">'
            f'<summary><span class="drawer-title">Long-term fitness &amp; regimes{yr_span}</span>'
            f'<span class="drawer-count">{len(reg_fs) + 3} charts</span></summary>'
            f'<div class="drawer-body">{"".join(fit_parts)}</div>'
            "</details>"
        )

    today = (rec_ctx or {}).get("today") or {}
    sick_info = _parse_sick_text(today.get("sick"))
    anom_fs = sorted([f for f in findings if f.module == "anomaly" and f.confidence != "null"], key=lambda f: (0 if f.id == "anom_summary" else 1, -f.rank))
    hw_parts: list[str] = []
    if sick_info.get("raw"):
        hw_parts.append(f'<p class="drawer-note">{esc_vis(sick_info["raw"])}</p>')
    for f in anom_fs:
        hw_parts.append(_finding_card(f, show_module=False, include_chart=True, compact=True))
    if hw_parts:
        drawers.append(
            '<details class="mod-drawer">'
            '<summary><span class="drawer-title">Health watch &amp; episode history</span>'
            f'<span class="drawer-count">{len(anom_fs)} items</span></summary>'
            f'<div class="drawer-body">{"".join(hw_parts)}</div>'
            "</details>"
        )

    all_mods = DEEPER_MODULES + ("calendar_load", "travel", "rhythm", "weather", "training")
    stat_drawers: list[str] = []
    total_stat = 0
    for mod in all_mods:
        if mod == "regimes":
            continue
        fs = [f for f in findings if f.module == mod and f.confidence != "null" and f.id != "rec_validation"]
        if not fs:
            continue
        fs.sort(key=lambda f: -f.rank)
        total_stat += len(fs)
        note = MODULE_NOTES.get(mod, "")
        body = (f'<p class="drawer-note">{esc_vis(note)}</p>' if note else "") + "".join(
            _finding_card(f, show_module=False, include_chart=True, compact=True) for f in fs
        )
        stat_drawers.append(
            '<details class="mod-drawer">'
            f'<summary><span class="drawer-title">{esc(MODULE_LABELS.get(mod, mod))}</span>'
            f'<span class="drawer-count">{len(fs)}</span></summary>'
            f'<div class="drawer-body">{body}</div>'
            "</details>"
        )
    if stat_drawers:
        drawers.append(
            '<details class="mod-drawer">'
            '<summary><span class="drawer-title">All statistical findings &amp; deeper patterns</span>'
            f'<span class="drawer-count">{total_stat} findings</span></summary>'
            f'<div class="drawer-body">{"".join(stat_drawers)}</div>'
            "</details>"
        )

    nulls = [f for f in findings if f.confidence == "null"]
    if nulls:
        has_cal_caveat = any(_CAL_CAVEAT in (f.text or "") for f in nulls)
        items = []
        for f in nulls:
            mod = MODULE_LABELS.get(f.module, f.module)
            txt = (f.text or "").replace(_CAL_CAVEAT, "").strip()
            items.append(
                f'<li><span class="null-head"><strong>{esc_vis(f.extra.get("plain_title") or f.title)}</strong> '
                f'<span class="null-mod">{esc_vis(mod)}</span></span>'
                f'<span class="null-txt">{esc_vis(txt)}</span></li>'
            )
        caveat_html = (
            '<p class="drawer-note">Calendar caveat: a calendar only reflects events that were recorded on it.</p>'
            if has_cal_caveat
            else ""
        )
        drawers.append(
            '<details class="mod-drawer">'
            '<summary><span class="drawer-title">What we checked &amp; found nothing</span>'
            f'<span class="drawer-count">{len(nulls)} tested</span></summary>'
            f'<div class="drawer-body"><p class="drawer-note">Tested with false-discovery control; no reliable effect found.</p>{caveat_html}<ul class="null-list">{"".join(items)}</ul></div>'
            "</details>"
        )

    cov_body = ""
    if cov is not None and len(cov):
        hdr = "<tr><th>Year</th>" + "".join(f"<th>{esc(c.replace('_', ' '))}</th>" for c in cov.columns) + "</tr>"
        rows = "".join(
            "<tr><td>" + esc(str(y)) + "</td>"
            + "".join(f"<td>{int(v) if not _is_missing(v) else EN_DASH}</td>" for v in r)
            + "</tr>"
            for y, r in zip(cov.index, cov.values)
        )
        cov_body = f'<div class="table-wrap" style="margin-top:8px"><table class="cov-table"><thead>{hdr}</thead><tbody>{rows}</tbody></table></div>'
    method_body = (
        '<p class="drawer-note">Rows are keyed by wake date; daytime exposures on day D are joined to the night ending D+1. '
        "Comparisons run on clean home nights only, against your own surrounding baseline, with 7-day circular block-bootstrap 95% CIs and Benjamini-Hochberg FDR control. "
        "Consumer wrist sensors (Garmin sleep staging, score, stress, wrist SpO2, optical running HR) are noisy approximations. Not medical advice.</p>"
    )
    drawers.append(
        '<details class="mod-drawer">'
        '<summary><span class="drawer-title">Data coverage &amp; method</span>'
        f'<span class="drawer-count">{len(cov) if cov is not None else 0} years</span></summary>'
        f'<div class="drawer-body">{method_body}{cov_body}</div>'
        "</details>"
    )

    return (
        '<section id="details" class="sec">'
        '<div class="sec-head"><h2>Details &amp; numbers</h2><span class="sec-note">Full stats, schedules, and archive drawers</span></div>'
        f'{"".join(drawers)}'
        "</section>"
    )


# ------------------------------------------------------------------ CSS
CSS = """
:root {
  color-scheme: light dark;
  --bg: #F7F5F0;
  --surface: #FFFFFF;
  --surface-2: #EFECE5;
  --ink: #1C1B19;
  --ink-2: #3F3D38;
  --muted: #6B6860;
  --line: rgba(28, 27, 25, 0.08);
  --line-strong: rgba(28, 27, 25, 0.16);
  --shadow: 0 1px 2px rgba(28, 27, 25, 0.04), 0 6px 18px rgba(28, 27, 25, 0.045);

  --good: #2E7D5B;
  --good-soft: rgba(46, 125, 91, 0.11);
  --teal: #2E7D5B;
  --teal-soft: rgba(46, 125, 91, 0.10);
  --amber: #C87D28;
  --amber-soft: rgba(200, 125, 40, 0.12);
  --bad: #C44D4D;
  --bad-soft: rgba(196, 77, 77, 0.11);
  --accent: #4A7298;
  --accent-soft: rgba(74, 114, 152, 0.11);
  --info: #4A7298;
  --info-soft: rgba(74, 114, 152, 0.10);
  --neutral: #6B6860;
  --neutral-soft: rgba(107, 104, 96, 0.12);

  --band-fill: rgba(74, 114, 152, 0.13);
  --grid: rgba(28, 27, 25, 0.08);
  --ring-track: rgba(28, 27, 25, 0.09);

  --cal-empty: #EAE6DD;
  --cal-n2: #C44D4D;
  --cal-n1: #D99B52;
  --cal-0: #D8D3C8;
  --cal-p1: #7CB097;
  --cal-p2: #2E7D5B;
}

@media (prefers-color-scheme: dark) {
  :root {
    --bg: #111315;
    --surface: #191C20;
    --surface-2: #22262C;
    --ink: #F2EFE9;
    --ink-2: #C9C5BC;
    --muted: #95928A;
    --line: rgba(242, 239, 233, 0.09);
    --line-strong: rgba(242, 239, 233, 0.18);
    --shadow: 0 1px 2px rgba(0, 0, 0, 0.35), 0 8px 24px rgba(0, 0, 0, 0.28);

    --good: #52B386;
    --good-soft: rgba(82, 179, 134, 0.15);
    --teal: #52B386;
    --teal-soft: rgba(82, 179, 134, 0.14);
    --amber: #E29D48;
    --amber-soft: rgba(226, 157, 72, 0.16);
    --bad: #DF6B6B;
    --bad-soft: rgba(223, 107, 107, 0.16);
    --accent: #749FC7;
    --accent-soft: rgba(116, 159, 199, 0.15);
    --info: #749FC7;
    --info-soft: rgba(116, 159, 199, 0.14);
    --neutral: #95928A;
    --neutral-soft: rgba(149, 146, 138, 0.14);

    --band-fill: rgba(116, 159, 199, 0.15);
    --grid: rgba(242, 239, 233, 0.09);
    --ring-track: rgba(242, 239, 233, 0.10);

    --cal-empty: #24282F;
    --cal-n2: #C44D4D;
    --cal-n1: #C87D28;
    --cal-0: #3A3F47;
    --cal-p1: #3E8B68;
    --cal-p2: #52B386;
  }
}

*, *::before, *::after { box-sizing: border-box; }
html { scroll-behavior: smooth; -webkit-text-size-adjust: 100%; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
  overflow-x: hidden;
}

/* Sticky top bar + 4-pill nav */
.topbar {
  position: sticky;
  top: 0;
  z-index: 40;
  background: color-mix(in srgb, var(--bg) 88%, transparent);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border-bottom: 1px solid var(--line);
}
.topbar-inner {
  max-width: 680px;
  margin: 0 auto;
  padding: 9px 16px 6px;
}
.brand-row {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}
.wordmark {
  font-family: ui-serif, "New York", Georgia, serif;
  font-size: 20px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--ink);
  display: inline-flex;
  align-items: center;
  gap: 7px;
}
.wordmark-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--good);
  display: inline-block;
}
.freshness {
  font-size: 12px;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}
.nav-scroll {
  display: flex;
  gap: 8px;
  padding: 6px 0 3px;
}
.nav-pill {
  flex: 1 1 0;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 36px;
  padding: 0 10px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 600;
  color: var(--ink-2);
  background: var(--surface);
  border: 1px solid var(--line);
  text-decoration: none;
  white-space: nowrap;
  transition: background 0.15s, border-color 0.15s;
}
.nav-pill:hover, .nav-pill:focus-visible {
  border-color: var(--accent);
  color: var(--accent);
  outline: none;
}

main {
  max-width: 680px;
  margin: 0 auto;
  padding: 10px 16px 36px;
}
.sec {
  margin-top: 18px;
  scroll-margin-top: 98px;
}
.sec:first-child { margin-top: 4px; }
.sec-head {
  display: flex;
  flex-direction: column;
  gap: 2px;
  margin-bottom: 10px;
}
h2 {
  font-family: ui-serif, "New York", Georgia, serif;
  margin: 0;
  font-size: 22px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--ink);
}
.sec-note { font-size: 12px; color: var(--muted); }
h3 {
  margin: 2px 0 4px;
  font-size: 18px;
  font-weight: 700;
  line-height: 1.3;
  letter-spacing: -0.015em;
  color: var(--ink);
  overflow-wrap: anywhere;
}
p { margin: 5px 0; color: var(--ink-2); overflow-wrap: anywhere; }
p.lede { font-size: 15px; line-height: 1.55; color: var(--ink); }
p.full-text { font-size: 13.5px; line-height: 1.5; color: var(--ink-2); }

/* Cards */
.card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 14px 16px;
  margin: 10px 0;
  box-shadow: var(--shadow);
}
.card.dir-good { border-left: 3.5px solid var(--good); }
.card.dir-bad { border-left: 3.5px solid var(--bad); }
.card.dir-neutral { border-left: 3.5px solid var(--line-strong); }
.card.compact { padding: 14px; }
.chart-title {
  font-size: 14px;
  font-weight: 650;
  color: var(--ink);
  margin-bottom: 8px;
}
.chart { margin: 8px 0 2px; }
svg { display: block; width: 100%; height: auto; font-variant-numeric: tabular-nums; }

/* Hero Today */
.hero { padding: 15px 16px; }
.hero-top {
  display: flex;
  align-items: center;
  gap: 16px;
}
.hero-ring { flex: 0 0 118px; width: 118px; }
.hero-summary { flex: 1 1 auto; min-width: 0; }
.eyebrow {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: var(--muted);
  text-transform: uppercase;
}
.band-headline {
  font-size: 26px;
  font-weight: 750;
  letter-spacing: -0.025em;
  line-height: 1.15;
  margin: 3px 0 4px;
}
.band-text-recovered { color: var(--good); }
.band-text-fine { color: var(--teal); }
.band-text-strained { color: var(--amber); }
.band-text-depleted { color: var(--bad); }
.band-text-neutral { color: var(--ink); }
.verdict { font-size: 15px; line-height: 1.45; margin: 4px 0 8px; color: var(--ink-2); }
.hero-pills { display: flex; flex-wrap: wrap; gap: 6px; }
.stat-pill {
  display: inline-flex;
  align-items: center;
  font-size: 12.5px;
  font-weight: 600;
  padding: 3px 9px;
  border-radius: 999px;
  font-variant-numeric: tabular-nums;
}
.stat-pill.good { background: var(--good-soft); color: var(--good); }
.stat-pill.bad { background: var(--bad-soft); color: var(--bad); }
.stat-pill.neutral { background: var(--surface-2); color: var(--ink-2); }

.callout {
  margin-top: 14px;
  padding: 10px 12px;
  border-radius: 12px;
  font-size: 14px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.callout-amber { background: var(--amber-soft); color: var(--ink); border: 1px solid color-mix(in srgb, var(--amber) 35%, transparent); }
.callout strong { font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--amber); }

.ctx-strip {
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid var(--line);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  font-size: 13.5px;
  color: var(--muted);
}
.ctx-cal { color: var(--ink-2); margin-right: 4px; }
.tag-pill {
  font-size: 12px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 999px;
  background: var(--amber-soft);
  color: var(--amber);
}

.metric-grid {
  margin-top: 14px;
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}
@media (min-width: 360px) {
  .metric-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 7px; }
}
.metric-tile {
  background: var(--surface-2);
  border-radius: 12px;
  padding: 9px 10px;
  min-width: 0;
}
.metric-head { display: flex; align-items: center; gap: 5px; margin-bottom: 3px; }
.metric-lab { font-size: 11.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.metric-val { font-size: 17.5px; font-weight: 700; font-variant-numeric: tabular-nums; color: var(--ink); line-height: 1.2; white-space: nowrap; }
.metric-usu { font-size: 11.5px; color: var(--muted); font-variant-numeric: tabular-nums; margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.dot { width: 7px; height: 7px; border-radius: 50%; flex: 0 0 7px; }
.dot-better { background: var(--good); }
.dot-normal { background: var(--teal); }
.dot-off { background: var(--bad); }

.hero-block { margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--line); }
.subhead {
  font-size: 11.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--muted);
  margin-bottom: 6px;
}
.clean-list, .action-list, .q-list {
  margin: 0;
  padding-left: 18px;
  color: var(--ink-2);
  font-size: 15px;
}
.clean-list li, .action-list li, .q-list li { margin: 4px 0; }
.tonight-box {
  background: var(--teal-soft);
  border: 1px solid color-mix(in srgb, var(--teal) 24%, transparent);
  border-radius: 12px;
  padding: 12px 14px;
  border-top: none;
}
.tonight-box .subhead { color: var(--teal); }

/* Sparklines */
.spark-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}
@media (min-width: 560px) {
  .spark-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
.spark-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 11px 12px 9px;
  box-shadow: var(--shadow);
  min-width: 0;
}
.spark-top {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 6px;
  margin-bottom: 4px;
}
.spark-lab { font-size: 12.5px; font-weight: 600; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.spark-val { font-size: 15.5px; font-weight: 700; font-variant-numeric: tabular-nums; color: var(--ink); white-space: nowrap; }
.spark-foot { font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; margin-top: 2px; }

/* Chips & Meta */
.card-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin-bottom: 4px;
}
.mod-pill {
  font-size: 11.5px;
  font-weight: 650;
  color: var(--ink-2);
  background: var(--surface-2);
  padding: 2px 8px;
  border-radius: 6px;
}
.chip {
  display: inline-flex;
  align-items: center;
  font-size: 11.5px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 999px;
  font-variant-numeric: tabular-nums;
}
.chip-high { background: var(--good-soft); color: var(--good); }
.chip-medium { background: var(--accent-soft); color: var(--accent); }
.chip-lead { background: var(--amber-soft); color: var(--amber); }
.chip-info { background: var(--info-soft); color: var(--info); }
.chip-null, .chip-muted { background: var(--neutral-soft); color: var(--muted); }

/* Ideal week table */
.target-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
.target-chip {
  font-size: 13px;
  color: var(--ink-2);
  background: var(--surface);
  border: 1px solid var(--line);
  padding: 5px 11px;
  border-radius: 999px;
  font-variant-numeric: tabular-nums;
}
.target-chip strong { color: var(--ink); margin-left: 3px; }
.target-warn strong { color: var(--amber); }
.table-card { padding: 8px 12px; }
.table-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; }
table { width: 100%; border-collapse: collapse; font-size: 14px; font-variant-numeric: tabular-nums; }
th {
  text-align: left;
  font-size: 11.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  padding: 8px 6px;
  border-bottom: 1px solid var(--line-strong);
  white-space: nowrap;
}
td { padding: 9px 6px; border-bottom: 1px solid var(--line); vertical-align: top; color: var(--ink-2); }
tr:last-child td { border-bottom: none; }
.iw-day { font-weight: 700; color: var(--ink); white-space: nowrap; }
.iw-bed { font-weight: 600; color: var(--ink); white-space: nowrap; }
.iw-note { font-size: 13.5px; min-width: 140px; }
.run-pill {
  display: inline-block;
  font-size: 12px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 999px;
  white-space: nowrap;
}
.run-easy { background: var(--good-soft); color: var(--good); }
.run-long { background: var(--amber-soft); color: var(--amber); }
.run-quality { background: var(--accent-soft); color: var(--accent); }
.run-rest { background: var(--surface-2); color: var(--muted); }
.cov-table td, .cov-table th { text-align: right; padding: 6px 8px; font-size: 13px; }
.cov-table td:first-child, .cov-table th:first-child { text-align: left; font-weight: 600; color: var(--ink); }

/* Calendar heatmap */
.cal-card { display: flex; flex-direction: column; gap: 20px; }
.cal-title { font-size: 14px; font-weight: 650; color: var(--ink); display: block; margin-bottom: 6px; }
.cal-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 8px;
  font-size: 11.5px;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}
.cal-leg-item { display: inline-flex; align-items: center; gap: 5px; }
.swatch { display: inline-block; width: 11px; height: 11px; border-radius: 3px; }
.swatch.cal-empty { background: var(--cal-empty); }
.swatch.cal-n2 { background: var(--cal-n2); }
.swatch.cal-n1 { background: var(--cal-n1); }
.swatch.cal-0 { background: var(--cal-0); }
.swatch.cal-p1 { background: var(--cal-p1); }
.swatch.cal-p2 { background: var(--cal-p2); }

/* Details & Drawers (tap targets >= 44px) */
details.mod-drawer {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 14px;
  margin: 8px 0;
  box-shadow: var(--shadow);
  overflow: hidden;
}
details.mod-drawer > summary {
  list-style: none;
  cursor: pointer;
  min-height: 44px;
  padding: 8px 16px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  font-weight: 650;
  color: var(--ink);
  user-select: none;
}
details.mod-drawer > summary::-webkit-details-marker { display: none; }
details.mod-drawer > summary::after {
  content: "+";
  font-size: 18px;
  font-weight: 500;
  color: var(--muted);
  margin-left: auto;
  flex: 0 0 auto;
}
details.mod-drawer[open] > summary::after { content: "\\2212"; }
.drawer-title { font-size: 15.5px; }
.drawer-count { font-size: 12.5px; font-weight: 500; color: var(--muted); margin-right: 6px; font-variant-numeric: tabular-nums; }
.drawer-body { padding: 0 12px 12px; border-top: 1px solid var(--line); }
.drawer-note { font-size: 13.5px; color: var(--muted); margin: 10px 4px 6px; }

details.num-details { margin-top: 8px; }
details.num-details > summary {
  cursor: pointer;
  min-height: 40px;
  display: inline-flex;
  align-items: center;
  font-size: 13.5px;
  font-weight: 600;
  color: var(--accent);
  user-select: none;
}
.num-list {
  margin: 4px 0 2px;
  padding-left: 18px;
  font-size: 13px;
  line-height: 1.45;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}
.num-list li { margin: 3px 0; }

/* Null list */
.null-card { padding: 12px 16px; }
.null-list { list-style: none; margin: 0; padding: 0; }
.null-list li {
  padding: 9px 0;
  border-bottom: 1px solid var(--line);
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.null-list li:last-child { border-bottom: none; }
.null-head { font-size: 14.5px; color: var(--ink); display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px; }
.null-mod { font-size: 11.5px; color: var(--muted); background: var(--surface-2); padding: 1px 7px; border-radius: 5px; }
.null-txt { font-size: 13.5px; color: var(--muted); }

/* Footer */
footer {
  margin-top: 32px;
  padding-top: 18px;
  border-top: 1px solid var(--line);
  font-size: 13px;
  line-height: 1.55;
  color: var(--muted);
}

/* Theme-aware SVG classes */
.ring-track { stroke: var(--ring-track); }
.ring-val.band-recovered { stroke: var(--good); }
.ring-val.band-fine { stroke: var(--teal); }
.ring-val.band-strained { stroke: var(--amber); }
.ring-val.band-depleted { stroke: var(--bad); }
.ring-val.band-neutral { stroke: var(--neutral); }
.ring-num { fill: var(--ink); font-size: 32px; font-weight: 750; letter-spacing: -0.03em; }
.ring-sub { fill: var(--muted); font-size: 10px; font-weight: 700; letter-spacing: 0.1em; }

.svg-grid { stroke: var(--grid); stroke-width: 1; }
.svg-grid-dash { stroke: var(--line-strong); stroke-width: 1; stroke-dasharray: 3 3; }
.svg-axis { stroke: var(--muted); stroke-width: 1; }
.svg-whisker { stroke: var(--ink); opacity: 0.72; }
.svg-label { fill: var(--ink); }
.svg-muted { fill: var(--muted); }
.svg-band { fill: var(--band-fill); }
.svg-spark-line { stroke: var(--ink-2); }
.svg-line-accent { stroke: var(--accent); }
.svg-line-good { stroke: var(--good); }
.svg-line-teal { stroke: var(--teal); }
.svg-line-amber { stroke: var(--amber); }
.svg-line-bad { stroke: var(--bad); }
.svg-area-accent { fill: var(--accent-soft); }
.svg-area-teal { fill: var(--teal-soft); }
.svg-good { fill: var(--good); }
.svg-teal { fill: var(--teal); }
.svg-amber { fill: var(--amber); }
.svg-bad { fill: var(--bad); }
.svg-accent { fill: var(--accent); }
.svg-neutral { fill: var(--neutral); }
.svg-ep-bad { fill: var(--bad); opacity: 0.16; }
.svg-ep-neutral { fill: var(--neutral); opacity: 0.15; }
.svg-shade-amber { fill: var(--amber); opacity: 0.12; }

.zone-recovered { fill: var(--good); opacity: 0.05; }
.zone-fine { fill: var(--teal); opacity: 0.05; }
.zone-strained { fill: var(--amber); opacity: 0.06; }
.zone-depleted { fill: var(--bad); opacity: 0.07; }
.dot-band-recovered { fill: var(--good); }
.dot-band-fine { fill: var(--teal); }
.dot-band-strained { fill: var(--amber); }
.dot-band-depleted { fill: var(--bad); }

rect.cal-empty { fill: var(--cal-empty); }
rect.cal-n2 { fill: var(--cal-n2); }
rect.cal-n1 { fill: var(--cal-n1); }
rect.cal-0 { fill: var(--cal-0); }
rect.cal-p1 { fill: var(--cal-p1); }
rect.cal-p2 { fill: var(--cal-p2); }
.cal-away-dot { fill: var(--surface); opacity: 0.85; }

.hero-headline {
  font-family: ui-serif, "New York", Georgia, serif;
  font-size: 28px;
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.15;
  margin: 4px 0 8px;
}
.today-action {
  margin-top: 12px;
  padding: 12px 14px;
  border-radius: 12px;
  background: var(--teal-soft);
  border: 1px solid color-mix(in srgb, var(--teal) 24%, transparent);
}
.today-action .eyebrow { color: var(--teal); margin-bottom: 4px; }
.today-action p { margin: 0; font-size: 15px; line-height: 1.5; color: var(--ink); }
.vital-list {
  margin-top: 11px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.vital-row { display: flex; flex-direction: column; gap: 4px; }
.vital-top { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; }
.vital-lab { font-size: 13.5px; font-weight: 600; color: var(--ink); }
.vital-right { display: inline-flex; align-items: center; gap: 7px; }
.vital-val { font-size: 15px; font-weight: 700; font-variant-numeric: tabular-nums; color: var(--ink); }
.vital-badge { font-size: 11px; font-weight: 600; padding: 1px 7px; border-radius: 999px; }
.badge-better { background: var(--good-soft); color: var(--good); }
.badge-normal { background: var(--teal-soft); color: var(--teal); }
.badge-off { background: var(--amber-soft); color: var(--amber); }
.vbar-track {
  position: relative;
  height: 8px;
  border-radius: 999px;
  background: var(--surface-2);
}
.vbar-band {
  position: absolute;
  top: 0;
  bottom: 0;
  border-radius: 999px;
  background: color-mix(in srgb, var(--teal) 26%, transparent);
}
.vbar-usual {
  position: absolute;
  top: -1px;
  bottom: -1px;
  width: 2px;
  background: var(--muted);
  opacity: 0.6;
  transform: translateX(-50%);
}
.vbar-dot {
  position: absolute;
  top: 50%;
  width: 11px;
  height: 11px;
  border-radius: 50%;
  border: 2px solid var(--surface);
  transform: translate(-50%, -50%);
}
.vbar-dot.dot-off { background: var(--amber); }
.vital-sub { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
.stat-pill.warn { background: var(--amber-soft); color: var(--amber); }

/* P1 Week & Month + Insights */
.card-head-row { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; margin-bottom: 8px; }
.card-head-row .chart-title { margin-bottom: 0; }
.week-story { font-size: 15px; line-height: 1.55; color: var(--ink-2); margin: 0 0 12px; }
.strip-list { display: flex; flex-direction: column; gap: 10px; }
.strip-row { display: grid; grid-template-columns: 96px 1fr 56px; align-items: center; gap: 8px; }
.strip-meta { display: flex; flex-direction: column; min-width: 0; }
.strip-lab { font-size: 13px; font-weight: 600; color: var(--ink); line-height: 1.25; }
.strip-rng { font-size: 11.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
.strip-val { font-size: 14.5px; font-weight: 700; font-variant-numeric: tabular-nums; color: var(--ink); text-align: right; white-space: nowrap; }
.week-pills { display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 5px; }
.week-pill {
  background: var(--surface-2);
  border-radius: 10px;
  padding: 7px 3px;
  text-align: center;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.wp-done { background: var(--good-soft); color: var(--good); }
.wp-plan { background: var(--accent-soft); color: var(--accent); }
.wp-rest { background: var(--surface-2); color: var(--muted); }
.wp-day { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em; }
.wp-val { font-size: 12px; font-weight: 650; font-variant-numeric: tabular-nums; white-space: nowrap; }
.week-targets { margin-top: 10px; font-size: 12.5px; color: var(--muted); font-variant-numeric: tabular-nums; }

.insights-grid { display: flex; flex-direction: column; gap: 11px; }
.insight-card { margin: 0; display: flex; flex-direction: column; gap: 4px; padding: 13px 15px; }
.ins-head-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.ins-kicker { font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
.ins-tag {
  font-size: 11px;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 999px;
  white-space: nowrap;
}
.tag-lead { background: var(--amber-soft); color: var(--amber); }
.insight-card h3 { margin: 0; font-size: 18px; line-height: 1.28; font-weight: 700; color: var(--ink); }
.ins-story { margin: 0; font-size: 14.5px; line-height: 1.48; color: var(--ink-2); }
.ins-action {
  margin-top: 2px;
  padding: 7px 11px;
  border-radius: 10px;
  background: var(--teal-soft);
  font-size: 13.5px;
  line-height: 1.42;
  color: var(--ink);
}
.ins-action strong { color: var(--teal); }
.num-box { margin-top: 4px; }
.questions-card { padding: 14px 16px; }
details.num-details { margin-top: 0; }
details.num-details > summary { min-height: 30px; font-size: 13px; }
.week-desktop-grid { display: flex; flex-direction: column; }

@media (min-width: 900px) {
  .topbar-inner, main { max-width: 1040px; }
  .nav-scroll { max-width: 520px; }
  .week-desktop-grid {
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: 18px;
    align-items: start;
  }
  .week-left > .card:first-child, .week-right > .card:first-child { margin-top: 0; }
  .insights-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 18px;
    align-items: start;
  }
}

@media (max-width: 600px) {
  .iw-table, .iw-table tbody, .iw-table tr, .iw-table td { display: block; width: 100%; }
  .iw-table thead { display: none; }
  .iw-table tr { padding: 10px 0; border-bottom: 1px solid var(--line); }
  .iw-table tr:last-child { border-bottom: none; }
  .iw-table td { border: none; padding: 2px 0; }
  .iw-note { min-width: 0; }
}
@media (max-width: 420px) {
  .hero-top { gap: 12px; }
  .hero-ring { flex: 0 0 104px; width: 104px; }
  .band-headline { font-size: 23px; }
  .card { padding: 14px; }
}
"""


# ------------------------------------------------------------------ FINDINGS markdown v3
def write_findings_md(
    df: pd.DataFrame,
    findings: list[Finding],
    ctx: dict,
    cov: pd.DataFrame | None,
    prov: dict,
    head: list[Finding],
    stamp: str,
    extra_md: dict[str, list[str]] | None = None,
    out_dir: Path | None = None,
    md_name: str | None = None,
) -> Path:
    recorded = int(df["sleep_present"].sum()) if (df is not None and "sleep_present" in df) else 0
    clean = int(df["clean_home"].sum()) if (df is not None and "clean_home" in df) else 0
    dmin = df["date"].min().date() if (df is not None and len(df)) else EN_DASH
    dmax = df["date"].max().date() if (df is not None and len(df)) else EN_DASH

    lines = [
        f"# Aura v3 findings - {stamp}",
        "",
        f"Data: {dmin} to {dmax}, {recorded} recorded nights, {clean} clean home nights "
        f"(no travel/illness/festival/substance/aftermath). {_clean_text(prov.get('pull_note'))}. "
        f"Calendar events used as context: {prov.get('calendar_events', 0)}.",
        "",
        "## Today",
        "",
    ]

    rec_ctx = _ctx_ok(ctx, "recovery")
    today = (rec_ctx or {}).get("today") if rec_ctx else None
    if not isinstance(today, dict) or not today.get("metrics"):
        today = _fallback_today(df)
    band = _clean_text(today.get("band")) or "snapshot"
    debt = _num(today.get("debt"))
    trend = _num(today.get("trend_7d"))
    ntc = _num(today.get("nights_to_clear"))
    lines.append(
        f"- Date: {_clean_text(today.get('date'))} | Band: {band} | Debt: {_fmt(debt, 0)}/100"
        + (f" (7d trend {_fmt(trend, 0, '', sign=True)})" if trend is not None else "")
        + (f" | Nights to clear: {_fmt(ntc, 0)}" if ntc is not None else "")
    )
    for m in today.get("metrics") or []:
        unit = _clean_text(m.get("unit"))
        nd = 1 if (unit in ("h", "/min") or m.get("key") in ("in_bed_h", "resp_avg")) else 0
        u_sp = (" " + unit) if (unit and not unit.startswith("/")) else unit
        lines.append(
            f"- {_clean_text(m.get('label') or m.get('key'))}: {_fmt(m.get('value'), nd, u_sp)} "
            f"(usual {_fmt(m.get('usual'), nd, u_sp)}, {_clean_text(m.get('status')) or 'normal'})"
        )
    if today.get("drivers"):
        lines.append("- Drivers: " + "; ".join(_clean_text(d) for d in today["drivers"] if _clean_text(d)))
    if today.get("tonight"):
        lines.append("- Tonight: " + "; ".join(_clean_text(a) for a in today["tonight"] if _clean_text(a)))
    if _clean_text(today.get("calendar")):
        lines.append(f"- Calendar: {_clean_text(today.get('calendar'))}")
    if _clean_text(today.get("sick")):
        lines.append(f"- Sick check: {_clean_text(today.get('sick'))}")

    lines += ["", "## Headline (ranked)", ""]
    for i, f in enumerate(head, 1):
        lines.append(f"{i}. [{f.confidence}] ({f.module}) {_clean_text(f.title)}. {_clean_text(f.text)}")

    try:
        _tr = _ctx_ok(ctx, "training")
        if _tr:
            lines += ["", "## Training", ""] + [_clean_text(x) if not str(x).startswith(("-", "*", "|", "#")) else str(x) for x in _rt.training_md_lines(_tr)]
    except Exception as exc:  # noqa: BLE001
        lines += ["", "## Training", "", f"- Training section unavailable: {type(exc).__name__}"]

    lines += ["", "## New insight modules", ""]
    rhythm_ctx = _ctx_ok(ctx, "rhythm")
    for mod in NEW_MODULES:
        fs = [f for f in findings if f.module == mod and f.confidence != "null"]
        has_iw = mod == "rhythm" and rhythm_ctx and rhythm_ctx.get("ideal_week")
        if not fs and not has_iw:
            continue
        lines.append(f"### {mod}")
        for f in sorted(fs, key=lambda f: -f.rank):
            lines.append(f"- [{f.confidence}] {_clean_text(f.title)}: {_clean_text(f.text)}")
            for d in f.details[:12]:
                lines.append(f"    - {_clean_text(d)}")
        if has_iw:
            t = rhythm_ctx.get("targets") or {}
            lines.append("")
            lines.append(
                f"Targets: lights out {_clean_text(t.get('bed')) or EN_DASH}, "
                f"hard ceiling {_clean_text(t.get('bed_ceiling')) or EN_DASH}, "
                f"time in bed {_fmt(t.get('in_bed_h'), 1, ' h')}."
            )
            lines.append("")
            lines.append("| Day | Run | Lights out | Note |")
            lines.append("| --- | --- | --- | --- |")
            for r in rhythm_ctx["ideal_week"]:
                lines.append(
                    f"| {_clean_text(r.get('day')) or EN_DASH} | {_clean_text(r.get('run')) or EN_DASH} "
                    f"| {_clean_text(r.get('bed')) or EN_DASH} | {_clean_text(r.get('note'))} |"
                )
        lines.append("")

    lines += ["## Existing modules", ""]
    for mod in EXISTING_MODULES:
        fs = [f for f in findings if f.module == mod and f.confidence != "null"]
        if not fs:
            continue
        lines.append(f"### {mod}")
        for f in sorted(fs, key=lambda f: -f.rank):
            lines.append(f"- [{f.confidence}] {_clean_text(f.title)}: {_clean_text(f.text)}")
            for d in f.details[:12]:
                lines.append(f"    - {_clean_text(d)}")
        lines.append("")

    lines += ["## Looked, found nothing", ""]
    nulls = [f for f in findings if f.confidence == "null"]
    if nulls:
        for f in nulls:
            lines.append(f"- ({f.module}) {_clean_text(f.title)}: {_clean_text(f.text)}")
    else:
        lines.append(f"- {EN_DASH}")

    if isinstance(extra_md, dict):
        for sec_title, sec_lines in extra_md.items():
            lines += ["", f"## {_clean_text(sec_title)}", ""]
            for s in sec_lines or []:
                s_clean = _clean_text(s)
                lines.append(s_clean if s_clean.startswith(("-", "*", "|", "#")) else f"- {s_clean}")

    lines += ["", "## Open questions", ""]
    for q in _safe_questions(df, ctx):
        lines.append(f"- {_clean_text(q)}")

    if cov is not None and len(cov):
        lines += ["", "## Coverage by year", "", "```", cov.to_string(), "```"]

    lines += [
        "",
        "## Method and caveats",
        "",
        "- Rows are keyed by wake date; daytime exposures on day D are joined to the night ending D+1 (direction rule).",
        "- Effect comparisons run on clean home nights only; outcomes are deviations from the surrounding 5-week median.",
        "- 95% CIs from a circular block bootstrap (7-day blocks, 2000 resamples); q-values are Benjamini-Hochberg within each module.",
        "- Consumer wrist device; Garmin sleep staging, scores, stress, and wrist SpO2 are proprietary and noisy; running optical HR is checked per run.",
        "- Not medical advice; nothing leaves this machine.",
        "",
    ]

    target_dir = Path(out_dir) if out_dir is not None else config.OUT
    target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    p = target_dir / (md_name or f"FINDINGS-{stamp}.md")
    p.write_text("\n".join(lines), encoding="utf-8")
    os.chmod(p, 0o600)
    return p


# ------------------------------------------------------------------ Main entry point
def write(
    df: pd.DataFrame,
    details: dict,
    findings: list[Finding],
    ctx: dict,
    cov: pd.DataFrame | None,
    prov: dict,
    extra_md: dict[str, list[str]] | None = None,
    out_dir: Path | None = None,
    html_name: str | None = None,
    md_name: str | None = None,
    write_md: bool = True,
) -> tuple[Path, Path | None]:
    ctx = ctx if isinstance(ctx, dict) else {}
    prov = prov if isinstance(prov, dict) else {}
    findings = list(findings or [])
    stamp = dt.date.today().isoformat()

    head_md = pick_top_findings(findings, k_max=8)

    rec_ctx = _ctx_ok(ctx, "recovery")
    rhythm_ctx = _ctx_ok(ctx, "rhythm")
    train_ctx = _ctx_ok(ctx, "training")

    insights_html, seasonal_hum_card = _render_insights(df, findings, ctx)

    # 4-section phone-first IA: Today -> Week -> Insights -> Details (+ compact Questions card)
    nav_sections: list[tuple[str, str, str]] = [
        ("today", "Today", _render_hero_today(df, rec_ctx, train_ctx=train_ctx, rhythm_ctx=rhythm_ctx)),
        ("week", "Week", _render_week_and_month(df, findings, rec_ctx, train_ctx, rhythm_ctx)),
        ("insights", "Insights", insights_html),
        ("details", "Details", _render_details_section(df, findings, ctx, cov, seasonal_humidity_card=seasonal_hum_card)),
    ]
    questions_html = _render_questions_card(df, ctx)

    nav_links = "".join(
        f'<a class="nav-pill" href="#{anchor}">{esc(label)}</a>'
        for anchor, label, body in nav_sections
        if body
    )
    body_html = "".join(body for _, _, body in nav_sections[:3] if body) + questions_html + nav_sections[3][2]

    pull_note = _clean_text(prov.get("pull_note"))
    fresh_bits = [_fmt_date(stamp)]
    if prov.get("live_pull") is False and "cached" in pull_note.lower():
        fresh_bits.append("Cached data")
    elif "demo" in pull_note.lower():
        fresh_bits.append("Demo data")
    freshness = " \u00b7 ".join(fresh_bits)

    footer = (
        "<footer>"
        "Generated by Aura (github.com/gershee/aura). Runs locally; nothing leaves this machine. Not medical advice."
        "</footer>"
    )

    doc = (
        "<!doctype html>"
        '<html lang="en">'
        "<head>"
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Aura v3 {EN_DASH} {esc(stamp)}</title>"
        f"<style>{CSS}{_rt.TRAINING_CSS}</style>"
        "</head>"
        "<body>"
        '<header class="topbar"><div class="topbar-inner">'
        '<div class="brand-row">'
        '<span class="wordmark"><span class="wordmark-dot" aria-hidden="true"></span>Aura</span>'
        f'<span class="freshness">{esc(freshness)}</span>'
        "</div>"
        f'<nav class="nav-scroll" aria-label="Report sections">{nav_links}</nav>'
        "</div></header>"
        f"<main>{body_html}{footer}</main>"
        "</body></html>"
    )

    target_dir = Path(out_dir) if out_dir is not None else config.OUT
    target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    html_path = target_dir / (html_name or f"Aura-v3-{stamp}.html")
    html_path.write_text(doc, encoding="utf-8")
    os.chmod(html_path, 0o600)

    md_path = None
    if write_md:
        md_path = write_findings_md(
            df,
            findings,
            ctx,
            cov,
            prov,
            head_md,
            stamp,
            extra_md=extra_md,
            out_dir=target_dir,
            md_name=md_name,
        )
    return html_path, md_path

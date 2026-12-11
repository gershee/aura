"""Self-contained, phone-first HTML report and Markdown findings generator."""
from __future__ import annotations

import datetime as dt
import html
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import PrivacyConfig, ensure_private_dir, out_dir
from .findings import Finding, SkippedModule
from .insights import compute_cards_from_frames, render_deep_insights_section, render_extra_deep_cards_drawer
from .modules.recovery import metric_display_decimals, vital_status, vital_usual_ranges
from .normalize import coverage_summary
from .universe import build_universe_payload, render_universe_sections_html
from .universe_ui import UNIVERSE_CSS

EN_DASH = "\u2013"
_NAN_RE = re.compile(r"(?<![A-Za-z])[+-]?nan(?![A-Za-z])", re.IGNORECASE)
_NONE_RE = re.compile(r"(?<![A-Za-z])(?:None|NaT)(?![A-Za-z])")
_SENT_SPLIT = re.compile(r"(?<=[a-z0-9)%\]])\.\s+(?=[A-Z(])")

MODULE_LABELS = {
    "recovery": "Recovery",
    "rhythm": "Weekly rhythm",
    "lagged": "Delayed effects",
    "thresholds": "Personal thresholds",
    "recipes": "Best vs worst nights",
    "sleeparch": "Sleep architecture",
    "regimes": "Long-term regimes",
    "anomaly": "Health watch",
    "travel": "Travel & rebound",
    "runfit": "Run fitness",
    "fitness": "Aerobic economy",
    "training": "Training pattern",
    "weather": "Weather & runs",
    "calendar_load": "Schedule & recovery",
}


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, (float, np.floating)):
        return math.isnan(float(v)) or math.isinf(float(v))
    if isinstance(v, str):
        return v.strip().lower() in ("", "nan", "none", "nat")
    return False


def esc(v: Any) -> str:
    if _is_missing(v):
        return EN_DASH
    s = _NAN_RE.sub(EN_DASH, str(v))
    s = _NONE_RE.sub(EN_DASH, s)
    return html.escape(s, quote=True)


def _humanize_visible(s: Any) -> str:
    if _is_missing(s):
        return ""
    t = str(s)
    t = t.replace("->", "\u2192").replace(">=", "\u2265").replace("<=", "\u2264")
    repls = (
        (r"\bhr_ok\b", "reliable-HR"),
        (r"\billness_like\b", "illness-like"),
        (r"\bbed_h18\b", "bedtime"),
        (r"\bday_stress_avg\b", "daytime stress"),
        (r"\brun_miles\b", "run miles"),
        (r"\bef_pct\b", "running efficiency"),
        (r"\bp10[\u2013-]p90\b", "usual range"),
        (r"\baftermath\b", "post-event recovery"),
    )
    for pat, sub in repls:
        t = re.sub(pat, sub, t)
    return t


def esc_vis(v: Any) -> str:
    if _is_missing(v):
        return EN_DASH
    return esc(_humanize_visible(v))


def _num(v: Any) -> float | None:
    if _is_missing(v):
        return None
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return None


def _fmt(v: Any, nd: int = 1, unit: str = "") -> str:
    f = _num(v)
    if f is None:
        return EN_DASH
    return f"{f:.{nd}f}{unit}"


def _usual_ranges_for_vitals(
    df: pd.DataFrame | None,
    cols: list[str] | tuple[str, ...],
    rec_ctx: dict[str, Any] | None = None,
) -> dict[str, tuple[float | None, float | None, float | None]]:
    """Return (usual, p10, p90) per vital using the same baseline as Today's hero and signal verdicts."""
    out: dict[str, tuple[float | None, float | None, float | None]] = {}
    today = (rec_ctx or {}).get("today") if isinstance(rec_ctx, dict) else None
    if isinstance(today, dict) and today.get("metrics"):
        for m in today["metrics"]:
            k = m.get("key")
            if k in cols:
                usual, p10, p90 = _num(m.get("usual")), _num(m.get("p10")), _num(m.get("p90"))
                if usual is not None or p10 is not None or p90 is not None:
                    out[k] = (usual, p10, p90)
    missing = [c for c in cols if c not in out]
    if missing:
        out.update(vital_usual_ranges(df, missing))
    return out


# ------------------------------------------------------------------ SVG charts (no xmlns URLs)
def _svg_debt_ring(debt: float | None, band: str) -> str:
    val = 0.0 if debt is None else max(0.0, min(100.0, debt))
    r = 46
    circ = 2 * math.pi * r
    dash = circ * (val / 100.0)
    color = {
        "recovered": "var(--good)",
        "fine": "var(--teal)",
        "strained": "var(--amber)",
        "depleted": "var(--bad)",
    }.get(band, "var(--accent)")
    lbl = f"{val:.0f}" if debt is not None else EN_DASH
    return (
        '<svg viewBox="0 0 116 116" width="116" height="116" aria-label="Recovery debt gauge">'
        '<circle cx="58" cy="58" r="46" fill="none" stroke="var(--ring-track)" stroke-width="10"/>'
        f'<circle cx="58" cy="58" r="46" fill="none" stroke="{color}" stroke-width="10" stroke-linecap="round" '
        f'stroke-dasharray="{dash:.1f} {circ:.1f}" transform="rotate(-90 58 58)"/>'
        f'<text x="58" y="56" text-anchor="middle" font-size="25" font-weight="750" fill="var(--ink)">{lbl}</text>'
        '<text x="58" y="74" text-anchor="middle" font-size="10.5" font-weight="600" fill="var(--muted)">DEBT / 100</text>'
        "</svg>"
    )


def _svg_sparkline(
    vals: list[float | None],
    p10: float | None,
    med: float | None,
    p90: float | None,
    label: str,
    hi_good: bool = True,
    nd: int | None = None,
) -> str:
    pts = [(i, _num(v)) for i, v in enumerate(vals)]
    valid = [(i, v) for i, v in pts if v is not None]
    if len(valid) < 3:
        return ""
    w, h, pad_l, pad_r, pad_t, pad_b = 180, 50, 5, 7, 6, 6
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    all_v = [v for _, v in valid] + [b for b in (p10, med, p90) if b is not None]
    lo, hi = min(all_v), max(all_v)
    span = (hi - lo) or 1.0
    lo -= span * 0.14
    hi += span * 0.14
    n = max(1, len(vals) - 1)
    X = lambda i: pad_l + pw * (i / n)
    Y = lambda v: pad_t + ph * (1.0 - (v - lo) / (hi - lo))

    last_i, last_v = valid[-1]
    dot_cls = {"better": "svg-good", "off": "svg-bad"}.get(vital_status(last_v, p10, p90, hi_good, nd=nd), "svg-accent")
    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)} 30-day trend">']
    if p10 is not None and p90 is not None:
        y_top, y_bot = Y(p90), Y(p10)
        parts.append(f'<rect class="svg-band" x="{pad_l}" y="{min(y_top, y_bot):.1f}" width="{pw}" height="{max(abs(y_bot - y_top), 1.5):.1f}" rx="3"/>')
    if med is not None:
        ym = Y(med)
        parts.append(f'<line class="svg-grid-dash" x1="{pad_l}" y1="{ym:.1f}" x2="{w - pad_r}" y2="{ym:.1f}"/>')

    poly = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in valid)
    lx, ly = X(last_i), Y(last_v)
    parts.append(f'<polyline class="svg-spark-line" fill="none" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" points="{poly}"/>')
    parts.append(f'<circle class="{dot_cls}" cx="{lx:.1f}" cy="{ly:.1f}" r="5.5" opacity="0.22"/>')
    parts.append(f'<circle class="{dot_cls}" cx="{lx:.1f}" cy="{ly:.1f}" r="3.2"/>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_bins_chart(chart: dict[str, Any]) -> str:
    bins = [b for b in (chart.get("bins") or []) if b.get("n", 0) >= 3 and _num(b.get("mean")) is not None]
    if len(bins) < 3:
        return ""
    means = [float(b["mean"]) for b in bins]
    lo, hi = min(means), max(means)
    pad_y = max(1.0, (hi - lo) * 0.25)
    y_min, y_max = lo - pad_y, hi + pad_y
    w, h = 340, 125
    lpad, rpad, tpad, bpad = 36, 12, 12, 26
    pw, ph = w - lpad - rpad, h - tpad - bpad
    bw = pw / len(bins)

    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(chart.get("xlab"))} chart">']
    for frac in (0.0, 0.5, 1.0):
        yy = tpad + ph * (1 - frac)
        val = y_min + (y_max - y_min) * frac
        parts.append(f'<line x1="{lpad}" y1="{yy:.1f}" x2="{w - rpad}" y2="{yy:.1f}" stroke="var(--grid)" stroke-width="1"/>')
        parts.append(f'<text x="{lpad - 4}" y="{yy + 3:.1f}" text-anchor="end" font-size="10.5" fill="var(--muted)">{val:.0f}</text>')

    for idx, b in enumerate(bins):
        cx = lpad + bw * (idx + 0.5)
        m = float(b["mean"])
        yy = tpad + ph * (1 - (m - y_min) / max(y_max - y_min, 1e-6))
        bar_h = max(2.0, (tpad + ph) - yy)
        parts.append(
            f'<rect x="{cx - bw * 0.28:.1f}" y="{yy:.1f}" width="{bw * 0.56:.1f}" height="{bar_h:.1f}" '
            'rx="4" fill="var(--accent)" opacity="0.82"/>'
        )
        parts.append(f'<text x="{cx:.1f}" y="{h - 7}" text-anchor="middle" font-size="10.5" fill="var(--muted)">{esc(b["bin"])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_dow_chart(dow_rows: list[dict[str, Any]]) -> str:
    rows = [r for r in dow_rows if _num(r.get("primary")) is not None]
    if len(rows) < 5:
        return ""
    vals = [float(r["primary"]) for r in rows]
    avg = sum(vals) / len(vals)
    lo, hi = min(vals), max(vals)
    span = max(1.0, (hi - lo) * 1.4)
    w, h = 340, 118
    lpad, rpad, tpad, bpad = 36, 12, 14, 24
    pw, ph = w - lpad - rpad, h - tpad - bpad
    step = pw / len(rows)
    y_of = lambda v: tpad + ph * (1 - (v - (avg - span * 0.6)) / max(span * 1.2, 1e-6))
    y0 = max(tpad, min(tpad + ph, y_of(avg)))

    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Weekly rhythm">']
    parts.append(f'<line x1="{lpad}" y1="{y0:.1f}" x2="{w - rpad}" y2="{y0:.1f}" stroke="var(--line-strong)" stroke-dasharray="3 3"/>')
    for idx, r in enumerate(rows):
        v = float(r["primary"])
        cx = lpad + step * (idx + 0.5)
        yy = max(tpad + 4, min(tpad + ph - 4, y_of(v)))
        col = "var(--good)" if v >= avg else "var(--amber)"
        parts.append(f'<line x1="{cx:.1f}" y1="{y0:.1f}" x2="{cx:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="3" stroke-linecap="round"/>')
        parts.append(f'<circle cx="{cx:.1f}" cy="{yy:.1f}" r="4.5" fill="{col}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{h - 6}" text-anchor="middle" font-size="11" fill="var(--muted)">{esc(r["dow"])}</text>')
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ sections
def _vital_range_row(m: dict[str, Any]) -> str:
    lab = _humanize_visible(m.get("label") or m.get("key"))
    if m.get("key") == "hrv":
        lab = "Overnight HRV"
    unit = str(m.get("unit") or "").strip()
    val = _num(m.get("value"))
    usual = _num(m.get("usual"))
    p10 = _num(m.get("p10"))
    p90 = _num(m.get("p90"))
    nd = int(m["nd"]) if m.get("nd") is not None else metric_display_decimals(str(m.get("key") or ""), unit)
    if val is not None and p10 is not None and p90 is not None and m.get("better") is not None:
        status = vital_status(val, p10, p90, bool(m["better"]), nd=nd)
    else:
        status = str(m.get("status") or "normal").lower()
    scls = status if status in ("better", "normal", "off") else "normal"
    slabel = {"better": "Strong", "normal": "Normal", "off": "Off"}.get(scls, "Normal")
    u_sp = (" " + unit) if (unit and not unit.startswith("/")) else unit
    val_s = _fmt(val, nd, u_sp)
    usu_s = _fmt(usual, nd, u_sp)

    bar_html = ""
    if val is not None and p10 is not None and p90 is not None and p90 > p10:
        b_val = float(f"{val:.{nd}f}")
        b_p10 = float(f"{p10:.{nd}f}")
        b_p90 = float(f"{p90:.{nd}f}")
        b_usu = float(f"{usual:.{nd}f}") if usual is not None else None
        if b_p90 <= b_p10:
            b_val, b_p10, b_p90, b_usu = val, p10, p90, usual
        span = b_p90 - b_p10
        lo = min(b_p10 - span * 0.45, b_val - span * 0.12)
        hi = max(b_p90 + span * 0.45, b_val + span * 0.12)
        denom = max(hi - lo, 1e-6)
        pct = lambda x: max(2.0, min(98.0, 100.0 * (x - lo) / denom))
        b_left = pct(b_p10)
        b_width = max(4.0, pct(b_p90) - b_left)
        v_pos = pct(b_val)
        u_pos = pct(b_usu) if b_usu is not None else None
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
        else (f"Usual {usu_s}" if usual is not None else "Building baseline")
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


def _render_today(df: pd.DataFrame, ctx: dict[str, Any]) -> str:
    rec = ctx.get("recovery") or {}
    today = rec.get("today")
    if isinstance(today, dict) and "band" in today:
        band = str(today.get("band") or "fine")
        debt = _num(today.get("debt"))
        trend = _num(today.get("trend_7d"))
        clear_n = today.get("nights_to_clear")
        off_n = today.get("last_night_off")
        ring = _svg_debt_ring(debt, band)

        pills = []
        if off_n is not None and int(off_n) > 0:
            pills.append(f'<span class="stat-pill bad">{int(off_n)} of 5 signals off</span>')
        if trend is not None:
            cls = "good" if trend <= -2 else ("bad" if trend >= 4 else "neutral")
            pills.append(f'<span class="stat-pill {cls}">7d trend {trend:+.0f}</span>')
        if clear_n is not None:
            n_word = "night" if int(clear_n) == 1 else "nights"
            msg = "Recovery debt clear" if clear_n == 0 else f"~{clear_n} {n_word} to clear"
            pills.append(f'<span class="stat-pill neutral">{esc(msg)}</span>')

        sick = today.get("sick") or {}
        sick_lvl = sick.get("level", "")
        sick_html = ""
        if sick_lvl in ("watch", "likely"):
            cls = "callout-bad" if sick_lvl == "likely" else "callout-amber"
            sick_html = (
                f'<div class="callout {cls}">'
                f'<strong>Health watch: {esc_vis(sick.get("headline"))}</strong>'
                f'<span>{esc_vis(sick.get("advice"))}</span>'
                "</div>"
            )
        elif sick_lvl == "clear":
            sick_html = f'<div class="ctx-strip"><span>Health watch: <strong>Clear</strong> \u2014 {esc_vis(sick.get("advice"))}</span></div>'

        metrics = [m for m in (today.get("metrics") or []) if m.get("value") is not None]
        by_key = {m.get("key"): m for m in metrics if m.get("key")}
        vital_keys = ("hrv", "rhr", "sleep_stress", "in_bed_h")
        vital_rows = [_vital_range_row(by_key[k]) for k in vital_keys if k in by_key]
        shown_keys = {k for k in vital_keys if k in by_key}
        if not vital_rows:
            for m in metrics[:4]:
                vital_rows.append(_vital_range_row(m))
                shown_keys.add(m.get("key"))
        vitals_html = f'<div class="vital-list">{"".join(vital_rows)}</div>' if vital_rows else ""

        extra_tiles = []
        for m in metrics:
            if m.get("key") in shown_keys:
                continue
            status = m.get("status", "normal")
            nd = int(m["nd"]) if m.get("nd") is not None else metric_display_decimals(str(m.get("key") or ""), str(m.get("unit") or ""))
            u = f" {m['unit']}" if m.get("unit") else ""
            val_s = _fmt(m["value"], nd)
            usu_num = _num(m.get("usual"))
            if usu_num is not None:
                usu = f"usual {_fmt(usu_num, nd)}{u}"
            else:
                usu = "building baseline"
            extra_tiles.append(
                '<div class="metric-tile">'
                f'<div class="metric-head"><span class="dot dot-{esc(status)}"></span><span class="metric-lab">{esc_vis(m["label"])}</span></div>'
                f'<div class="metric-val">{esc(val_s)}{esc(u) if u else ""}</div>'
                f'<div class="metric-usu">{esc(usu)}</div>'
                "</div>"
            )

        drv_html = "".join(f"<li>{esc_vis(d)}</li>" for d in (today.get("drivers") or [])[:4])
        ton_html = "".join(f"<li>{esc_vis(t)}</li>" for t in (today.get("tonight") or [])[:4])
        return (
            '<section id="today" class="sec">'
            '<div class="card hero">'
            '<div class="hero-top">'
            f'<div class="hero-ring">{ring}</div>'
            '<div class="hero-summary">'
            f'<div class="eyebrow">Today &middot; {esc(today.get("date"))}</div>'
            f'<div class="band-headline band-text-{esc(band)}">{esc(band.capitalize())}</div>'
            f'<p class="verdict">{esc_vis(today.get("verdict"))}</p>'
            f'<div class="hero-pills">{"".join(pills)}</div>'
            "</div></div>"
            + sick_html
            + vitals_html
            + (f'<div class="metric-grid">{"".join(extra_tiles[:6])}</div>' if extra_tiles else "")
            + (f'<div class="hero-block"><div class="subhead">What is driving today</div><ul class="clean-list">{drv_html}</ul></div>' if drv_html else "")
            + (f'<div class="hero-block tonight-box"><div class="subhead">Tonight</div><ul class="action-list">{ton_html}</ul></div>' if ton_html else "")
            + "</div></section>"
        )

    act_sum = ctx.get("activities_summary") or {}
    last_date = df["date"].max().strftime("%Y-%m-%d") if (df is not None and not df.empty) else EN_DASH
    return (
        '<section id="today" class="sec">'
        '<div class="card hero">'
        f'<div class="eyebrow">Activity overview &middot; {esc(last_date)}</div>'
        '<div class="band-headline">Activities Ready</div>'
        '<p class="verdict">Sleep and HRV metrics are not present in your connected sources, so overnight recovery debt is skipped.</p>'
        '<div class="metric-grid">'
        f'<div class="metric-tile"><div class="metric-lab">Activities</div><div class="metric-val">{esc(act_sum.get("total_activities", 0))}</div></div>'
        f'<div class="metric-tile"><div class="metric-lab">Total runs</div><div class="metric-val">{esc(act_sum.get("total_runs", 0))}</div></div>'
        f'<div class="metric-tile"><div class="metric-lab">30d run miles</div><div class="metric-val">{esc(act_sum.get("miles_30d", 0))} mi</div></div>'
        "</div></div></section>"
    )


def _render_sparklines(df: pd.DataFrame, ctx: dict[str, Any] | None = None) -> str:
    if df is None or df.empty:
        return ""
    tail = df.tail(30)
    specs = [
        ("hrv", "Overnight HRV", "ms", True, 0),
        ("rhr", "Resting HR", "bpm", False, 0),
        ("score", "Sleep score", "pts", True, 0),
        ("sleep_stress", "Sleep stress", "", False, 0),
        ("in_bed_h", "Time in bed", "h", True, 1),
        ("day_steps", "Daily steps", "", True, 0),
    ]
    rec_ctx = (ctx or {}).get("recovery") if isinstance(ctx, dict) else None
    baselines = _usual_ranges_for_vitals(df, [c for c, *_ in specs], rec_ctx)
    cards = []
    for col, lab, unit, hi_good, nd in specs:
        if col not in tail.columns:
            continue
        vals = [_num(v) for v in tail[col].tolist()]
        valid = [v for v in vals if v is not None]
        if len(valid) < 5:
            continue
        med, p10, p90 = baselines.get(col, (None, None, None))
        svg = _svg_sparkline(vals, p10, med, p90, lab, hi_good=hi_good, nd=nd)
        if not svg:
            continue
        u_sp = (" " + unit) if unit else ""
        latest = f"{valid[-1]:,.{nd}f}{u_sp}"
        if p10 is not None and p90 is not None:
            foot = f"normal {_fmt(p10, nd)}{EN_DASH}{_fmt(p90, nd)}{u_sp}"
        else:
            foot = f"30d med {float(np.median(valid)):,.{nd}f}"
        cards.append(
            '<div class="spark-card">'
            f'<div class="spark-top"><span class="spark-lab">{esc(lab)}</span><span class="spark-val">{esc(latest)}</span></div>'
            f'{svg}<div class="spark-foot">{esc(foot)}</div></div>'
        )
    if not cards:
        return ""
    return (
        '<section class="sec">'
        '<div class="sec-head"><h2>Last 30 days</h2><span class="sec-note">Shaded band = your usual clean-home normal range</span></div>'
        f'<div class="spark-grid">{"".join(cards)}</div>'
        "</section>"
    )


def _lede(f: Finding) -> str:
    if f.extra.get("lede"):
        return _humanize_visible(f.extra["lede"])
    t = _humanize_visible(f.text)
    first = _SENT_SPLIT.split(t, maxsplit=1)[0].strip()
    if len(first) > 220:
        first = first[:205].rsplit(" ", 1)[0].rstrip(",;:") + "\u2026"
    return first if first.endswith((".", "\u2026", ")")) else first + "."


def _finding_card(f: Finding, include_chart: bool = True) -> str:
    conf_cls = f"chip-{f.confidence}"
    chart_html = ""
    if include_chart and isinstance(f.chart, dict) and f.chart.get("type") == "bins":
        chart_html = _svg_bins_chart(f.chart)
    title_txt = f.extra.get("plain_title") or f.title
    lede_txt = _lede(f)
    det_html = ""
    if f.details:
        lis = "".join(f"<li>{esc(d)}</li>" for d in f.details[:10])
        det_html = f'<details class="num-details"><summary>See the numbers</summary><ul class="num-list">{lis}</ul></details>'
    return (
        f'<article class="card dir-{esc(f.direction)}">'
        '<div class="card-meta">'
        f'<span class="mod-pill">{esc(MODULE_LABELS.get(f.module, f.module))}</span>'
        f'<span class="chip {esc(conf_cls)}">{esc(f.confidence)}</span>'
        + (f'<span class="chip chip-muted">{esc(f.n_text)}</span>' if f.n_text else "")
        + "</div>"
        f"<h3>{esc_vis(title_txt)}</h3>"
        f'<p class="lede">{esc_vis(lede_txt)}</p>'
        + (f'<div class="chart">{chart_html}</div>' if chart_html else "")
        + det_html
        + "</article>"
    )


def _render_insights(df: pd.DataFrame, findings: list[Finding], ctx: dict[str, Any], activities: list[dict[str, Any]] | None = None) -> tuple[str, dict[str, Any] | None]:
    deep_data = ctx.get("deep_insights") if isinstance(ctx, dict) else None
    if not isinstance(deep_data, dict) or not deep_data.get("cards"):
        if deep_data is None and df is not None and not df.empty:
            try:
                deep_data = compute_cards_from_frames(df, activities=activities)
            except Exception:
                deep_data = None

    if isinstance(deep_data, dict) and deep_data.get("cards"):
        sec = render_deep_insights_section(deep_data, max_visible=8)
        if sec:
            return sec, deep_data

    ranked = sorted(
        [f for f in findings if f.confidence in ("high", "medium", "lead") and f.id != "rec_today" and not f.extra.get("no_headline")],
        key=lambda f: -f.rank,
    )
    if not ranked:
        ranked = [f for f in findings if f.confidence == "info" and f.id not in ("rec_today", "rec_last30")][:4]
    if not ranked:
        return "", deep_data
    cards = "".join(_finding_card(f, include_chart=True) for f in ranked[:6])
    return (
        '<section id="insights" class="sec">'
        '<div class="sec-head"><h2>Personal insights</h2><span class="sec-note">Statistically checked against your own baseline (block bootstrap + FDR)</span></div>'
        f"{cards}</section>"
    ), deep_data


def _render_week(ctx: dict[str, Any]) -> str:
    rhy = ctx.get("rhythm") or {}
    ideal = rhy.get("ideal_week")
    if not ideal:
        return ""
    targets = rhy.get("targets") or {}
    dow_svg = _svg_dow_chart(rhy.get("dow") or [])
    rows_html = "".join(
        f"<tr><td><strong>{esc(r['day'])}</strong></td><td>{esc(r['run'])}</td><td>{esc(r['bed'])}</td><td>{esc_vis(r['note'])}</td></tr>"
        for r in ideal
    )
    return (
        '<section id="week" class="sec">'
        '<div class="sec-head"><h2>Weekly rhythm &amp; ideal week</h2>'
        '<span class="sec-note">Computed from your clean home nights</span></div>'
        '<div class="target-row">'
        f'<span class="target-chip">Target bedtime <strong>{esc(targets.get("bed"))}</strong></span>'
        f'<span class="target-chip target-warn">Bedtime ceiling <strong>{esc(targets.get("bed_ceiling"))}</strong></span>'
        f'<span class="target-chip">Target in bed <strong>{esc(targets.get("in_bed_h"))} h</strong></span>'
        "</div>"
        + (f'<div class="card"><div class="chart">{dow_svg}</div></div>' if dow_svg else "")
        + '<div class="card table-card"><div class="table-wrap">'
        "<table><thead><tr><th>Day</th><th>Activity</th><th>Lights out</th><th>Why</th></tr></thead>"
        f"<tbody>{rows_html}</tbody></table></div></div></section>"
    )


def _render_skipped(skipped: list[SkippedModule]) -> str:
    if not skipped:
        return ""
    items = "".join(f"<li><strong>{esc(s.label)}:</strong> {esc_vis(s.reason)}</li>" for s in skipped)
    return (
        '<section class="sec">'
        '<div class="card dir-neutral">'
        '<div class="eyebrow">Skipped modules (missing metrics)</div>'
        f'<ul class="clean-list" style="margin-top:8px">{items}</ul>'
        "</div></section>"
    )


def _render_details(df: pd.DataFrame, findings: list[Finding], deep_data: dict[str, Any] | None = None) -> str:
    drawers: list[str] = []
    if isinstance(deep_data, dict) and deep_data.get("cards"):
        extra = render_extra_deep_cards_drawer(deep_data, start_index=8)
        if extra:
            drawers.append(extra)

    by_mod: dict[str, list[Finding]] = {}
    for f in findings:
        if f.id == "rec_today":
            continue
        by_mod.setdefault(f.module, []).append(f)

    for mod, fs in by_mod.items():
        fs_sorted = sorted(fs, key=lambda x: -x.rank)
        body = "".join(_finding_card(f, include_chart=True) for f in fs_sorted)
        drawers.append(
            '<details class="mod-drawer">'
            f'<summary><span class="drawer-title">{esc(MODULE_LABELS.get(mod, mod))}</span>'
            f'<span class="drawer-count">{len(fs_sorted)} {"item" if len(fs_sorted) == 1 else "items"}</span></summary>'
            f'<div class="drawer-body">{body}</div></details>'
        )

    cov = coverage_summary(df)
    cov_html = ""
    if not cov.empty:
        rows = "".join(
            f"<tr><td>{esc(yr)}</td><td>{int(r['days'])}</td><td>{int(r['sleep_nights'])}</td>"
            f"<td>{int(r['hrv_nights'])}</td><td>{int(r['run_days'])}</td></tr>"
            for yr, r in cov.iterrows()
        )
        cov_html = (
            '<details class="mod-drawer"><summary><span class="drawer-title">Data coverage</span>'
            f'<span class="drawer-count">{len(df)} total days</span></summary>'
            '<div class="drawer-body"><div class="table-wrap"><table>'
            "<thead><tr><th>Year</th><th>Days</th><th>Sleep</th><th>HRV</th><th>Run days</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div></div></details>"
        )

    if not drawers and not cov_html:
        return ""
    return (
        '<section id="details" class="sec">'
        '<div class="sec-head"><h2>All findings &amp; coverage</h2><span class="sec-note">Includes honest nulls where no reliable effect was found</span></div>'
        f'{"".join(drawers)}{cov_html}</section>'
    )


CSS = """
:root {
  --bg: #05060a; --surface: #0b0d14; --surface-2: #121624; --ink: #f3f5fa;
  --ink-2: #b8c2d6; --muted: #7b869e; --line: rgba(255, 255, 255, 0.08);
  --line-strong: rgba(255, 255, 255, 0.16); --shadow: 0 2px 12px rgba(0,0,0,0.45);
  --good: #3ddc97; --good-soft: rgba(61, 220, 151, 0.14); --teal: #38bdf8; --teal-soft: rgba(56, 189, 248, 0.13);
  --amber: #facc15; --amber-soft: rgba(250, 204, 21, 0.14); --bad: #fb7185; --bad-soft: rgba(251, 113, 133, 0.15);
  --accent: #fc4c02; --accent-soft: rgba(252, 76, 2, 0.16); --info: #38bdf8; --info-soft: rgba(56, 189, 248, 0.13);
  --neutral: #8b95aa; --neutral-soft: rgba(139, 149, 170, 0.14); --grid: rgba(255, 255, 255, 0.07);
  --ring-track: rgba(255, 255, 255, 0.10);
}
*, *::before, *::after { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  overflow-x: hidden;
}
.topbar { position: sticky; top: 0; z-index: 60; background: rgba(5, 6, 10, 0.92); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px); border-bottom: 1px solid var(--line); }
.topbar-inner { max-width: 960px; margin: 0 auto; padding: 9px 16px 6px; }
.brand-row { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.wordmark { font-family: ui-serif, Georgia, serif; font-size: 20px; font-weight: 700; color: var(--ink); display: inline-flex; align-items: center; gap: 7px; }
.wordmark-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--good); display: inline-block; }
.freshness { font-size: 12px; color: var(--muted); }
.nav-scroll { display: flex; gap: 6px; padding: 6px 0 3px; overflow-x: auto; scrollbar-width: none; }
.nav-scroll::-webkit-scrollbar { display: none; }
.nav-pill {
  flex: 0 0 auto; display: inline-flex; align-items: center; justify-content: center;
  min-height: 32px; padding: 0 11px; border-radius: 999px; font-size: 12.5px; font-weight: 600;
  color: var(--ink-2); background: var(--surface); border: 1px solid var(--line); text-decoration: none; white-space: nowrap;
}
.nav-pill:hover { border-color: var(--line-strong); color: var(--ink); }
@media (min-width: 1024px) {
  .topbar-inner { display: flex; align-items: center; justify-content: space-between; gap: 16px; padding: 10px 24px; }
  .brand-row { flex: 0 0 auto; gap: 12px; align-items: baseline; }
  .nav-scroll { padding: 0; }
}
main { max-width: 960px; margin: 0 auto; padding: 10px 16px 36px; }
@media (min-width: 1200px) {
  .topbar-inner, main { max-width: 1280px; padding-left: 28px; padding-right: 28px; }
  main { padding-top: 16px; padding-bottom: 44px; }
}
.sec { margin-top: 22px; scroll-margin-top: 90px; }
.sec-head { display: flex; flex-direction: column; gap: 2px; margin-bottom: 10px; }
h2 { font-family: ui-serif, Georgia, serif; margin: 0; font-size: 22px; font-weight: 700; color: var(--ink); }
.sec-note { font-size: 12px; color: var(--muted); }
h3 { margin: 2px 0 4px; font-size: 17px; font-weight: 700; line-height: 1.3; color: var(--ink); }
p { margin: 5px 0; color: var(--ink-2); }
p.lede { font-size: 14.5px; color: var(--ink); }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 16px; padding: 14px 16px; margin: 10px 0; box-shadow: var(--shadow); }
.card.dir-good { border-left: 3.5px solid var(--good); }
.card.dir-bad { border-left: 3.5px solid var(--bad); }
.card.dir-neutral { border-left: 3.5px solid var(--line-strong); }
svg { display: block; width: 100%; height: auto; }
.hero-top { display: flex; align-items: center; gap: 16px; }
.hero-ring { flex: 0 0 116px; width: 116px; }
.hero-summary { flex: 1 1 auto; min-width: 0; }
.eyebrow { font-size: 11px; font-weight: 700; letter-spacing: 0.08em; color: var(--muted); text-transform: uppercase; }
.band-headline { font-size: 25px; font-weight: 750; line-height: 1.15; margin: 3px 0 4px; }
.band-text-recovered { color: var(--good); } .band-text-fine { color: var(--teal); }
.band-text-strained { color: var(--amber); } .band-text-depleted { color: var(--bad); }
.verdict { font-size: 14.5px; line-height: 1.45; margin: 4px 0 8px; color: var(--ink-2); }
.hero-pills { display: flex; flex-wrap: wrap; gap: 6px; }
.stat-pill { font-size: 12px; font-weight: 600; padding: 3px 9px; border-radius: 999px; }
.stat-pill.good { background: var(--good-soft); color: var(--good); }
.stat-pill.bad { background: var(--bad-soft); color: var(--bad); }
.stat-pill.neutral { background: var(--surface-2); color: var(--ink-2); }
.callout { margin-top: 12px; padding: 10px 12px; border-radius: 12px; font-size: 13.5px; display: flex; flex-direction: column; gap: 2px; }
.callout-amber { background: var(--amber-soft); border: 1px solid rgba(250,204,21,0.3); }
.callout-bad { background: var(--bad-soft); border: 1px solid rgba(251,113,133,0.35); }
.ctx-strip { margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--line); font-size: 13px; color: var(--muted); }
.vital-list { margin-top: 14px; display: grid; grid-template-columns: 1fr; gap: 10px; }
@media (min-width: 640px) { .vital-list { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px 18px; } }
.vital-row { background: var(--surface-2); border-radius: 12px; padding: 9px 11px; }
.vital-top { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
.vital-lab { font-size: 12.5px; font-weight: 600; color: var(--ink-2); }
.vital-right { display: inline-flex; align-items: center; gap: 6px; }
.vital-val { font-size: 16px; font-weight: 700; color: var(--ink); }
.vital-badge { font-size: 10.5px; font-weight: 700; padding: 1.5px 7px; border-radius: 999px; }
.badge-better { background: var(--good-soft); color: var(--good); }
.badge-normal { background: var(--teal-soft); color: var(--teal); }
.badge-off { background: var(--bad-soft); color: var(--bad); }
.vbar-track { position: relative; height: 8px; border-radius: 999px; background: rgba(255,255,255,0.07); margin: 7px 0 5px; overflow: hidden; }
.vbar-band { position: absolute; top: 0; bottom: 0; background: rgba(56, 189, 248, 0.25); border-radius: 999px; }
.vbar-usual { position: absolute; top: 1px; bottom: 1px; width: 2px; background: var(--ink-2); opacity: 0.7; transform: translateX(-1px); }
.vbar-dot { position: absolute; top: 50%; width: 10px; height: 10px; border-radius: 50%; transform: translate(-50%, -50%); border: 1.5px solid var(--bg); }
.vital-sub { font-size: 11px; color: var(--muted); }
.metric-grid { margin-top: 12px; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
@media (min-width: 480px) { .metric-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
.metric-tile { background: var(--surface-2); border-radius: 12px; padding: 9px 10px; min-width: 0; }
.metric-head { display: flex; align-items: center; gap: 5px; margin-bottom: 3px; }
.metric-lab { font-size: 11.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.metric-val { font-size: 16px; font-weight: 700; color: var(--ink); line-height: 1.2; }
.metric-usu { font-size: 11px; color: var(--muted); margin-top: 2px; }
.dot { width: 7px; height: 7px; border-radius: 50%; flex: 0 0 7px; }
.dot-better { background: var(--good); } .dot-normal { background: var(--teal); } .dot-off { background: var(--bad); }
.hero-block { margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--line); }
.subhead { font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); margin-bottom: 6px; }
.clean-list, .action-list, .num-list { margin: 0; padding-left: 18px; color: var(--ink-2); font-size: 14px; }
.clean-list li, .action-list li, .num-list li { margin: 4px 0; }
.tonight-box { background: var(--teal-soft); border-radius: 12px; padding: 12px 14px; border-top: none; }
.tonight-box .subhead { color: var(--teal); }
.spark-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
@media (min-width: 540px) { .spark-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
.spark-card { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 10px 12px; box-shadow: var(--shadow); }
.spark-top { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 4px; gap: 4px; }
.spark-lab { font-size: 12px; font-weight: 600; color: var(--muted); }
.spark-val { font-size: 15px; font-weight: 700; color: var(--ink); }
.spark-foot { font-size: 11px; color: var(--muted); margin-top: 2px; }
.insights-grid { display: grid; grid-template-columns: 1fr; gap: 12px; }
@media (min-width: 720px) { .insights-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (min-width: 1200px) { .insights-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
.insights-grid .card { margin: 0; display: flex; flex-direction: column; }
.insight-card .chart { margin: 8px 0 6px; }
.ins-action { margin-top: auto; padding: 8px 10px; border-radius: 10px; background: var(--surface-2); font-size: 13.5px; color: var(--ink-2); }
.ins-action strong { color: var(--teal); }
.card-meta { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 4px; }
.mod-pill { font-size: 11px; font-weight: 650; color: var(--ink-2); background: var(--surface-2); padding: 2px 8px; border-radius: 6px; }
.chip { font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px; }
.chip-high { background: var(--good-soft); color: var(--good); }
.chip-medium { background: var(--accent-soft); color: var(--accent); }
.chip-lead { background: var(--amber-soft); color: var(--amber); }
.chip-info { background: var(--info-soft); color: var(--info); }
.chip-null, .chip-muted { background: var(--neutral-soft); color: var(--muted); }
.target-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
.target-chip { font-size: 12.5px; color: var(--ink-2); background: var(--surface); border: 1px solid var(--line); padding: 5px 11px; border-radius: 999px; }
.target-warn strong { color: var(--amber); }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 7px 6px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { font-size: 11px; text-transform: uppercase; color: var(--muted); }
.num-details { margin-top: 8px; font-size: 13px; }
.num-details summary { cursor: pointer; font-weight: 600; color: var(--accent); }
.mod-drawer { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; margin: 8px 0; overflow: hidden; }
.mod-drawer summary { cursor: pointer; padding: 12px 14px; font-weight: 650; display: flex; justify-content: space-between; align-items: center; }
.drawer-count { font-size: 12px; color: var(--muted); font-weight: 500; }
.drawer-body { padding: 0 12px 12px; }
.footer-note { margin-top: 24px; padding-top: 14px; border-top: 1px solid var(--line); font-size: 12px; color: var(--muted); }
/* SVG theme colors */
.svg-muted { fill: var(--muted); }
.svg-label { fill: var(--ink-2); }
.svg-good { fill: var(--good); }
.svg-bad { fill: var(--bad); }
.svg-amber { fill: var(--amber); }
.svg-teal { fill: var(--teal); }
.svg-accent { fill: var(--accent); }
.svg-neutral { fill: var(--neutral); }
.svg-line-good { stroke: var(--good); }
.svg-line-bad { stroke: var(--bad); }
.svg-line-amber { stroke: var(--amber); }
.svg-line-accent { stroke: var(--accent); }
.svg-spark-line { stroke: var(--teal); }
.svg-band { fill: rgba(56, 189, 248, 0.16); }
.svg-grid { stroke: var(--grid); stroke-width: 1; }
.svg-grid-dash { stroke: var(--line-strong); stroke-width: 1; stroke-dasharray: 3 3; }
.svg-axis { stroke: var(--line-strong); stroke-width: 1.2; }
.svg-shade-amber { fill: rgba(250, 204, 21, 0.12); }
"""


def render_report_html(
    df: pd.DataFrame,
    findings: list[Finding],
    ctx: dict[str, Any],
    skipped: list[SkippedModule] | None = None,
    sources_used: list[str] | None = None,
    extra_section_html: str = "",
    extra_nav_pill: str = "",
    activities: list[dict[str, Any]] | None = None,
    privacy_cfg: PrivacyConfig | None = None,
) -> str:
    skipped = skipped or []
    src_txt = ", ".join(sources_used) if sources_used else "local cache"
    last_date = df["date"].max().strftime("%Y-%m-%d") if (df is not None and not df.empty) else dt.date.today().isoformat()

    universe_html = ""
    universe_nav = ""
    universe_style = ""
    if activities:
        u_payload = build_universe_payload(df, activities, privacy_cfg=privacy_cfg)
        if (u_payload.get("flags") or {}).get("has_activities"):
            universe_html = render_universe_sections_html(u_payload)
            universe_style = UNIVERSE_CSS
            flags = u_payload.get("flags") or {}
            if flags.get("has_gps"):
                universe_nav += '<a class="nav-pill" href="#open">Globe</a>'
            if flags.get("has_map"):
                universe_nav += '<a class="nav-pill" href="#map">Map</a>'
            if flags.get("has_race"):
                universe_nav += '<a class="nav-pill" href="#races">Replay</a>'

    insights_html, deep_data = _render_insights(df, findings, ctx, activities=activities)

    body = (
        '<header class="topbar"><div class="topbar-inner">'
        '<div class="brand-row">'
        '<span class="wordmark"><span class="wordmark-dot"></span>Aura</span>'
        f'<span class="freshness">Through {esc(last_date)} &middot; {esc(src_txt)}</span>'
        "</div>"
        '<nav class="nav-scroll">'
        + universe_nav
        + '<a class="nav-pill" href="#today">Today</a>'
        '<a class="nav-pill" href="#insights">Insights</a>'
        '<a class="nav-pill" href="#week">Week</a>'
        '<a class="nav-pill" href="#details">Details</a>'
        + extra_nav_pill
        + "</nav></div></header>"
        "<main>"
        + universe_html
        + extra_section_html
        + _render_today(df, ctx)
        + _render_sparklines(df, ctx)
        + insights_html
        + _render_week(ctx)
        + _render_skipped(skipped)
        + _render_details(df, findings, deep_data=deep_data)
        + '<footer class="footer-note">'
        "Generated locally on your device. No health data is uploaded anywhere unless you run Ask Aura with an external LLM. "
        "Aura is an informational wellness tool, not a medical device."
        "</footer></main>"
    )

    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Aura Health Report ({esc(last_date)})</title>"
        f"<style>{CSS}{universe_style}</style></head><body>{body}</body></html>"
    )


def render_findings_markdown(
    df: pd.DataFrame,
    findings: list[Finding],
    skipped: list[SkippedModule] | None = None,
) -> str:
    last_date = df["date"].max().strftime("%Y-%m-%d") if (df is not None and not df.empty) else dt.date.today().isoformat()
    lines = [
        f"# Aura Health Findings ({last_date})",
        "",
        f"Days in dataset: {len(df)} | Not a medical device.",
        "",
    ]
    for f in sorted(findings, key=lambda x: -x.rank):
        lines.append(f"## {f.title} [{f.confidence}]")
        lines.append(f.text)
        if f.details:
            for d in f.details[:6]:
                lines.append(f"- {d}")
        lines.append("")
    if skipped:
        lines.append("## Skipped Modules")
        for s in skipped:
            lines.append(f"- **{s.label}**: {s.reason}")
        lines.append("")
    return "\n".join(lines)


def findings_to_json(findings: list[Finding]) -> list[dict[str, Any]]:
    return [
        {
            "id": f.id,
            "module": f.module,
            "title": f.title,
            "text": f.text,
            "confidence": f.confidence,
            "n_text": f.n_text,
            "direction": f.direction,
        }
        for f in findings
    ]


def write_report_bundle(
    df: pd.DataFrame,
    findings: list[Finding],
    ctx: dict[str, Any],
    skipped: list[SkippedModule] | None = None,
    sources_used: list[str] | None = None,
    base_dir: Path | None = None,
    html_filename: str | None = None,
    activities: list[dict[str, Any]] | None = None,
    privacy_cfg: PrivacyConfig | None = None,
) -> dict[str, Path]:
    target_dir = ensure_private_dir(out_dir(base_dir))
    date_tag = df["date"].max().strftime("%Y-%m-%d") if (df is not None and not df.empty) else dt.date.today().isoformat()
    html_name = html_filename or f"aura-report-{date_tag}.html"
    html_path = target_dir / html_name
    latest_html = target_dir / "latest.html"
    md_path = target_dir / f"FINDINGS-{date_tag}.md"
    json_path = target_dir / "latest_findings.json"

    html_content = render_report_html(
        df,
        findings,
        ctx,
        skipped=skipped,
        sources_used=sources_used,
        activities=activities,
        privacy_cfg=privacy_cfg,
    )
    md_content = render_findings_markdown(df, findings, skipped=skipped)
    json_content = json.dumps(findings_to_json(findings), indent=2)

    html_path.write_text(html_content, encoding="utf-8")
    latest_html.write_text(html_content, encoding="utf-8")
    md_path.write_text(md_content, encoding="utf-8")
    json_path.write_text(json_content, encoding="utf-8")
    for p in (html_path, latest_html, md_path, json_path):
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass
    return {"html": html_path, "latest_html": latest_html, "markdown": md_path, "findings_json": json_path}

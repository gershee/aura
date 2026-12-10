"""Aura v3 - Training section renderer (HTML + FINDINGS markdown lines).

Reads ctx["training"] (aura.modules.training.run) and renders:
  verdict + number tiles, weekly-miles bars (look-back history + planned weeks), intensity bar,
  economy trend, ranked insights, and the coaching game plan (today, this week, week list, rules).
Everything is defensive: a missing sub-block just drops that card.
"""
from __future__ import annotations

import datetime as dt
import html
import math
import re
from typing import Any

EN_DASH = "\u2013"

TRAINING_CSS = """
.tr-tiles { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 7px; margin: 10px 0; }
.tr-tile { background: var(--surface-2); border-radius: 12px; padding: 9px 10px; }
.tr-tile .tv { font-size: 19px; font-weight: 700; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }
.tr-tile .tl { font-size: 11.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.tr-tile .ts { font-size: 12px; color: var(--ink-2); }
.tr-verdict { font-size: 15.5px; line-height: 1.5; margin: 0 0 8px; }
.tr-plan-head { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 10px; }
.tr-today { border-left: 4px solid var(--accent); }
.tr-today.warn { border-left-color: var(--amber); }
.tr-week { border: 1px solid var(--line); border-radius: 12px; padding: 9px 11px; margin: 7px 0; background: var(--surface); }
.tr-week.now { border-color: var(--accent); box-shadow: 0 0 0 2px var(--accent-soft); }
.tr-week.cut { background: var(--surface-2); }
.tr-week summary { cursor: pointer; list-style: none; display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; }
.tr-week summary::-webkit-details-marker { display: none; }
.tr-wk { font-weight: 700; min-width: 34px; }
.tr-dates { color: var(--muted); font-size: 13px; }
.tr-miles { font-weight: 700; font-variant-numeric: tabular-nums; }
.tr-sum { flex-basis: 100%; font-size: 13.5px; color: var(--ink-2); }
.tr-days { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13.5px; }
.tr-days td { padding: 4px 4px; border-top: 1px solid var(--line); vertical-align: top; }
.tr-days td.d { font-weight: 700; width: 38px; white-space: nowrap; }
.tr-days td.m { width: 56px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.tr-phase { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; padding: 2px 7px; border-radius: 999px; background: var(--neutral-soft); color: var(--ink-2); }
.tr-phase.base { background: var(--teal-soft); color: var(--teal); }
.tr-phase.build { background: var(--accent-soft); color: var(--accent); }
.tr-phase.peak { background: var(--amber-soft); color: var(--amber); }
.tr-phase.taper, .tr-phase.race { background: var(--info-soft); color: var(--info); }
.tr-phase.cutback { background: var(--neutral-soft); color: var(--muted); }
.tr-rules li { margin: 5px 0; }
.tr-disc { font-size: 12.5px; color: var(--muted); margin-top: 8px; }
"""


def esc(s: Any) -> str:
    return html.escape("" if s is None else str(s), quote=True)


def _f(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(x) or math.isinf(x)) else x


def _fmt(v: Any, nd: int = 1, unit: str = "") -> str:
    x = _f(v)
    return EN_DASH if x is None else f"{x:.{nd}f}{unit}"


def _pace(v: Any) -> str:
    x = _f(v)
    if x is None:
        return EN_DASH
    s = int(round(x * 60))
    return f"{s // 60}:{s % 60:02d}/mi"


def _date(s: Any, fmt: str = "%b %-d") -> str:
    try:
        return dt.date.fromisoformat(str(s)[:10]).strftime(fmt)
    except Exception:  # noqa: BLE001
        return str(s or "")


_SPLIT = re.compile(r"(?<=[a-z0-9)%\]]\.)\s+(?=[A-Z])")


def _split_sentences(t: str) -> list[str]:
    return [x.strip() for x in _SPLIT.split(_txt(t)) if x.strip()]


def _txt(s: Any) -> str:
    return " ".join(str(s or "").split())


_PATH_RE = re.compile(r"(?:/(?:Users|home)/\S+|[A-Za-z]:\\\S+)")


def _humanize_visible(s: Any) -> str:
    t = "" if s is None else str(s)
    t = _PATH_RE.sub("", t)
    t = re.sub(r"\bhr_ok\b", "reliable-HR", t)
    t = re.sub(r"\billness_like\b", "illness-like", t)
    t = re.sub(r"\baftermath\b", "post-event recovery", t)
    t = t.replace("->", "\u2192").replace(">=", "\u2265").replace("<=", "\u2264")
    return " ".join(t.split())


def esc_vis(s: Any) -> str:
    return html.escape(_humanize_visible(s), quote=True)


# ------------------------------------------------------------------ SVG
def svg_train_weeks(weekly: list[dict], plan_weeks: list[dict]) -> str:
    """History bars (solid) then planned bars (outlined); current week highlighted."""
    hist = [(r.get("week_start"), _f(r.get("miles")) or 0.0, bool(r.get("partial"))) for r in (weekly or [])]
    plan = [(w.get("start"), _f(w.get("target_miles")) or 0.0, bool(w.get("is_current")), bool(w.get("is_cutback"))) for w in (plan_weeks or [])]
    cur_done = {h[0]: h[1] for h in hist if h[2]}
    hist = [h for h in hist if not h[2]]
    rows = [("h", a, b, False, False) for a, b, _ in hist] + [("p", a, b, c, d) for a, b, c, d in plan]
    if len(rows) < 3:
        return ""
    w, h = 640, 190
    left, right, top, bottom = 34, 10, 22, 26
    pw, ph = w - left - right, h - top - bottom
    hi = max(max(r[2] for r in rows) * 1.15, 10.0)
    bw = pw / len(rows)

    def Y(v: float) -> float:
        return top + ph * (1 - v / hi)

    hv = [r[2] for r in rows if r[0] == "h"]
    avg = sum(hv) / len(hv) if hv else 0.0
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Weekly miles: history and plan">',
        f'<text class="svg-muted" x="{left}" y="13" font-size="11">Weekly miles: {len(hv)} weeks done (avg {avg:.1f}) &middot; {len(plan)} planned</text>',
    ]
    for j in range(4):
        v = hi * j / 3
        parts.append(f'<line class="svg-grid" x1="{left}" y1="{Y(v):.1f}" x2="{w - right}" y2="{Y(v):.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{left - 5}" y="{Y(v) + 3.5:.1f}" font-size="10" text-anchor="end">{v:.0f}</text>')
    if avg:
        parts.append(f'<line class="svg-grid-dash" x1="{left}" y1="{Y(avg):.1f}" x2="{w - right}" y2="{Y(avg):.1f}"/>')
    split_x = left + len(hv) * bw
    if hv and plan:
        parts.append(f'<line class="svg-grid-dash" x1="{split_x:.1f}" y1="{top}" x2="{split_x:.1f}" y2="{top + ph}"/>')
        parts.append(f'<text class="svg-muted" x="{split_x + 3:.1f}" y="{top + 9}" font-size="9.5">plan &rarr;</text>')
    last_m = ""
    last_lx = -99.0
    for i, (kind, wk, mi, cur, cut) in enumerate(rows):
        x0 = left + i * bw + bw * 0.14
        bwid = max(bw * 0.72, 2.0)
        yv = Y(mi)
        bh = max(top + ph - yv, 1.0 if mi > 0 else 0.0)
        if kind == "h":
            cls = "svg-good" if mi >= avg else "svg-accent"
            parts.append(f'<rect class="{cls}" x="{x0:.1f}" y="{yv:.1f}" width="{bwid:.1f}" height="{bh:.1f}" rx="2" opacity="0.86"><title>Week of {esc(wk)}: {mi:.1f} mi</title></rect>')
        else:
            sty = "fill:none;stroke:var(--accent);stroke-width:1.4;stroke-dasharray:3 2" if not cur else "fill:var(--accent-soft);stroke:var(--accent);stroke-width:2"
            if cut:
                sty = "fill:none;stroke:var(--muted);stroke-width:1.2;stroke-dasharray:2 2"
            parts.append(f'<rect style="{sty}" x="{x0:.1f}" y="{yv:.1f}" width="{bwid:.1f}" height="{bh:.1f}" rx="2"><title>Planned week of {esc(wk)}: {mi:.1f} mi{" (cutback)" if cut else ""}</title></rect>')
            if cur and cur_done.get(wk):
                dv = cur_done[wk]
                parts.append(f'<rect class="svg-accent" x="{x0:.1f}" y="{Y(dv):.1f}" width="{bwid:.1f}" height="{max(top + ph - Y(dv), 1):.1f}" rx="2" opacity="0.9"><title>Done so far: {dv:.1f} mi</title></rect>')
        ym = str(wk)[:7]
        if ym != last_m and (x0 - last_lx) >= 44:
            last_m = ym
            last_lx = x0
            parts.append(f'<text class="svg-muted" x="{x0 + bwid / 2:.1f}" y="{h - 8}" font-size="9.5" text-anchor="middle">{esc(_date(wk, "%b"))}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_intensity_bar(easy: float, steady: float, hard: float, target_low: float = 80.0) -> str:
    tot = (easy or 0) + (steady or 0) + (hard or 0)
    if tot <= 0:
        return ""
    w, h = 640, 74
    left, right = 10, 10
    pw = w - left - right
    segs = [("Easy Z1-2", easy, "var(--good)"), ("Steady Z3", steady, "var(--teal)"), ("Hard Z4-5", hard, "var(--bad)")]
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Intensity distribution">']
    x = left
    for lab, v, col in segs:
        wd = pw * (v / tot)
        parts.append(f'<rect x="{x:.1f}" y="18" width="{max(wd, 0):.1f}" height="26" fill="{col}" opacity="0.88"><title>{lab}: {100 * v / tot:.0f}%</title></rect>')
        if wd > 44:
            parts.append(f'<text x="{x + wd / 2:.1f}" y="35.5" font-size="12" font-weight="700" text-anchor="middle" fill="#fff">{100 * v / tot:.0f}%</text>')
        x += wd
    tx = left + pw * target_low / 100.0
    parts.append(f'<line x1="{tx:.1f}" y1="12" x2="{tx:.1f}" y2="50" stroke="var(--ink)" stroke-width="1.6" stroke-dasharray="3 2"/>')
    parts.append(f'<text class="svg-muted" x="{tx:.1f}" y="62" font-size="10.5" text-anchor="middle">80/20 line: easy side should reach here</text>')
    parts.append(f'<text class="svg-muted" x="{left}" y="11" font-size="10.5">Share of running time by HR zone</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_line(points: list[tuple[str, float | None, float | None]], title: str, fmt=_pace) -> str:
    """points: (label, value, adjusted_value). Lower = faster for pace, y axis inverted by the caller via fmt only."""
    pts = [(a, _f(b), _f(c)) for a, b, c in points if _f(b) is not None]
    if len(pts) < 3:
        return ""
    w, h = 640, 150
    left, right, top, bottom = 52, 12, 22, 24
    pw, ph = w - left - right, h - top - bottom
    vals = [p[1] for p in pts] + [p[2] for p in pts if p[2] is not None]
    lo, hi = min(vals), max(vals)
    pad = max((hi - lo) * 0.15, 0.05)
    lo, hi = lo - pad, hi + pad

    def X(i: int) -> float:
        return left + pw * (i / max(len(pts) - 1, 1))

    def Y(v: float) -> float:   # faster (lower) at top
        return top + ph * ((v - lo) / (hi - lo))

    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{esc(title)}">',
             f'<text class="svg-muted" x="{left}" y="13" font-size="11">{esc(title)}</text>']
    for j in range(3):
        v = lo + (hi - lo) * j / 2
        parts.append(f'<line class="svg-grid" x1="{left}" y1="{Y(v):.1f}" x2="{w - right}" y2="{Y(v):.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{left - 5}" y="{Y(v) + 3.5:.1f}" font-size="10" text-anchor="end">{esc(fmt(v))}</text>')
    d = " ".join(f'{"M" if i == 0 else "L"}{X(i):.1f},{Y(p[1]):.1f}' for i, p in enumerate(pts))
    parts.append(f'<path d="{d}" fill="none" stroke="var(--accent)" stroke-width="2"/>')
    adj = [(i, p[2]) for i, p in enumerate(pts) if p[2] is not None]
    if len(adj) >= 3:
        d2 = " ".join(f'{"M" if k == 0 else "L"}{X(i):.1f},{Y(v):.1f}' for k, (i, v) in enumerate(adj))
        parts.append(f'<path d="{d2}" fill="none" stroke="var(--teal)" stroke-width="1.6" stroke-dasharray="4 3"/>')
    for i, p in enumerate(pts):
        parts.append(f'<circle class="svg-accent" cx="{X(i):.1f}" cy="{Y(p[1]):.1f}" r="2.6"><title>{esc(p[0])}: {esc(fmt(p[1]))}</title></circle>')
        if i % max(1, len(pts) // 6) == 0:
            parts.append(f'<text class="svg-muted" x="{X(i):.1f}" y="{h - 7}" font-size="9.5" text-anchor="middle">{esc(_date(p[0] + "-01", "%b"))}</text>')
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ HTML
def _tile(label: str, value: str, sub: str = "") -> str:
    return f'<div class="tr-tile"><div class="tl">{esc(label)}</div><div class="tv">{esc(value)}</div>' + (f'<div class="ts">{esc(sub)}</div>' if sub else "") + "</div>"


def _chip(conf: str) -> str:
    lab = {"high": "high", "medium": "medium", "lead": "lead", "null": "no effect", "info": "context"}.get(conf, conf or "context")
    cls = conf if conf in ("high", "medium", "lead", "null", "info") else "info"
    return f'<span class="chip chip-{cls}">{esc(lab)}</span>'


def _day_rows(week: dict) -> str:
    rows = []
    for d in week.get("days") or []:
        t = d.get("type") or ""
        cls = {"long": "run-long", "quality": "run-quality", "race": "run-quality", "rest": "run-rest", "cross": "run-rest", "done": "run-easy"}.get(t, "run-easy")
        mi = _f(d.get("miles"))
        rows.append(
            f'<tr><td class="d">{esc(d.get("dow"))}</td><td class="m">{(f"{mi:.1f} mi" if mi else EN_DASH)}</td>'
            f'<td><span class="run-pill {cls}">{esc_vis(t)}</span> {esc_vis(d.get("label"))}'
            + (f'<div class="iw-note">{esc_vis(d.get("note"))}</div>' if d.get("note") else "")
            + "</td></tr>"
        )
    return f'<table class="tr-days">{"".join(rows)}</table>'


def _week_summary(w: dict) -> str:
    ds = w.get("days") or []
    long_d = next((d for d in ds if d.get("type") == "long"), None)
    q_d = next((d for d in ds if d.get("type") == "quality"), None)
    bits = []
    if long_d:
        bits.append(f'long {_fmt(long_d.get("miles"))} mi {esc(long_d.get("dow"))}')
    if w.get("quality"):
        bits.append(f'quality {esc(q_d.get("dow") if q_d else "Wed")}: {esc(w.get("quality"))}')
    rest = [d.get("dow") for d in ds if d.get("type") in ("rest", "cross")]
    if rest:
        bits.append("off " + ", ".join(rest))
    return " &middot; ".join(bits)


def render_training(tctx: dict | None, findings: list | None = None) -> str:
    if not isinstance(tctx, dict) or not tctx or tctx.get("error"):
        return ""
    params = tctx.get("params") or {}
    head = tctx.get("headline") or {}
    plan_ctx = tctx.get("plan") or {}
    plan = plan_ctx.get("plan") or {}
    weeks = plan.get("weeks") or []
    lb = params.get("lookback_weeks", 26)
    pw = params.get("plan_weeks", len(weeks) or 12)
    out: list[str] = ['<section id="training" class="sec">']
    out.append(f'<div class="sec-head"><h2>Training</h2><span class="sec-note">Last {esc(lb)} weeks, then a {esc(pw)}-week game plan</span></div>')

    # ---- verdict + tiles
    verdict = _txt(tctx.get("verdict"))
    tiles = [
        _tile("Avg miles / wk", _fmt(head.get("mean_weekly_miles")), f'last 4 wks {_fmt(head.get("last4_mean"))}'),
        _tile("Runs / wk", _fmt(head.get("runs_per_week")), f'{head.get("weeks_zero_runs", EN_DASH)} run-free weeks'),
        _tile("Longest run", _fmt(head.get("longest_run_mi"), 1, " mi"), _date(head.get("longest_run_date"))),
        _tile("Easy (Z1-3)", _fmt(head.get("pct_below_z4"), 0, "%"), "target 80%"),
        _tile("Hard (Z4-5)", _fmt(head.get("hard_share_pct"), 0, "%"), f'{head.get("zone_runs_n", EN_DASH)} runs w/ zones'),
        _tile("Spike weeks", str(head.get("spike_weeks", EN_DASH)), "miles > 1.3x prior 4 wks"),
    ]
    out.append('<div class="card">')
    out.append('<div class="eyebrow">VERDICT</div>')
    if verdict:
        for sent in _split_sentences(verdict):
            out.append(f'<p class="tr-verdict">{esc_vis(sent)}</p>')
    out.append(f'<div class="tr-tiles">{"".join(tiles)}</div></div>')

    # ---- weekly bars
    svg = svg_train_weeks(tctx.get("weekly") or [], weeks)
    if svg:
        out.append(f'<div class="card chart-card"><div class="chart-title">Weekly miles: past and planned</div><div class="chart">{svg}</div></div>')

    # ---- intensity
    inten = tctx.get("intensity") or {}
    prim = inten.get("primary_hr_ok") or {}
    e_, s_, h_ = _f(prim.get("easy_share_pct")), _f(prim.get("steady_share_pct")), _f(prim.get("hard_share_pct"))
    if e_ is not None and s_ is not None and h_ is not None:
        isvg = svg_intensity_bar(e_, s_, h_, 80.0)
        sens = inten.get("sensitivity_all_runs") or {}
        pc = inten.get("pace_crosscheck") or {}
        note = (f"Reliable-HR runs only (n={prim.get('n')}); all {sens.get('n')} runs with zone data: easy {_fmt(sens.get('easy_share_pct'), 0)}% / "
                f"steady {_fmt(sens.get('steady_share_pct'), 0)}% / hard {_fmt(sens.get('hard_share_pct'), 0)}%. Pace cross-check: "
                f"{_fmt(pc.get('easy_pct'), 0)}% of runs at easy pace. Easy = under 128 bpm, steady = 128-148, hard = 149+; the 80/20 line counts everything under 149 as the easy side.")
        out.append('<div class="card chart-card"><div class="chart-title">Intensity mix (HR zones)</div>'
                   f'<div class="chart">{isvg}</div><p class="lede">{esc_vis(note)}</p></div>')

    # ---- economy
    econ = tctx.get("economy") or {}
    mon = [m for m in (econ.get("monthly") or []) if _f(m.get("pace150")) is not None]
    esvg = svg_line([(m.get("month"), m.get("pace150"), m.get("pace150_adj")) for m in mon], "Pace at HR 145-155 by month (solid raw, dashed heat-adjusted)")
    sm = econ.get("season_match") or {}
    etxt = ""
    if sm.get("current_8w_pace150") is not None:
        py = ", ".join(f"{y.get('year')}: {_pace(y.get('pace150'))} (n={y.get('n')})" for y in (sm.get("prior_years") or []))
        etxt = f"Last 8 weeks {_pace(sm.get('current_8w_pace150'))} at HR 145-155 (n={sm.get('current_8w_n')}); same weeks in earlier years: {py}. Trend over the window is not reliable (CI crosses zero, n={econ.get('n_window_pace150')})."
    if esvg or etxt:
        out.append(f'<div class="card chart-card"><div class="chart-title">Running economy</div>' + (f'<div class="chart">{esvg}</div>' if esvg else "")
                   + (f'<p class="lede">{esc_vis(etxt)}</p>' if etxt else "") + "</div>")

    # ---- insights
    ins = tctx.get("insights") or []
    if ins:
        out.append('<div class="subhead" style="margin:14px 2px 6px">Top training insights</div>')
        for i, it in enumerate(ins, 1):
            n = it.get("n")
            full = _txt(it.get("text"))
            sents = _split_sentences(full)
            lede = " ".join(sents[:2]) if sents else full
            if len(lede) > 320:
                lede = sents[0] if sents else lede[:300]
            out.append(
                '<article class="card"><div class="card-meta">'
                f'<span class="mod-pill">#{i}</span>{_chip(str(it.get("confidence") or "info"))}'
                + (f'<span class="chip chip-muted">{esc_vis(n if str(n).startswith("n=") else "n=" + str(n))}</span>' if n not in (None, "") else "")
                + f'</div><h3>{esc_vis(it.get("title"))}</h3><p class="lede">{esc_vis(lede)}</p>'
                + (f'<p class="lede"><strong>So what:</strong> {esc_vis(_txt(it.get("so_what")))}</p>' if it.get("so_what") else "")
                + (f'<details class="num-details"><summary>Full stats</summary><p class="full-text">{esc_vis(full)}</p></details>' if full and full != lede else "")
                + "</article>"
            )

    # ---- game plan
    if weeks:
        out.append('<div class="sec-head" style="margin-top:18px"><h2 style="font-size:20px">Game plan</h2>'
                   f'<span class="sec-note">{esc_vis(plan_ctx.get("goal") or "")}</span></div>')
        chips = [f'<span class="target-chip">Base <strong>{_fmt(plan_ctx.get("base_miles"))} mi/wk</strong></span>']
        tg = plan_ctx.get("targets") or {}
        if tg.get("easy_hr_cap"):
            chips.append(f'<span class="target-chip">Easy HR <strong>&le; {esc(tg.get("easy_hr_cap"))}</strong></span>')
        if tg.get("easy_pace"):
            chips.append(f'<span class="target-chip">Easy pace <strong>{esc(tg.get("easy_pace"))}</strong></span>')
        if tg.get("quality"):
            chips.append(f'<span class="target-chip">Quality <strong>{esc(tg.get("quality"))}</strong></span>')
        out.append(f'<div class="target-row">{"".join(chips)}</div>')
        today = plan_ctx.get("today") or {}
        if today:
            warn = any(k in (today.get("headline") or "").lower() for k in ("rest", "skip", "easy", "sick", "likely"))
            out.append(f'<div class="card tr-today{" warn" if warn else ""}"><div class="eyebrow">TODAY &middot; {esc(_date(today.get("date")))}</div>'
                       f'<h3>{esc_vis(today.get("headline"))}</h3>' + (f'<p class="lede">{esc_vis(_txt(today.get("do")))}</p>' if today.get("do") else "")
                       + (f'<p class="lede">{esc_vis(_txt(today.get("why")))}</p>' if today.get("why") else "") + "</div>")
        tw = plan_ctx.get("this_week") or []
        if tw:
            out.append('<div class="card"><div class="eyebrow">THIS WEEK</div><ul class="clean-list">' + "".join(f"<li>{esc_vis(_txt(x))}</li>" for x in tw) + "</ul></div>")
        if plan_ctx.get("calendar_note"):
            out.append(f'<div class="callout callout-amber"><strong>Calendar</strong><span>{esc_vis(plan_ctx.get("calendar_note"))}</span></div>')
        out.append('<div class="subhead" style="margin:14px 2px 4px">Week by week (tap a week for the days)</div>')
        for wk in weeks:
            now = bool(wk.get("is_current"))
            cut = bool(wk.get("is_cutback"))
            ph = str(wk.get("phase") or "")
            out.append(
                f'<details class="tr-week{" now" if now else ""}{" cut" if cut else ""}"{" open" if now else ""}><summary>'
                f'<span class="tr-wk">W{esc(wk.get("index"))}</span>'
                f'<span class="tr-dates">{esc(_date(wk.get("start")))}{EN_DASH}{esc(_date(wk.get("end")))}</span>'
                f'<span class="tr-miles">{_fmt(wk.get("planned_miles") if wk.get("planned_miles") is not None else wk.get("target_miles"))} mi</span>'
                f'<span class="tr-phase {esc(ph)}">{esc("cutback" if cut else ph)}</span>'
                + ('<span class="chip chip-medium">this week</span>' if now else "")
                + f'<span class="tr-sum">{_week_summary(wk)}</span></summary>{_day_rows(wk)}</details>'
            )
        ar = plan_ctx.get("adapt_rules") or []
        if ar:
            out.append('<div class="card"><div class="eyebrow">ADAPT RULES</div><ul class="clean-list tr-rules">' + "".join(f"<li>{esc_vis(_txt(x))}</li>" for x in ar) + "</ul></div>")
        if plan_ctx.get("heat_rule"):
            out.append(f'<div class="card"><div class="eyebrow">HEAT &amp; HUMIDITY</div><p class="lede">{esc_vis(_txt(plan_ctx.get("heat_rule")))}</p></div>')
        why = plan_ctx.get("why") or []
        if why:
            out.append('<details class="num-details"><summary>Why the plan looks like this (' + str(len(why)) + ')</summary><ul class="num-list">' + "".join(f"<li>{esc_vis(_txt(x))}</li>" for x in why) + "</ul></details>")
        if plan.get("notes"):
            out.append('<ul class="clean-list">' + "".join(f"<li>{esc_vis(_txt(x))}</li>" for x in plan["notes"]) + "</ul>")
        viol = plan_ctx.get("violations") or []
        if viol:
            out.append('<div class="callout callout-amber"><strong>Plan check</strong><span>' + esc_vis("; ".join(viol[:4])) + "</span></div>")
        out.append(f'<p class="tr-disc">{esc_vis(plan_ctx.get("disclaimer") or "Coaching suggestion from your own data, not medical advice.")}</p>')
    out.append("</section>")
    return "".join(out)


def render_plan_details(tctx: dict | None) -> str:
    """Compact 12-week schedule + guardrails for inclusion inside a collapsed drawer."""
    if not isinstance(tctx, dict) or not tctx or tctx.get("error"):
        return ""
    plan_ctx = tctx.get("plan") or {}
    plan = plan_ctx.get("plan") or {}
    weeks = plan.get("weeks") or []
    if not weeks:
        return ""
    out: list[str] = []
    if plan_ctx.get("goal"):
        out.append(f'<p class="drawer-note">{esc_vis(plan_ctx["goal"])}</p>')
    chips = [f'<span class="target-chip">Base <strong>{_fmt(plan_ctx.get("base_miles"))} mi/wk</strong></span>']
    tg = plan_ctx.get("targets") or {}
    if tg.get("easy_hr_cap"):
        chips.append(f'<span class="target-chip">Easy HR <strong>&le; {esc(tg.get("easy_hr_cap"))}</strong></span>')
    if tg.get("easy_pace"):
        chips.append(f'<span class="target-chip">Easy pace <strong>{esc(tg.get("easy_pace"))}</strong></span>')
    if tg.get("quality"):
        chips.append(f'<span class="target-chip">Quality <strong>{esc(tg.get("quality"))}</strong></span>')
    out.append(f'<div class="target-row" style="margin-top:8px">{"".join(chips)}</div>')

    for wk in weeks:
        now = bool(wk.get("is_current"))
        cut = bool(wk.get("is_cutback"))
        ph = str(wk.get("phase") or "")
        out.append(
            f'<details class="tr-week{" now" if now else ""}{" cut" if cut else ""}"><summary>'
            f'<span class="tr-wk">W{esc(wk.get("index"))}</span>'
            f'<span class="tr-dates">{esc(_date(wk.get("start")))}{EN_DASH}{esc(_date(wk.get("end")))}</span>'
            f'<span class="tr-miles">{_fmt(wk.get("planned_miles") if wk.get("planned_miles") is not None else wk.get("target_miles"))} mi</span>'
            f'<span class="tr-phase {esc(ph)}">{esc("cutback" if cut else ph)}</span>'
            + ('<span class="chip chip-medium">this week</span>' if now else "")
            + f'<span class="tr-sum">{_week_summary(wk)}</span></summary>{_day_rows(wk)}</details>'
        )

    ar = plan_ctx.get("adapt_rules") or []
    if ar:
        out.append('<div class="subhead" style="margin:12px 2px 4px">Adapt rules</div><ul class="clean-list tr-rules">'
                   + "".join(f"<li>{esc_vis(_txt(x))}</li>" for x in ar) + "</ul>")
    if plan_ctx.get("heat_rule"):
        out.append(f'<div class="subhead" style="margin:12px 2px 4px">Summer humidity rule</div><p class="full-text">{esc_vis(_txt(plan_ctx.get("heat_rule")))}</p>')
    why = plan_ctx.get("why") or []
    if why:
        out.append('<details class="num-details"><summary>Why the plan looks like this (' + str(len(why)) + ')</summary><ul class="num-list">'
                   + "".join(f"<li>{esc_vis(_txt(x))}</li>" for x in why) + "</ul></details>")
    out.append(f'<p class="tr-disc">{esc_vis(plan_ctx.get("disclaimer") or "Coaching suggestion from your own data, not medical advice.")}</p>')
    return "".join(out)


# ------------------------------------------------------------------ markdown
def training_md_lines(tctx: dict | None) -> list[str]:
    if not isinstance(tctx, dict) or not tctx or tctx.get("error"):
        return ["- Training module unavailable this run."]
    head = tctx.get("headline") or {}
    params = tctx.get("params") or {}
    plan_ctx = tctx.get("plan") or {}
    plan = plan_ctx.get("plan") or {}
    L: list[str] = []
    L.append(f"Window: last {params.get('lookback_weeks')} weeks ({(tctx.get('window') or {}).get('start')} to {(tctx.get('window') or {}).get('end')}); plan: {params.get('plan_weeks')} weeks; goal: {plan_ctx.get('goal')}.")
    L.append("")
    L.append(f"**Verdict.** {_txt(tctx.get('verdict'))}")
    L.append("")
    L.append("Headline numbers:")
    for k in ("mean_weekly_miles", "last4_mean", "runs_per_week", "weeks_zero_runs", "longest_run_mi", "runs_ge_8mi", "peak_week_miles",
              "longest_gap_days", "acwr_miles_now", "spike_weeks", "pct_below_z4", "easy_share_pct", "steady_share_pct", "hard_share_pct"):
        if k in head:
            L.append(f"- {k}: {head[k]}")
    L.append("")
    L.append("### Ranked training insights")
    for i, it in enumerate(tctx.get("insights") or [], 1):
        L.append(f"{i}. [{it.get('confidence')}] ({it.get('n') if str(it.get('n')).startswith('n=') else 'n=' + str(it.get('n'))}) {_txt(it.get('title'))}. {_txt(it.get('text'))}" + (f" So what: {_txt(it.get('so_what'))}" if it.get("so_what") else ""))
    L.append("")
    L.append("### Game plan (coaching suggestion, not medical advice)")
    today = plan_ctx.get("today") or {}
    if today:
        L.append(f"- Today ({today.get('date')}): {_txt(today.get('headline'))}. {_txt(today.get('do'))} {_txt(today.get('why'))}")
    for x in plan_ctx.get("this_week") or []:
        L.append(f"- This week: {_txt(x)}")
    L.append("")
    L.append("| Wk | Dates | Phase | Miles | Long | Quality | Off days |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    for wk in plan.get("weeks") or []:
        ds = wk.get("days") or []
        long_d = next((d for d in ds if d.get("type") == "long"), None)
        rest = ", ".join(d.get("dow") for d in ds if d.get("type") in ("rest", "cross"))
        mi = wk.get("planned_miles") if wk.get("planned_miles") is not None else wk.get("target_miles")
        L.append(f"| W{wk.get('index')}{' (now)' if wk.get('is_current') else ''} | {_date(wk.get('start'))}-{_date(wk.get('end'))} | {'cutback' if wk.get('is_cutback') else wk.get('phase')} "
                 f"| {_fmt(mi)} | {_fmt(long_d.get('miles')) + ' ' + str(long_d.get('dow')) if long_d else EN_DASH} | {_txt(wk.get('quality')) or EN_DASH} | {rest or EN_DASH} |")
    L.append("")
    for x in plan_ctx.get("adapt_rules") or []:
        L.append(f"- Adapt: {_txt(x)}")
    if plan_ctx.get("heat_rule"):
        L.append(f"- Heat: {_txt(plan_ctx.get('heat_rule'))}")
    for x in plan.get("notes") or []:
        L.append(f"- Note: {_txt(x)}")
    if plan_ctx.get("calendar_note"):
        L.append(f"- Calendar: {_txt(plan_ctx.get('calendar_note'))}")
    if plan_ctx.get("export_md"):
        L.append(f"- Full plan export: {plan_ctx.get('export_md')}")
    for w in tctx.get("warnings") or []:
        L.append(f"- Module warning: {_txt(w)}")
    return L

"""Render deep insight cards and inline 360px phone-first SVG charts in the dark-mode report style."""
from __future__ import annotations

import html as _html
from typing import Any


def _esc(s: Any) -> str:
    return _html.escape("" if s is None else str(s), quote=True)


def _fmt_pace(p: float | None) -> str:
    if p is None:
        return "n/a"
    tot = int(round(float(p) * 60.0))
    return f"{tot // 60}:{tot % 60:02d}"


# ------------------------------------------------------------------ Inline 360px SVGs (no xmlns URLs)
def svg_weekend_bedtime(chart_data: dict[str, Any]) -> str:
    bins = chart_data.get("bins") or []
    if len(bins) < 2:
        return ""
    w, h = 360, 178
    left, right, top, bottom = 42, 18, 34, 26
    pw, ph = w - left - right, h - top - bottom

    vals = [float(b[k]) for b in bins for k in ("wkday_hrv", "wknd_hrv") if b.get(k) is not None]
    if not vals:
        return ""
    lo = min(min(vals) - 2.2, -10.0)
    hi = max(max(vals) + 2.2, 4.5)
    span = max(hi - lo, 1.0)

    def X(i: int) -> float:
        return left + (i + 0.35) * (pw / max(len(bins) - 0.3, 1.0))

    def Y(v: float) -> float:
        return top + ph * (1.0 - (v - lo) / span)

    y0 = Y(0.0)
    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Overnight HRV by bedtime on weeknights vs Fri/Sat">',
        '<text class="svg-muted" x="8" y="15" font-size="12">Overnight HRV vs usual (ms)</text>',
        '<text class="svg-good" x="274" y="15" font-size="12" font-weight="700" text-anchor="end">Sun\u2013Thu</text>',
        '<text class="svg-bad" x="350" y="15" font-size="12" font-weight="700" text-anchor="end">Fri/Sat</text>',
        f'<line class="svg-grid-dash" x1="{left}" y1="{y0:.1f}" x2="{w - right}" y2="{y0:.1f}"/>',
        f'<text class="svg-muted" x="{left - 6}" y="{y0 + 4:.1f}" font-size="12" text-anchor="end">0</text>',
    ]
    wkday_pts = [(X(i), Y(float(b["wkday_hrv"])), float(b["wkday_hrv"])) for i, b in enumerate(bins)]
    wknd_pts = [(X(i), Y(float(b["wknd_hrv"])), float(b["wknd_hrv"])) for i, b in enumerate(bins)]
    for (cx, y_wd, _), (_, y_we, _) in zip(wkday_pts, wknd_pts):
        parts.append(f'<line x1="{cx:.1f}" y1="{y_wd:.1f}" x2="{cx:.1f}" y2="{y_we:.1f}" stroke="var(--line-strong)" stroke-width="1.6"/>')

    parts.append(f'<polyline class="svg-line-good" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in wkday_pts)}" fill="none" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>')
    parts.append(f'<polyline class="svg-line-bad" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in wknd_pts)}" fill="none" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>')

    for i, b in enumerate(bins):
        cx, y_wd, wd = wkday_pts[i]
        _, y_we, we = wknd_pts[i]
        parts.append(f'<circle class="svg-good" cx="{cx:.1f}" cy="{y_wd:.1f}" r="4.5"/>')
        parts.append(f'<circle class="svg-bad" cx="{cx:.1f}" cy="{y_we:.1f}" r="4.5"/>')
        if wd >= we:
            parts.append(f'<text class="svg-good" x="{cx:.1f}" y="{max(top + 10.0, y_wd - 9.0):.1f}" font-size="12" font-weight="700" text-anchor="middle">{wd:+.1f}</text>')
            parts.append(f'<text class="svg-bad" x="{cx:.1f}" y="{min(h - 24.0, y_we + 17.0):.1f}" font-size="12" font-weight="700" text-anchor="middle">{we:+.1f}</text>')
        else:
            parts.append(f'<text class="svg-bad" x="{cx:.1f}" y="{max(top + 10.0, y_we - 9.0):.1f}" font-size="12" font-weight="700" text-anchor="middle">{we:+.1f}</text>')
            parts.append(f'<text class="svg-good" x="{cx:.1f}" y="{min(h - 24.0, y_wd + 17.0):.1f}" font-size="12" font-weight="700" text-anchor="middle">{wd:+.1f}</text>')
        parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{h - 6}" font-size="12" text-anchor="middle">{_esc(b["label"])}</text>')

    parts.append("</svg>")
    return "".join(parts)


def svg_stressor_budget(chart_data: dict[str, Any]) -> str:
    combos = chart_data.get("combos") or []
    if not combos:
        return ""
    safe = [c for c in combos if int(c["k"]) <= 1]
    cliff = [c for c in combos if int(c["k"]) >= 2]
    rows_ordered = safe + cliff
    w, top, row_h, div_gap = 360, 26, 21, 25
    h = top + len(rows_ordered) * row_h + (div_gap if (safe and cliff) else 0) + 8
    label_x, bar_x, max_bw = 136, 144, 160
    hi = max([float(c["crash_pct"] or 0.0) for c in rows_ordered] + [45.0]) * 1.08

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Next-night HRV crash rate across stressor combinations">',
        '<text class="svg-muted" x="8" y="15" font-size="12">Next-night HRV crash rate (%)</text>',
    ]
    for idx, c in enumerate(rows_ordered):
        y_off = top + idx * row_h + (div_gap if (safe and cliff and idx >= len(safe)) else 0)
        if safe and cliff and idx == len(safe):
            div_y = top + len(safe) * row_h + 15
            parts.append(f'<line class="svg-grid-dash" x1="8" y1="{div_y:.1f}" x2="{w - 8}" y2="{div_y:.1f}"/>')
            parts.append(f'<text class="svg-good" x="{w - 8}" y="{div_y - 4:.1f}" font-size="12" font-weight="700" text-anchor="end">1-token safe zone</text>')
        yc = y_off + 11
        pct = float(c["crash_pct"] or 0.0)
        bw = max(4.0, max_bw * (pct / hi))
        k = int(c["k"])
        cls = "svg-good" if k == 0 else ("svg-accent" if k == 1 else "svg-bad")
        parts.append(f'<text class="svg-label" x="{label_x}" y="{yc + 4:.1f}" font-size="12" text-anchor="end">{_esc(c["label"])}</text>')
        parts.append(f'<rect class="{cls}" x="{bar_x}" y="{yc - 7:.1f}" width="{bw:.1f}" height="13" rx="4" opacity="0.88"/>')
        parts.append(f'<text class="svg-label" x="{bar_x + bw + 6:.1f}" y="{yc + 4:.1f}" font-size="12" font-weight="700">{pct:.0f}%</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_forecaster_cal(chart_data: dict[str, Any]) -> str:
    bins = chart_data.get("risk_bins") or []
    drivers = (chart_data.get("drivers") or [])[:4]
    if not bins:
        return ""
    w, top_h, drv_top, drv_row_h = 360, 128, 144, 20
    h = drv_top + len(drivers) * drv_row_h + 8
    left, right, bar_top, bar_bottom = 26, 26, 36, 94
    pw = w - left - right
    hi = max([float(b["crash_pct"] or 0.0) for b in bins] + [50.0]) * 1.15
    col_map = {"Green": "svg-good", "Neutral": "svg-accent", "Amber": "svg-amber", "Red": "svg-bad"}

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="9 PM forecast calibration and top drivers">',
        '<text class="svg-muted" x="8" y="15" font-size="12">Held-out 9 PM call vs actual HRV crash rate</text>',
    ]
    bar_w = 46
    for i, b in enumerate(bins):
        cx = left + (i + 0.5) * (pw / len(bins))
        pct = float(b["crash_pct"] or 0.0)
        bh = max(4.0, (bar_bottom - bar_top) * (pct / hi))
        by = bar_bottom - bh
        cls = col_map.get(b["label"], "svg-accent")
        parts.append(f'<rect class="{cls}" x="{cx - bar_w / 2:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="5" opacity="0.88"/>')
        parts.append(f'<text class="svg-label" x="{cx:.1f}" y="{by - 5:.1f}" font-size="12" font-weight="700" text-anchor="middle">{pct:.0f}%</text>')
        parts.append(f'<text class="svg-label" x="{cx:.1f}" y="{bar_bottom + 14}" font-size="12" font-weight="600" text-anchor="middle">{_esc(b["label"])}</text>')
        hrv_m = float(b["actual_hrv_vs7"] or 0.0)
        parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{bar_bottom + 28}" font-size="12" text-anchor="middle">{hrv_m:+.1f} ms</text>')

    if drivers:
        parts.append(f'<line class="svg-grid" x1="8" y1="{top_h + 2}" x2="{w - 8}" y2="{top_h + 2}"/>')
        parts.append(f'<text class="svg-muted" x="8" y="{drv_top + 4}" font-size="12">Top 9 PM model drivers</text>')
        label_x, zero_x, half_w = 136, 244, 68
        max_c = max([abs(float(d["coef"])) for d in drivers] + [2.5])
        parts.append(f'<line class="svg-axis" x1="{zero_x}" y1="{drv_top + 12}" x2="{zero_x}" y2="{h - 6}"/>')
        for j, d in enumerate(drivers):
            yc = drv_top + 22 + j * drv_row_h
            c = float(d["coef"])
            bw = max(4.0, half_w * (abs(c) / max_c))
            bx = zero_x if c >= 0 else zero_x - bw
            cls = "svg-good" if c >= 0 else "svg-bad"
            parts.append(f'<text class="svg-label" x="{label_x}" y="{yc + 4:.1f}" font-size="12" text-anchor="end">{_esc(d["label"])}</text>')
            parts.append(f'<rect class="{cls}" x="{bx:.1f}" y="{yc - 6:.1f}" width="{bw:.1f}" height="12" rx="3" opacity="0.86"/>')
            lx = zero_x + bw + 5 if c >= 0 else zero_x - bw - 5
            anc = "start" if c >= 0 else "end"
            parts.append(f'<text class="svg-label" x="{lx:.1f}" y="{yc + 4:.1f}" font-size="12" font-weight="600" text-anchor="{anc}">{c:+.1f}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_run_vs_couch_wave(chart_data: dict[str, Any]) -> str:
    run_w = chart_data.get("run_wave") or []
    sed_w = chart_data.get("sed_wave") or []
    if not run_w or not sed_w:
        return ""
    low_k = chart_data.get("low_step_k") or 10
    w, h = 360, 178
    left, right, top, bottom = 42, 18, 34, 26
    pw, ph = w - left - right, h - top - bottom
    vals = [float(p["hrv"]) for p in run_w + sed_w if p.get("hrv") is not None]
    lo = min(min(vals, default=-3.0) - 1.0, -3.5)
    hi = max(max(vals, default=3.5) + 1.0, 4.0)
    span = max(hi - lo, 1.0)
    X = lambda i: left + (i + 0.35) * (pw / max(len(run_w) - 0.3, 1.0))
    Y = lambda v: top + ph * (1.0 - (v - lo) / span)
    y0 = Y(0.0)
    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="4-night HRV wave after a run day vs low-step day">',
        '<text class="svg-muted" x="8" y="15" font-size="12">HRV vs usual (ms)</text>',
        '<text class="svg-good" x="234" y="15" font-size="12" font-weight="700" text-anchor="end">Run day</text>',
        f'<text class="svg-bad" x="352" y="15" font-size="12" font-weight="700" text-anchor="end">{_esc(f"Under {low_k:g}k steps")}</text>',
        f'<line class="svg-grid-dash" x1="{left}" y1="{y0:.1f}" x2="{w - right}" y2="{y0:.1f}"/>',
        f'<text class="svg-muted" x="{left - 6}" y="{y0 + 4:.1f}" font-size="12" text-anchor="end">0</text>',
    ]
    r_pts = [(X(i), Y(float(p["hrv"])), float(p["hrv"]), p["label"]) for i, p in enumerate(run_w)]
    s_pts = [(X(i), Y(float(p["hrv"])), float(p["hrv"]), p["label"]) for i, p in enumerate(sed_w)]
    parts.append(f'<polyline class="svg-line-good" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in r_pts)}" fill="none" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>')
    parts.append(f'<polyline class="svg-line-bad" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in s_pts)}" fill="none" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>')
    for (xr, yr, vr, lbl), (xs, ys, vs, _) in zip(r_pts, s_pts):
        parts.append(f'<circle class="svg-good" cx="{xr:.1f}" cy="{yr:.1f}" r="4.5"/>')
        parts.append(f'<circle class="svg-bad" cx="{xs:.1f}" cy="{ys:.1f}" r="4.5"/>')
        if vr >= vs:
            parts.append(f'<text class="svg-good" x="{xr:.1f}" y="{max(top + 10.0, yr - 9.0):.1f}" font-size="12" font-weight="700" text-anchor="middle">{vr:+.1f}</text>')
            parts.append(f'<text class="svg-bad" x="{xs:.1f}" y="{min(h - 24.0, ys + 17.0):.1f}" font-size="12" font-weight="700" text-anchor="middle">{vs:+.1f}</text>')
        else:
            parts.append(f'<text class="svg-bad" x="{xs:.1f}" y="{max(top + 10.0, ys - 9.0):.1f}" font-size="12" font-weight="700" text-anchor="middle">{vs:+.1f}</text>')
            parts.append(f'<text class="svg-good" x="{xr:.1f}" y="{min(h - 24.0, yr + 17.0):.1f}" font-size="12" font-weight="700" text-anchor="middle">{vr:+.1f}</text>')
        parts.append(f'<text class="svg-muted" x="{xr:.1f}" y="{h - 6}" font-size="12" text-anchor="middle">{_esc(lbl)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_baseline_map(chart_data: dict[str, Any]) -> str:
    monthly = chart_data.get("monthly") or []
    if len(monthly) < 6:
        return ""
    w, h = 360, 178
    left, right, top, bottom = 36, 14, 34, 24
    pw, ph = w - left - right, h - top - bottom
    vals = [float(m[k]) for m in monthly for k in ("actual_hrv", "pred_hrv") if m.get(k) is not None]
    lo, hi = min(vals) - 4.0, max(vals) + 6.0
    span = max(hi - lo, 1.0)
    n = len(monthly)
    X = lambda i: left + (i / max(n - 1, 1)) * pw
    Y = lambda v: top + ph * (1.0 - (v - lo) / span)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Monthly HRV actual vs model">',
        '<text class="svg-muted" x="8" y="15" font-size="12">Monthly HRV (ms)</text>',
        '<text class="svg-good" x="288" y="15" font-size="12" font-weight="700" text-anchor="end">Actual</text>',
        '<text class="svg-accent" x="348" y="15" font-size="12" font-weight="700" text-anchor="end">Model</text>',
    ]
    pred_poly = " ".join(f"{X(i):.1f},{Y(float(m['pred_hrv'])):.1f}" for i, m in enumerate(monthly))
    act_poly = " ".join(f"{X(i):.1f},{Y(float(m['actual_hrv'])):.1f}" for i, m in enumerate(monthly))
    parts.append(f'<polyline class="svg-line-accent" points="{pred_poly}" fill="none" stroke-width="1.8" stroke-dasharray="4 3" stroke-linecap="round"/>')
    parts.append(f'<polyline class="svg-line-good" points="{act_poly}" fill="none" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>')

    peak_i = max(range(n), key=lambda i: float(monthly[i]["actual_hrv"]))
    low_i = min(range(n), key=lambda i: float(monthly[i]["actual_hrv"]))
    for i, cls, dy in ((peak_i, "svg-good", -9), (low_i, "svg-amber", 15)):
        v = float(monthly[i]["actual_hrv"])
        cx, cy = X(i), Y(v)
        parts.append(f'<circle class="{cls}" cx="{cx:.1f}" cy="{cy:.1f}" r="4.2"/>')
        parts.append(f'<text class="{cls}" x="{cx:.1f}" y="{max(top + 11.0, min(top + ph - 4.0, cy + dy)):.1f}" font-size="12" font-weight="700" text-anchor="middle">{v:.0f}</text>')

    last_tx = -99.0
    for i in range(0, n, max(1, n // 4)):
        cx = X(i)
        if cx - last_tx >= 54:
            ym = monthly[i]["ym"]
            ym_lbl = f"{ym[5:7]}/'{ym[2:4]}"
            parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{h - 5}" font-size="12" text-anchor="middle">{_esc(ym_lbl)}</text>')
            last_tx = cx
    parts.append("</svg>")
    return "".join(parts)


def svg_calendar_forest(chart_data: dict[str, Any]) -> str:
    rows = chart_data.get("rows") or []
    if not rows:
        return ""
    w, top, row_h = 360, 38, 34
    h = top + len(rows) * row_h + 8
    label_x, z_ds, z_hrv, half_w = 100, 164, 294, 26
    max_ds = max([abs(float(r["day_stress"] or 0.0)) for r in rows] + [2.2])
    max_hrv = max([abs(float(r["hrv_next"] or 0.0)) for r in rows] + [3.0])

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Same-day stress and overnight HRV by calendar category">',
        f'<text class="svg-muted" x="{z_ds}" y="15" font-size="12" text-anchor="middle">Daytime stress</text>',
        f'<text class="svg-muted" x="{z_hrv}" y="15" font-size="12" text-anchor="middle">Overnight HRV</text>',
        f'<line class="svg-axis" x1="{z_ds}" y1="{top - 10}" x2="{z_ds}" y2="{h - 8}"/>',
        f'<line class="svg-axis" x1="{z_hrv}" y1="{top - 10}" x2="{z_hrv}" y2="{h - 8}"/>',
    ]
    for i, r in enumerate(rows):
        yc = top + i * row_h + 14
        ds, hv = float(r["day_stress"] or 0.0), float(r["hrv_next"] or 0.0)
        parts.append(f'<text class="svg-label" x="{label_x}" y="{yc + 4:.1f}" font-size="12" font-weight="600" text-anchor="end">{_esc(r["label"])}</text>')
        bw_ds = max(4.0, half_w * (abs(ds) / max_ds))
        bx_ds = z_ds + 1 if ds >= 0 else z_ds - bw_ds
        parts.append(f'<rect class="{"svg-bad" if ds > 0 else "svg-good"}" x="{bx_ds:.1f}" y="{yc - 7:.1f}" width="{bw_ds:.1f}" height="13" rx="4" opacity="0.88"/>')
        parts.append(f'<text class="svg-label" x="{z_ds + bw_ds + 5 if ds >= 0 else z_ds - bw_ds - 5:.1f}" y="{yc + 4:.1f}" font-size="12" font-weight="700" text-anchor="{"start" if ds >= 0 else "end"}">{ds:+.1f}</text>')
        bw_hv = max(4.0, half_w * (abs(hv) / max_hrv))
        bx_hv = z_hrv + 1 if hv >= 0 else z_hrv - bw_hv
        parts.append(f'<rect class="{"svg-good" if hv >= 0 else "svg-bad"}" x="{bx_hv:.1f}" y="{yc - 7:.1f}" width="{bw_hv:.1f}" height="13" rx="4" opacity="0.88"/>')
        parts.append(f'<text class="svg-label" x="{z_hrv + bw_hv + 5 if hv >= 0 else z_hrv - bw_hv - 5:.1f}" y="{yc + 4:.1f}" font-size="12" font-weight="700" text-anchor="{"start" if hv >= 0 else "end"}">{hv:+.1f}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_run_economy_cliff(chart_data: dict[str, Any]) -> str:
    tbins = chart_data.get("temp_bins") or []
    factors = chart_data.get("factors") or []
    hot_thr = chart_data.get("hot_thr") or 80
    if len(tbins) < 2:
        return ""
    w, top_h, bot_top, row_h = 360, 128, 144, 21
    h = bot_top + len(factors) * row_h + 8
    left, right, t_top, t_bot = 38, 22, 32, 100
    pw, ph = w - left - right, t_bot - t_top

    use_ef = all(b.get("p150_sec") is None for b in tbins)
    pvals = [float((b["ef_pct"] if use_ef else b["p150_sec"]) or 0.0) for b in tbins]
    lo, hi = min(min(pvals) - 4.0, -6.0), max(max(pvals) + 10.0, 20.0 if not use_ef else 5.0)
    span = max(hi - lo, 1.0)
    X = lambda i: left + (i + 0.3) * (pw / max(len(tbins) - 0.4, 1.0))
    Y = lambda v: t_top + ph * (1.0 - (v - lo) / span)
    y0 = Y(0.0)
    title_txt = "Run efficiency vs normal (%)" if use_ef else "Pace at 150 bpm vs normal (sec/mi)"

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Run economy by temperature and efficiency drivers">',
        f'<text class="svg-muted" x="8" y="15" font-size="12">{_esc(title_txt)}</text>',
        f'<line class="svg-grid-dash" x1="{left}" y1="{y0:.1f}" x2="{w - right}" y2="{y0:.1f}"/>',
        f'<text class="svg-muted" x="{left - 6}" y="{y0 + 4:.1f}" font-size="12" text-anchor="end">{"0%" if use_ef else "0s"}</text>',
    ]
    pts = [(X(i), Y(pvals[i]), pvals[i], b["label"]) for i, b in enumerate(tbins)]
    parts.append(f'<polyline class="svg-line-accent" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)}" fill="none" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>')
    for i, (cx, cy, pv, lbl) in enumerate(pts):
        cls = "svg-bad" if i == len(pts) - 1 else ("svg-amber" if i == len(pts) - 2 else "svg-accent")
        parts.append(f'<circle class="{cls}" cx="{cx:.1f}" cy="{cy:.1f}" r="4.2"/>')
        parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{t_bot + 16}" font-size="12" text-anchor="middle">{_esc(lbl)}</text>')
    last_x, last_y, last_v, _ = pts[-1]
    end_txt = f"{last_v:+.1f}%" if use_ef else f"{last_v:+.0f}s/mi"
    parts.append(f'<text class="svg-bad" x="{last_x + 6:.1f}" y="{last_y - 10 if last_y > t_top + 18 else last_y + 18:.1f}" font-size="12" font-weight="700" text-anchor="end">{_esc(end_txt)}</text>')

    if factors:
        parts.append(f'<line class="svg-grid" x1="8" y1="{top_h + 2}" x2="{w - 8}" y2="{top_h + 2}"/>')
        parts.append(f'<text class="svg-muted" x="8" y="{bot_top + 4}" font-size="12">Efficiency shift vs baseline (%, {hot_thr}\u00b0F+ threshold)</text>')
        label_x, zero_x, half_w = 136, 262, 48
        max_f = max([abs(float(f["ef_pct"] or 0.0)) for f in factors] + [3.0])
        parts.append(f'<line class="svg-axis" x1="{zero_x}" y1="{bot_top + 12}" x2="{zero_x}" y2="{h - 6}"/>')
        tone_cls = {"good": "svg-good", "bad": "svg-bad", "muted": "svg-neutral"}
        for j, f in enumerate(factors):
            yc = bot_top + 22 + j * row_h
            val = float(f["ef_pct"] or 0.0)
            bw = max(4.0, half_w * (abs(val) / max_f))
            bx = zero_x if val >= 0 else zero_x - bw
            parts.append(f'<text class="svg-label" x="{label_x}" y="{yc + 4:.1f}" font-size="12" text-anchor="end">{_esc(f["label"])}</text>')
            parts.append(f'<rect class="{tone_cls.get(f.get("tone", "muted"), "svg-neutral")}" x="{bx:.1f}" y="{yc - 6:.1f}" width="{bw:.1f}" height="12" rx="3" opacity="0.88"/>')
            parts.append(f'<text class="svg-label" x="{zero_x + bw + 5 if val >= 0 else zero_x - bw - 5:.1f}" y="{yc + 4:.1f}" font-size="12" font-weight="700" text-anchor="{"start" if val >= 0 else "end"}">{val:+.1f}%</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_evening_warning(chart_data: dict[str, Any]) -> str:
    tl = chart_data.get("mean_timeline") or []
    n_ep = chart_data.get("n_episodes") or len(chart_data.get("episodes") or [])
    if len(tl) < 2:
        return ""
    w, h = 360, 184
    left, right, top, bottom = 42, 22, 34, 26
    pw, ph = w - left - right, h - top - bottom
    vals = [float(p[k]) for p in tl for k in ("day_stress_dev", "hrv_dev") if p.get(k) is not None]
    lo, hi = min(min(vals, default=-18.0) - 6.0, -24.0), max(max(vals, default=14.0) + 9.0, 22.0)
    span = max(hi - lo, 1.0)
    X = lambda i: left + (i + 0.35) * (pw / max(len(tl) - 0.3, 1.0))
    Y = lambda v: top + ph * (1.0 - (v - lo) / span)
    y0 = Y(0.0)
    eve_i = min(2, len(tl) - 1)
    eve_x = X(eve_i)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Sick episodes timeline showing evening-before stress spike">',
        f'<text class="svg-muted" x="8" y="15" font-size="12">Mean across {int(n_ep)} episodes</text>',
        '<text class="svg-amber" x="304" y="15" font-size="12" font-weight="700" text-anchor="end">Day stress</text>',
        '<text class="svg-accent" x="352" y="15" font-size="12" font-weight="700" text-anchor="end">HRV</text>',
        f'<rect class="svg-shade-amber" x="{eve_x - 28:.1f}" y="{top}" width="56" height="{ph:.1f}" rx="4"/>',
        f'<text class="svg-amber" x="{eve_x:.1f}" y="{top + 13}" font-size="12" font-weight="700" text-anchor="middle">12h lead</text>',
        f'<line class="svg-grid-dash" x1="{left}" y1="{y0:.1f}" x2="{w - right}" y2="{y0:.1f}"/>',
        f'<text class="svg-muted" x="{left - 6}" y="{y0 + 4:.1f}" font-size="12" text-anchor="end">0</text>',
    ]
    s_pts = [(X(i), Y(float(p["day_stress_dev"]))) for i, p in enumerate(tl) if p.get("day_stress_dev") is not None]
    h_pts = [(X(i), Y(float(p["hrv_dev"]))) for i, p in enumerate(tl) if p.get("hrv_dev") is not None]
    if len(s_pts) >= 2:
        parts.append(f'<polyline class="svg-line-amber" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in s_pts)}" fill="none" stroke-width="2.6" stroke-linecap="round"/>')
    if len(h_pts) >= 2:
        parts.append(f'<polyline class="svg-line-accent" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in h_pts)}" fill="none" stroke-width="2.6" stroke-linecap="round"/>')
    for i, p in enumerate(tl):
        cx = X(i)
        if p.get("day_stress_dev") is not None:
            vs = float(p["day_stress_dev"])
            ys = Y(vs)
            parts.append(f'<circle class="svg-amber" cx="{cx:.1f}" cy="{ys:.1f}" r="4.5"/>')
            parts.append(f'<text class="svg-amber" x="{cx:.1f}" y="{ys + (17.0 if i == eve_i else -9.0):.1f}" font-size="12" font-weight="700" text-anchor="middle">{vs:+.0f}</text>')
        if p.get("hrv_dev") is not None:
            vh = float(p["hrv_dev"])
            yh = Y(vh)
            parts.append(f'<circle class="svg-accent" cx="{cx:.1f}" cy="{yh:.1f}" r="4.5"/>')
            parts.append(f'<text class="svg-accent" x="{cx:.1f}" y="{min(h - 24.0, yh + 17.0):.1f}" font-size="12" font-weight="700" text-anchor="middle">{vh:+.0f}</text>')
        parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{h - 6}" font-size="12" text-anchor="middle">{_esc(p["label"])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_weekend_sleep_shift(chart_data: dict[str, Any]) -> str:
    years = chart_data.get("by_year") or []
    if not years:
        return ""
    w, top, row_h = 360, 28, 32
    h = top + len(years) * row_h + 10
    label_x, bar_x, max_bw = 62, 74, 215
    max_s = max([abs(float(y["bed_shift_min"] or 0.0)) for y in years] + [60.0]) * 1.15
    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Fri/Sat vs Sun-Thu bedtime shift by year">',
        '<text class="svg-muted" x="8" y="15" font-size="12">Fri/Sat bedtime later vs Sun\u2013Thu (min)</text>',
    ]
    for i, y in enumerate(years):
        yc = top + i * row_h + 14
        sh = float(y["bed_shift_min"] or 0.0)
        bw = max(6.0, max_bw * (abs(sh) / max_s))
        parts.append(f'<text class="svg-label" x="{label_x}" y="{yc + 4:.1f}" font-size="12" font-weight="700" text-anchor="end">{_esc(y["year"])}</text>')
        parts.append(f'<rect class="svg-amber" x="{bar_x}" y="{yc - 7:.1f}" width="{bw:.1f}" height="14" rx="4" opacity="0.88"/>')
        parts.append(f'<text class="svg-label" x="{bar_x + bw + 6:.1f}" y="{yc + 4:.1f}" font-size="12" font-weight="700">{sh:+.0f} min</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_run_freq_economy(chart_data: dict[str, Any]) -> str:
    wins = chart_data.get("windows") or []
    if len(wins) < 4:
        return ""
    w, h = 360, 178
    left, right, top, bottom = 46, 16, 28, 28
    pw, ph = w - left - right, h - top - bottom
    xs = [float(x["runs_per_wk"]) for x in wins]
    ys = [float(x["pace150"]) for x in wins]
    x_lo, x_hi = max(0.0, min(xs) - 0.3), max(xs) + 0.3
    y_lo, y_hi = min(ys) - 0.15, max(ys) + 0.15
    X = lambda v: left + pw * ((v - x_lo) / max(x_hi - x_lo, 0.5))
    Y = lambda v: top + ph * (1.0 - (v - y_lo) / max(y_hi - y_lo, 0.2))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="8-week run frequency vs pace at 150 bpm">',
        '<text class="svg-muted" x="8" y="15" font-size="12">Pace at 150 bpm (min/mi) vs runs/week (8-wk blocks)</text>',
    ]
    for tick_y in (y_lo + 0.1, (y_lo + y_hi) / 2.0, y_hi - 0.1):
        yt = Y(tick_y)
        parts.append(f'<line class="svg-grid" x1="{left}" y1="{yt:.1f}" x2="{w - right}" y2="{yt:.1f}"/>')
        parts.append(f'<text class="svg-muted" x="{left - 6}" y="{yt + 4:.1f}" font-size="12" text-anchor="end">{_esc(_fmt_pace(tick_y))}</text>')

    slope_s = chart_data.get("slope_sec")
    inter_s = chart_data.get("intercept_sec")
    if slope_s is not None and inter_s is not None:
        p0 = (inter_s + slope_s * x_lo) / 60.0
        p1 = (inter_s + slope_s * x_hi) / 60.0
        parts.append(f'<line class="svg-line-good" x1="{X(x_lo):.1f}" y1="{Y(p0):.1f}" x2="{X(x_hi):.1f}" y2="{Y(p1):.1f}" stroke-width="2.2" stroke-dasharray="4 3"/>')

    for x_v, y_v in zip(xs, ys):
        parts.append(f'<circle class="svg-accent" cx="{X(x_v):.1f}" cy="{Y(y_v):.1f}" r="4.5" opacity="0.88"/>')

    for tick_x in (math_round_half(x_lo + 0.2), math_round_half((x_lo + x_hi) / 2.0), math_round_half(x_hi - 0.2)):
        parts.append(f'<text class="svg-muted" x="{X(tick_x):.1f}" y="{h - 6}" font-size="12" text-anchor="middle">{tick_x:g}/wk</text>')
    parts.append("</svg>")
    return "".join(parts)


def math_round_half(v: float) -> float:
    return round(v * 2.0) / 2.0


def svg_seasonal_daylight(chart_data: dict[str, Any]) -> str:
    effs = chart_data.get("effects") or []
    if not effs:
        return ""
    w, top, row_h = 360, 28, 34
    h = top + len(effs) * row_h + 10
    label_x, zero_x, half_w = 128, 224, 62
    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Changes per additional hour of daylight">',
        '<text class="svg-muted" x="8" y="15" font-size="12">Shift per +1 hour of daylight</text>',
        f'<line class="svg-axis" x1="{zero_x}" y1="{top}" x2="{zero_x}" y2="{h - 8}"/>',
    ]
    max_norm = {"bed_next_min": 8.0, "vol_wk": 2.0, "rhr_val": 1.0}
    for i, e in enumerate(effs):
        yc = top + i * row_h + 16
        c = float(e["coef"] or 0.0)
        scale = max(abs(c) * 1.15, max_norm.get(e["key"], 2.0))
        bw = max(4.0, half_w * (abs(c) / scale))
        bx = zero_x if c >= 0 else zero_x - bw
        cls = "svg-teal" if e["key"] == "vol_wk" else ("svg-amber" if c >= 0 else "svg-good")
        parts.append(f'<text class="svg-label" x="{label_x}" y="{yc + 4:.1f}" font-size="12" text-anchor="end">{_esc(e["label"])}</text>')
        parts.append(f'<rect class="{cls}" x="{bx:.1f}" y="{yc - 7:.1f}" width="{bw:.1f}" height="14" rx="4" opacity="0.88"/>')
        lbl_x = zero_x + bw + 5 if c >= 0 else zero_x - bw - 5
        anc = "start" if c >= 0 else "end"
        parts.append(f'<text class="svg-label" x="{lbl_x:.1f}" y="{yc + 4:.1f}" font-size="12" font-weight="700" text-anchor="{anc}">{c:+.2f} {_esc(e["unit"])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_cycling_recovery(chart_data: dict[str, Any]) -> str:
    rows = chart_data.get("lag_rows") or []
    if not rows:
        return ""
    w, h = 360, 152
    left, right, top, bottom = 42, 18, 28, 28
    pw, ph = w - left - right, h - top - bottom
    vals = [float(r["hrv"] or 0.0) for r in rows]
    lo, hi = min(min(vals) - 1.0, -1.0), max(max(vals) + 1.5, 3.0)
    span = max(hi - lo, 1.0)
    Y = lambda v: top + ph * (1.0 - (v - lo) / span)
    y0 = Y(0.0)
    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="HRV shift after cycling days">',
        '<text class="svg-muted" x="8" y="15" font-size="12">HRV vs baseline after a ride (ms)</text>',
        f'<line class="svg-grid-dash" x1="{left}" y1="{y0:.1f}" x2="{w - right}" y2="{y0:.1f}"/>',
        f'<text class="svg-muted" x="{left - 6}" y="{y0 + 4:.1f}" font-size="12" text-anchor="end">0</text>',
    ]
    step = pw / len(rows)
    for i, r in enumerate(rows):
        cx = left + step * (i + 0.5)
        v = float(r["hrv"] or 0.0)
        yv = Y(v)
        bh = max(3.0, abs(yv - y0))
        by = min(yv, y0)
        cls = "svg-good" if v >= 0 else "svg-bad"
        parts.append(f'<rect class="{cls}" x="{cx - 22:.1f}" y="{by:.1f}" width="44" height="{bh:.1f}" rx="5" opacity="0.88"/>')
        parts.append(f'<text class="svg-label" x="{cx:.1f}" y="{by - 5 if v >= 0 else by + bh + 14:.1f}" font-size="12" font-weight="700" text-anchor="middle">{v:+.1f}</text>')
        parts.append(f'<text class="svg-muted" x="{cx:.1f}" y="{h - 6}" font-size="12" text-anchor="middle">{_esc(r["label"])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_yoga_recovery(chart_data: dict[str, Any]) -> str:
    effs = chart_data.get("effects") or []
    if not effs:
        return ""
    w, top, row_h = 360, 28, 34
    h = top + len(effs) * row_h + 10
    label_x, zero_x, half_w = 122, 224, 62
    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Next-night recovery after yoga sessions">',
        '<text class="svg-muted" x="8" y="15" font-size="12">Next-night shift after yoga</text>',
        f'<line class="svg-axis" x1="{zero_x}" y1="{top}" x2="{zero_x}" y2="{h - 8}"/>',
    ]
    max_v = max([abs(float(e["coef"] or 0.0)) for e in effs] + [2.0])
    for i, e in enumerate(effs):
        yc = top + i * row_h + 16
        c = float(e["coef"] or 0.0)
        bw = max(4.0, half_w * (abs(c) / max_v))
        bx = zero_x if c >= 0 else zero_x - bw
        cls = "svg-good" if e.get("good") else "svg-bad"
        parts.append(f'<text class="svg-label" x="{label_x}" y="{yc + 4:.1f}" font-size="12" text-anchor="end">{_esc(e["label"])}</text>')
        parts.append(f'<rect class="{cls}" x="{bx:.1f}" y="{yc - 7:.1f}" width="{bw:.1f}" height="14" rx="4" opacity="0.88"/>')
        lbl_x = zero_x + bw + 5 if c >= 0 else zero_x - bw - 5
        anc = "start" if c >= 0 else "end"
        parts.append(f'<text class="svg-label" x="{lbl_x:.1f}" y="{yc + 4:.1f}" font-size="12" font-weight="700" text-anchor="{anc}">{c:+.1f} {_esc(e["unit"])}</text>')
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ Card copy & assembly
def _build_card_copy(card: dict[str, Any]) -> tuple[str, str, str, str]:
    cid = card["id"]
    m = card["metrics"]
    cd = card["chart_data"]

    if cid == "weekend_bedtime":
        headline = "Your late-night bedtime cliff is mostly a weekend effect"
        story = (
            f"Sun\u2013Thu late nights average {m['wkday_late_hrv']:+.1f} ms HRV when you keep a full night in bed. "
            f"At the same bedtime, Fri/Sat nights drop {m['wknd_late_hrv']:+.1f} ms."
        )
        action = "Protect Fri/Sat wind-down and finish heavy meals or drinks 3 hours before bed to narrow the weekend gap."
        svg = svg_weekend_bedtime(cd)
    elif cid == "stressor_budget":
        headline = "You absorb one daily stressor fine, then hit a cliff at two"
        story = (
            f"Any single stressor\u2014late bed ({m['late_bed_label']}+), high day stress ({m['hi_stress_thr']}+), "
            f"or a big run ({m['big_run_mi_thr']:g}+ mi)\u2014keeps HRV crash risk near {m['k1_crash']:.0f}%. "
            f"Stacking two jumps your crash rate to {m['k2_crash']:.0f}%."
        )
        action = f"Stick to one heavy stressor per day: on high-stress days ({m['hi_stress_thr']}+), shorten the run or get lights out before {m['early_bed_label']}."
        svg = svg_stressor_budget(cd)
    elif cid == "prebed_forecaster":
        headline = "A 9 PM check predicts tonight's HRV crash before bed"
        story = (
            f"On held-out nights, a Green 9 PM call crashes only {m['green_crash_pct']:.0f}% of the time, "
            f"while a Red call crashes {m['red_crash_pct']:.0f}% of the time."
        )
        action = "Do an 8:30\u20139:00 PM pre-bed check-in: on Red nights, pull lights out forward and keep tomorrow's effort easy."
        svg = svg_forecaster_cal(cd)
    elif cid == "run_couch_wave":
        mode = m.get("mode", "both")
        low_k = m.get("low_step_k", 10)
        sed_hrv = float(m.get("sed_72h_hrv") or 0.0)
        sed_rhr = float(m.get("sed_72h_rhr") or 0.0)
        sed_phrase = (
            f"drags HRV {sed_hrv:+.1f} ms and lifts resting HR {sed_rhr:+.1f} bpm"
            if (sed_hrv <= -0.8 and sed_rhr >= 0.3)
            else (f"drags HRV {sed_hrv:+.1f} ms" if sed_hrv <= -0.8 else f"lifts resting HR {sed_rhr:+.1f} bpm")
        )
        if mode == "run_only":
            headline = "Your best HRV nights follow runs two days earlier"
            story = f"After overnight strain clears, a run lifts HRV {m['run_48h_hrv']:+.1f} ms two nights later and trims sleep stress {m['run_48h_ss']:+.1f}."
            action = "To peak for a key session, place a solid run 48 hours prior with an easy day in between."
        elif mode == "sed_only":
            headline = f"Low-step days under {low_k:g}k leave an autonomic dip three nights later"
            story = f"Days under {m['low_step_thr']:,} steps show a delayed dip three nights later ({sed_phrase})."
            action = f"Keep non-running recovery days above {m['low_step_thr']:,} easy walking steps to avoid the 3-day dip."
        else:
            headline = "Your best HRV nights follow runs two days earlier, not rest days"
            story = (
                f"A run lifts HRV {m['run_48h_hrv']:+.1f} ms two nights later once overnight strain clears. "
                f"Days under {m['low_step_thr']:,} steps {sed_phrase} three nights later."
            )
            action = f"Keep non-running days above {m['low_step_thr']:,} easy steps and place a solid run 48 hours before a key session."
        svg = svg_run_vs_couch_wave(cd)
    elif cid == "baseline_map":
        has_wx, has_runs = bool(m.get("has_wx")), bool(m.get("has_runs"))
        if has_runs and has_wx:
            headline = "Running sets your floor while daylight and stress move the tide"
            story = f"28-day running volume ({m['hrv_mi100']:+.1f} ms per 100 mi), daylight ({m['hrv_daylight_h']:+.1f} ms/h), and daytime stress explain {m['hrv_r2_pct']:.0f}% of your HRV baseline swings."
        elif has_runs:
            headline = "Training volume and daily stress explain most of your HRV baseline"
            story = f"28-day running volume ({m['hrv_mi100']:+.1f} ms per 100 mi) and daytime stress explain {m['hrv_r2_pct']:.0f}% of monthly HRV shifts."
        else:
            headline = "Daylight and daytime stress drive your long-term HRV tide"
            story = f"Local daylight and daytime stress explain {m['hrv_r2_pct']:.0f}% of your monthly HRV swings."
        action = "Expect a seasonal winter dip rather than sudden decline, and hold steady weekly mileage when healthy."
        svg = svg_baseline_map(cd)
    elif cid == "calendar_recovery":
        headline = f"{m['worst_label']} days cost recovery more than other calendar events"
        story = (
            f"{m['worst_label']} shifts daytime stress {m['worst_ds']:+.1f} pts and next-night HRV {m['worst_hrv']:+.1f} ms, "
            f"compared with {m['best_label'].lower()} ({m['best_ds']:+.1f} stress, {m['best_hrv']:+.1f} ms HRV)."
        )
        action = f"Treat {m['worst_label'].lower()} days as a heavy stressor: avoid stacking a big run or late bedtime the same day."
        svg = svg_calendar_forest(cd)
    elif cid == "run_economy_cliff":
        hot_thr = m.get("hot_thr", 80)
        pace_bit = (
            f" Above {hot_thr}\u00b0F, effort-adjusted pace slows {m['hot_p150_raw']:+.0f} sec/mi."
            if m.get("hot_p150_raw") is not None
            else f" Above {hot_thr}\u00b0F, running efficiency drops {m['hot_ef']:+.1f}%."
        )
        headline = f"Heat above {hot_thr}\u00b0F and rest spacing drive run economy"
        story = f"2+ rest days add {m['rest3_ef']:+.1f}% efficiency and morning starts help.{pace_bit}"
        action = f"Schedule key workouts before 9:30 AM after rest days, and ease pace targets in {hot_thr}\u00b0F+ heat."
        svg = svg_run_economy_cliff(cd)
    elif cid == "evening_sick_warning":
        headline = "Unexplained evening stress gives a 12-hour head start before sick nights"
        story = (
            f"Across {m['n_episodes']} episodes, daytime stress averages {m['d1_stress_diff']:+.1f} pts above usual the day before onset. "
            f"An evening stress trigger flags {m['rule_pct']:.0f}% early."
        )
        action = f"If daytime stress runs {m['rule_thr']}+ pts above usual without a big run, hydrate, hit bed early, and pause tomorrow's workout."
        svg = svg_evening_warning(cd)
    elif cid == "weekend_sleep_shift":
        headline = f"Fri/Sat bedtimes drift {abs(m['bed_shift_min']):.0f} minutes later every year"
        story = (
            f"Across {m['n_years']} years of sleep logs, Friday and Saturday lights-out runs {m['bed_shift_min']:+.0f} minutes later "
            f"than Sun\u2013Thu ({m['latest_shift_min']:+.0f} min in {m['latest_year']})."
        )
        action = "Keep Friday and Saturday bedtime within 30 minutes of your weeknight norm to protect weekend sleep recovery."
        svg = svg_weekend_sleep_shift(cd)
    elif cid == "run_freq_economy":
        headline = "Running more days per week sharpens your pace at the same heart rate"
        story = (
            f"Across {m['n_windows']} eight-week blocks, blocks above {m['med_freq']:.1f} runs/week average "
            f"{m['high_freq_pace']} at 150 bpm vs {m['low_freq_pace']} in sparser weeks ({m['diff_sec']:+.0f} sec/mi)."
        )
        action = "Build frequency first with short, easy 3\u20134 mile outings before stretching single-day long-run distance."
        svg = svg_run_freq_economy(cd)
    elif cid == "seasonal_daylight_swing":
        bits = []
        if m.get("bed_min_per_h") is not None:
            bits.append(f"bedtime shifts {m['bed_min_per_h']:+.0f} min/h")
        if m.get("vol_mi_per_h") is not None:
            bits.append(f"weekly run miles shift {m['vol_mi_per_h']:+.1f} mi/h")
        if m.get("rhr_bpm_per_h") is not None:
            bits.append(f"resting HR shifts {m['rhr_bpm_per_h']:+.2f} bpm/h")
        headline = "Short winter days shift your sleep, mileage, and resting HR together"
        story = (
            f"Across a {m['dl_min']:.1f}\u2013{m['dl_max']:.1f} h seasonal daylight swing, each hour of daylight moves: "
            + ", ".join(bits)
            + "."
        )
        action = "Treat mild winter volume dips and seasonal RHR drift as normal photoperiod rhythm rather than sudden detraining."
        svg = svg_seasonal_daylight(cd)
    elif cid == "cycling_recovery":
        bits = []
        if m.get("hrv_48h") is not None:
            bits.append(f"next-48h HRV averages {m['hrv_48h']:+.1f} ms after rides")
        if m.get("rhr_per_5h") is not None:
            bits.append(f"each +5 cycling hours over 28 days shifts resting HR {m['rhr_per_5h']:+.1f} bpm")
        headline = "Cycling cross-training pairs with stronger 48h HRV and lower resting HR"
        story = f"Across {m['n_rides']} ride days, " + " and ".join(bits) + "."
        action = "Keep easy aerobic rides in the rotation on non-running days to add low-impact cardiovascular volume."
        svg = svg_cycling_recovery(cd)
    elif cid == "yoga_recovery":
        bits = []
        if m.get("hrv_diff") is not None:
            bits.append(f"HRV {m['hrv_diff']:+.1f} ms")
        if m.get("ss_diff") is not None:
            bits.append(f"sleep stress {m['ss_diff']:+.1f}")
        if m.get("rhr_diff") is not None:
            bits.append(f"resting HR {m['rhr_diff']:+.1f} bpm")
        headline = "Yoga days show calmer overnight recovery on the following night"
        story = f"On {m['n_yoga']} yoga days (adjusted for weekday, year, and run miles), next-night signals shift: " + ", ".join(bits) + "."
        action = "Use a 30\u201345 min mobility or yoga session after heavy training or high-stress workdays to ease overnight strain."
        svg = svg_yoga_recovery(cd)
    else:
        raise ValueError(f"Unknown deep insight card id: {cid}")

    return headline, story, action, svg


def render_deep_card(card: dict[str, Any]) -> str:
    headline, story, action, svg_html = _build_card_copy(card)
    kicker = card["kicker"]
    badge = card.get("badge")
    badge_html = f'<span class="chip chip-lead">{_esc(badge)}</span>' if badge else ""
    bullets = card.get("stats_bullets") or []
    num_html = ""
    if bullets:
        items = "".join(f"<li>{_esc(b)}</li>" for b in bullets)
        num_html = (
            '<details class="num-details"><summary>See the numbers</summary>'
            f'<ul class="num-list">{items}</ul>'
            "</details>"
        )
    return (
        '<article class="card insight-card">'
        f'<div class="card-meta"><span class="mod-pill">{_esc(kicker)}</span>{badge_html}</div>'
        f"<h3>{_esc(headline)}</h3>"
        f'<p class="lede">{_esc(story)}</p>'
        + (f'<div class="chart">{svg_html}</div>' if svg_html else "")
        + f'<div class="ins-action"><strong>Do this:</strong> {_esc(action)}</div>'
        + num_html
        + "</article>"
    )


def render_deep_insights_section(
    cards_data: dict[str, Any],
    max_visible: int | None = None,
) -> str:
    cards = sorted(cards_data.get("cards") or [], key=lambda c: int(c.get("order", 99)))
    if max_visible is not None:
        cards = cards[:max_visible]
    if not cards:
        return ""
    rendered = "".join(render_deep_card(c) for c in cards)
    n_days = cards_data.get("n_days")
    note = f"Statistically gated patterns across {int(n_days):,} days" if n_days else "Statistically gated personal patterns"
    return (
        '<section id="insights" class="sec">'
        f'<div class="sec-head"><h2>Personal insights</h2><span class="sec-note">{_esc(note)}</span></div>'
        f'<div class="insights-grid">{rendered}</div>'
        "</section>"
    )


def render_extra_deep_cards_drawer(
    cards_data: dict[str, Any],
    start_index: int = 8,
) -> str:
    cards = sorted(cards_data.get("cards") or [], key=lambda c: int(c.get("order", 99)))
    extra = cards[start_index:]
    if not extra:
        return ""
    rendered = "".join(render_deep_card(c) for c in extra)
    return (
        '<details class="mod-drawer">'
        '<summary><span class="drawer-title">More personal insights</span>'
        f'<span class="drawer-count">{len(extra)} {"insight" if len(extra) == 1 else "insights"}</span></summary>'
        f'<div class="drawer-body"><div class="insights-grid" style="margin-top:8px">{rendered}</div></div>'
        "</details>"
    )

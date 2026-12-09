"""Aura v3 — one-line plain-English ledes for the report cards (the full stats stay one tap away).

Modules write precise, stats-heavy paragraphs. On a phone the first thing you read must be the takeaway, so this
pass composes a short lede for the findings whose first sentence is not already one, from the same numbers (parsed
from the finding text or read from module ctx — nothing new is computed here). Everything else gets an automatic
lede in report_v3 (first sentence, baseline boilerplate stripped).
"""
from __future__ import annotations

import re

from .findings import Finding

# headline duplicates: covered better by another finding
NO_HEADLINE = {"cal_weekend"}


def _m(pat: str, text: str):
    return re.search(pat, text)


def _recipe_score(f: Finding) -> str | None:
    t = f.text
    bed = _m(r"bedtime (\d\d:\d\d) on best nights vs (\d\d:\d\d)", t)
    tib = _m(r"time in bed ([\d.]+)h vs ([\d.]+)h", t)
    st = _m(r"daytime stress the day before ([\d.]+) vs ([\d.]+)", t)
    if not (bed and tib and st):
        return None
    return (f"Your best-scoring nights: lights out around {bed.group(1)} (worst nights {bed.group(2)}), "
            f"{float(tib.group(1)):.1f} h in bed (vs {float(tib.group(2)):.1f}), and a calmer day before "
            f"(Garmin stress {float(st.group(1)):.0f} vs {float(st.group(2)):.0f}).")


def _recipe_hrv(f: Finding) -> str | None:
    t = f.text
    st = _m(r"daytime stress the day before ([\d.]+) vs ([\d.]+)", t)
    bb = _m(r"Body Battery low the day before ([\d.]+) vs ([\d.]+)", t)
    tib = _m(r"time in bed ([\d.]+)h vs ([\d.]+)h", t)
    mi = _m(r"miles run the day before ([\d.]+)mi vs ([\d.]+)mi", t)
    if not (st and bb and tib):
        return None
    s = (f"Your best HRV nights follow calm days (stress {float(st.group(1)):.0f} vs {float(st.group(2)):.0f}) that leave "
         f"Body Battery in reserve (low of {float(bb.group(1)):.0f} vs {float(bb.group(2)):.0f}), plus "
         f"{float(tib.group(1)):.1f} h in bed")
    if mi:
        s += f"; your worst ones follow bigger run days ({float(mi.group(2)):.1f} vs {float(mi.group(1)):.1f} mi)"
    return s + "."


def _rhythm(f: Finding, ctx: dict) -> str | None:
    rows = (ctx.get("rhythm") or {}).get("dow") or []
    rows = [r for r in rows if r.get("score") is not None]
    if len(rows) < 7:
        return None
    worst = min(rows, key=lambda r: r["score"])
    best = max(rows, key=lambda r: r["score"])
    hrv = _m(r"Sat next-night HRV ([+-][\d.]+) ms", f.text)
    tail = f", HRV {hrv.group(1)} ms vs your other nights" if hrv and worst["dow"] == "Sat" else ""
    return (f"The night after {worst['dow']} is your weakest of the week (sleep score {worst['score']:.0f}{tail}); "
            f"the night after {best['dow']} is your best ({best['score']:.0f}).")


def _travel(f: Finding) -> str | None:
    sc = _m(r"sleep score averages ([\d.]+) pts lower", f.text)
    rb = _m(r"rebound takes a median (\d+) nights", f.text)
    if not sc:
        return None
    return (f"Coming home from a trip costs you about {float(sc.group(1)):.0f} sleep-score points for the first 3 nights"
            + (f"; HRV and resting HR are back to normal after a median {rb.group(1)} nights." if rb else "."))


def apply(findings: list[Finding], ctx: dict) -> list[Finding]:
    for f in findings:
        lede = None
        try:
            if f.id == "recipe_score":
                lede = _recipe_score(f)
            elif f.id == "recipe_hrv_dev":
                lede = _recipe_hrv(f)
            elif f.id == "rhythm_dow_effects":
                lede = _rhythm(f, ctx)
            elif f.id == "travel_post_overall":
                lede = _travel(f)
        except Exception:  # noqa: BLE001  a lede is cosmetic; never break the report
            lede = None
        if lede:
            f.extra["lede"] = lede
        if f.id in NO_HEADLINE:
            f.extra["no_headline"] = True
    return findings

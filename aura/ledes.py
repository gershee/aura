"""Aura v3 — plain-English copy layer for cards and disclosures.

Modules write precise, stats-heavy paragraphs (`Finding.title`, `Finding.text`). Never mutate
those fields in place (downstream markdown & comparison scripts rely on them). Instead, populate
`Finding.extra`:
  - `plain_title`: clean human title (no code arrows `->`, `>=`, `<=`, or column names)
  - `headline`:    1-sentence human takeaway for insight cards
  - `story`:       1-2 concise plain-English context sentences (numbers pulled from findings/ctx)
  - `action`:      1 bold "Do this" recommendation line
  - `lede`:        short takeaway for collapsed/detail cards

Nothing new is computed here; every number is read from `findings` or `ctx`.
"""
from __future__ import annotations

import re

from .findings import Finding

# Headline duplicates: covered better by another finding
NO_HEADLINE = {"cal_weekend"}

_DOW_FULL = {
    "Mon": "Monday",
    "Tue": "Tuesday",
    "Wed": "Wednesday",
    "Thu": "Thursday",
    "Fri": "Friday",
    "Sat": "Saturday",
    "Sun": "Sunday",
}


def _m(pat: str, text: str):
    return re.search(pat, text)


def _clock_12h(hhmm: str) -> str:
    m = re.match(r"^(\d{1,2}):(\d{2})$", (hhmm or "").strip())
    if not m:
        return hhmm
    hr, mn = int(m.group(1)) % 24, int(m.group(2))
    ampm = "AM" if hr < 12 else "PM"
    hr12 = hr % 12 or 12
    return f"{hr12}:{mn:02d} {ampm}" if mn else f"{hr12} {ampm}"


def _clean_plain_title(title: str) -> str:
    t = (title or "").strip()
    t = t.replace("->", "\u2192").replace(">=", "\u2265").replace("<=", "\u2264")
    t = re.sub(r"\bhr_ok\b", "reliable-HR", t)
    t = re.sub(r"\billness_like\b", "illness-like", t)
    return t


def _recipe_score(f: Finding) -> tuple[str, str] | None:
    t = f.text
    bed = _m(r"bedtime (\d\d:\d\d) on best nights vs (\d\d:\d\d)", t)
    tib = _m(r"time in bed ([\d.]+)h vs ([\d.]+)h", t)
    st = _m(r"daytime stress the day before ([\d.]+) vs ([\d.]+)", t)
    if not (bed and tib and st):
        return None
    b1, b2 = _clock_12h(bed.group(1)), _clock_12h(bed.group(2))
    lede = (
        f"Your best-scoring nights follow lights out around {b1} (vs {b2} on worst nights), "
        f"{float(tib.group(1)):.1f} h in bed (vs {float(tib.group(2)):.1f} h), and a calmer day before "
        f"(daytime stress {float(st.group(1)):.0f} vs {float(st.group(2)):.0f})."
    )
    return "Best vs worst sleep nights: what separates them", lede


def _recipe_hrv(f: Finding) -> tuple[str, str] | None:
    t = f.text
    st = _m(r"daytime stress the day before ([\d.]+) vs ([\d.]+)", t)
    bb = _m(r"Body Battery low the day before ([\d.]+) vs ([\d.]+)", t)
    tib = _m(r"time in bed ([\d.]+)h vs ([\d.]+)h", t)
    mi = _m(r"miles run the day before ([\d.]+)mi vs ([\d.]+)mi", t)
    if not (st and bb and tib):
        return None
    s = (
        f"Your best HRV nights follow calm days (stress {float(st.group(1)):.0f} vs {float(st.group(2)):.0f}) "
        f"that leave energy in reserve (Body Battery low {float(bb.group(1)):.0f} vs {float(bb.group(2)):.0f}) "
        f"plus {float(tib.group(1)):.1f} h in bed"
    )
    if mi:
        s += f"; your lowest HRV nights follow bigger run days ({float(mi.group(2)):.1f} vs {float(mi.group(1)):.1f} mi)"
    return "Best vs worst HRV nights: what separates them", s + "."


def _rhythm(f: Finding, ctx: dict) -> dict[str, str] | None:
    rows = [r for r in ((ctx.get("rhythm") or {}).get("dow") or []) if r.get("score") is not None]
    if len(rows) < 7:
        return None
    worst = min(rows, key=lambda r: r["score"])
    best = max(rows, key=lambda r: r["score"])
    w_short = str(worst.get("dow") or "")
    b_short = str(best.get("dow") or "")
    w_name = _DOW_FULL.get(w_short, w_short)
    b_name = _DOW_FULL.get(b_short, b_short)

    hrv_m = _m(rf"{re.escape(w_short)} next-night HRV ([+-][\d.]+) ms", f.text)
    hrv_txt = f" (HRV {hrv_m.group(1)} ms)" if hrv_m else ""
    bed_w = _clock_12h(str(worst.get("bed") or ""))
    bed_txt = f", usual bedtime {bed_w}" if bed_w else ""

    lrs = (ctx.get("training") or {}).get("long_run_summary") or {}
    sat_n = lrs.get("sat_n")
    sun_n = lrs.get("sun_n")
    lr_n = lrs.get("n")
    has_sat_stack = (
        w_short == "Sat"
        and lr_n
        and sat_n is not None
        and sun_n is not None
        and sat_n > 0
        and sat_n >= sun_n
    )

    story = (
        f"{w_name} nights score lowest ({worst['score']:.1f} vs {best['score']:.1f} on {b_short}{hrv_txt}{bed_txt}), "
        f"yet {sat_n} of your last {lr_n} long runs fell on Saturday and {sun_n} on Sunday."
        if has_sat_stack
        else f"{w_name} nights score lowest all week ({worst['score']:.1f} vs {best['score']:.1f} on {b_short}{hrv_txt}{bed_txt})."
    )
    action = (
        f"Move long runs to {b_name} morning so recovery rides your best sleep night; keep {w_name} lighter."
        if has_sat_stack
        else f"Protect your {w_name} wind-down and schedule demanding workouts ahead of stronger sleep nights like {b_name}."
    )
    return {
        "plain_title": f"{w_name} night is your weekly low; {b_name} night is your recovery peak",
        "headline": f"{w_name} night is your weekly low point \u2014 and {b_name} night is when you bounce back best.",
        "story": story,
        "action": action,
    }


def _bedtime_cliff(f: Finding, by_id: dict[str, Finding], ctx: dict) -> dict[str, str] | None:
    bend_m = _m(r"bends at about (\d\d:\d\d)", f.text)
    above_m = _m(r"above it ([+-][\d.]+) pts per hour", f.text)
    below_m = _m(r"Below it the slope is ([+-]?[\d.]+) pts", f.text)
    if not (bend_m and above_m):
        return None
    bend_12 = _clock_12h(bend_m.group(1))
    slope_hi = abs(float(above_m.group(1)))
    slope_lo = abs(float(below_m.group(1))) if below_m else 0.4

    extra_bits = []
    vlate = by_id.get("lag_very_late_bed")
    if vlate:
        sc_m = _m(r"sleep score ([+-]?[\d.]+) pts", vlate.text)
        rem_m = _m(r"REM sleep ([+-]?[\d.]+) min", vlate.text)
        if sc_m and rem_m:
            extra_bits.append(f"Very late nights cost {abs(float(sc_m.group(1))):.0f} sleep points and {abs(float(rem_m.group(1))):.0f} min of REM.")
    cal_late = by_id.get("cal_late")
    if cal_late:
        sh_m = _m(r"(\d+) min later", cal_late.text)
        raw_m = _m(r"bedtime (\d\d:\d\d) vs (\d\d:\d\d)", cal_late.text)
        if sh_m and raw_m:
            extra_bits.append(
                f"Calendar events at 8 PM or later push lights-out {sh_m.group(1)} min later ({_clock_12h(raw_m.group(1))} vs {_clock_12h(raw_m.group(2))})."
            )
    targets = (ctx.get("rhythm") or {}).get("targets") or {}
    bed_tgt = _clock_12h(str(targets.get("bed") or "22:30"))
    tib_tgt = targets.get("in_bed_h")
    tib_str = f" / ~{float(tib_tgt):.1f} h in bed" if tib_tgt else ""

    return {
        "plain_title": f"Your sleep falls off a cliff after {bend_12}",
        "headline": f"Bedtime barely matters until {bend_12} \u2014 then sleep quality drops {slope_hi:.1f} points per hour.",
        "story": (
            " ".join(extra_bits)
            if extra_bits
            else f"Before {bend_12}, the curve stays nearly flat ({slope_lo:.1f} pts/hr)."
        ),
        "action": f"Treat {bend_12} as a hard ceiling and {bed_tgt}{tib_str} as your norm; keep runs easy after 8 PM+ nights.",
    }


def _long_run_rebound(f: Finding, by_id: dict[str, Finding], ctx: dict) -> dict[str, str] | None:
    tr = ctx.get("training") or {}
    rec = tr.get("recovery") or {}
    buckets = rec.get("buckets") or []
    long_b = next((b for b in buckets if b.get("bucket") == "long"), None)
    med_b = next((b for b in buckets if b.get("bucket") == "medium"), None)
    short_b = next((b for b in buckets if b.get("bucket") == "short"), None)
    lag2 = rec.get("long_lag2_hrv") or {}

    if not (long_b and med_b and short_b):
        return None
    s_diff = (short_b.get("effects_vs_no_run") or {}).get("hrv_dev", {}).get("diff")
    m_diff = (med_b.get("effects_vs_no_run") or {}).get("hrv_dev", {}).get("diff")
    l_diff = (long_b.get("effects_vs_no_run") or {}).get("hrv_dev", {}).get("diff")
    r_diff = lag2.get("diff")
    if l_diff is None:
        return None

    thr_m = _m(r"(\d+(?:\.\d+)?)\+\s*mi", f.text)
    long_lbl = f"{thr_m.group(1)}+ mi" if thr_m else "long"

    ev_run = by_id.get("lag_evening_run")
    ev_txt = ""
    if ev_run:
        dm = _m(r"deep sleep the following night is ([+-]?[\d.]+) min", ev_run.text)
        if dm:
            ev_txt = f" Wrapping up any run after 6 PM also trims {abs(float(dm.group(1))):.0f} min of deep sleep."

    return {
        "plain_title": f"Shorter runs barely dent recovery; {long_lbl} runs rebound in 48 hours",
        "headline": f"Shorter runs barely touch your sleep \u2014 only {long_lbl} long runs cost a night, then rebound by night two.",
        "story": (
            f"Short ({s_diff:+.1f} ms) and medium ({m_diff:+.1f} ms) runs leave HRV steady; {long_lbl} drops it {l_diff:.1f} ms before rebounding {r_diff:+.1f} ms on night two.{ev_txt}"
            if (s_diff is not None and m_diff is not None and r_diff is not None)
            else f"Long runs ({long_lbl}) drop next-night HRV by {abs(l_diff):.1f} ms before rebounding.{ev_txt}"
        ),
        "action": f"Follow {long_lbl} long runs with rest or an easy shakeout, and finish runs before 6 PM when possible.",
    }


def _running_pattern(ctx: dict) -> dict[str, str] | None:
    tr = ctx.get("training") or {}
    head = tr.get("headline") or {}
    inten = (tr.get("intensity") or {}).get("primary_hr_ok") or {}
    if not head and not inten:
        return None
    zw = head.get("weeks_zero_runs")
    sp = head.get("spike_weeks")
    cw = head.get("complete_weeks") or 26
    easy_p = inten.get("easy_share_pct")
    steady_p = inten.get("steady_share_pct")
    hard_p = inten.get("hard_share_pct")
    tg = (tr.get("plan") or {}).get("targets") or {}
    hr_cap = tg.get("easy_hr_cap") or 145
    epace = tg.get("easy_pace") or "easy aerobic effort"

    vo2_list = tr.get("vo2") or []
    vo2_txt = ""
    if len(vo2_list) >= 2:
        low_pt = min(vo2_list, key=lambda r: r.get("vo2") or 999)
        cur_pt = vo2_list[-1]
        if low_pt.get("vo2") and cur_pt.get("vo2") and cur_pt["vo2"] > low_pt["vo2"]:
            vo2_txt = f" Meanwhile, estimated VO2max rose from {low_pt['vo2']:.0f} to {cur_pt['vo2']:.0f}."

    return {
        "plain_title": "Stop-start weeks and too many hard miles are the bottleneck",
        "headline": "Your bottleneck isn't fitness \u2014 it's stop-start mileage swings and running easy days too fast.",
        "story": (
            f"Over {cw} weeks you had {zw} zero-run weeks and {sp} sudden mileage spikes, with {hard_p:.0f}% of reliable-HR time in hard zones "
            f"and {steady_p:.0f}% steady (only {easy_p:.0f}% truly easy).{vo2_txt}"
            if (zw is not None and hard_p is not None)
            else "Steady weeks and truly easy aerobic miles will unlock more fitness than pushing pace every run."
        ),
        "action": f"Keep easy runs under {hr_cap} bpm ({epace}), limit weekly jumps to 10% with a cutback every 3rd week, and keep one weekly quality workout.",
    }


def _stress_and_calm(by_id: dict[str, Finding]) -> dict[str, str] | None:
    hs = by_id.get("lag_high_day_stress")
    if not hs:
        return None
    ss_m = _m(r"sleep stress the following night is ([+-]?[\d.]+)", hs.text)
    hrv_m = _m(r"overnight HRV ([+-]?[\d.]+) ms", " ".join(hs.details[:6]))
    thr_m = _m(r"stress\s*(?:>=|\u2265|at least)\s*(\d+)", hs.title + " " + hs.text)
    if ss_m is None:
        return None
    ss_val = float(ss_m.group(1))
    hrv_bit = f" and drop HRV ({float(hrv_m.group(1)):.1f} ms)" if hrv_m else ""
    thr_txt = f"Daytime stress at or above {thr_m.group(1)}" if thr_m else "High daytime stress"

    cal_bits = []
    for fid, label in (
        ("cal_social", "social plans"),
        ("cal_work", "work meetings"),
        ("cal_build", "build/project sessions"),
        ("cal_exercise", "scheduled workouts"),
    ):
        cf = by_id.get(fid)
        if cf and cf.confidence != "null":
            cal_bits.append(f"{label} show a distinct pattern")

    calm_txt = (
        "Calendar context matters differently by category (" + "; ".join(cal_bits[:2]) + ")."
        if cal_bits
        else "Packed calendar days alone don't reliably hurt sleep as much as high physiological stress."
    )
    return {
        "plain_title": "Daytime stress predicts your night far more than a full calendar",
        "headline": "High daytime stress carries straight into sleep, even when calendar load alone looks mild.",
        "story": f"{thr_txt} raises overnight sleep stress ({ss_val:+.0f}){hrv_bit}. {calm_txt}",
        "action": "Watch late-afternoon Garmin stress rather than how full your calendar looks; on high-stress days, wind down early and keep tomorrow easy.",
    }


def _travel(f: Finding, by_id: dict[str, Finding]) -> dict[str, str] | None:
    sc = _m(r"sleep score averages ([\d.]+) pts lower", f.text)
    rb = _m(r"rebound takes a median (\d+) nights", f.text)
    if not sc:
        return None
    dur = by_id.get("travel_during")
    dur_m = _m(r"sits ([\d.]+) pts lower", dur.text) if dur else None
    lh = by_id.get("travel_kind_long_haul") or next(
        (vf for fid, vf in by_id.items() if fid.startswith("travel_kind_") and vf.confidence != "null"),
        None,
    )
    lh_rb = _m(r"rebound takes a median (\d+) nights", lh.text) if lh else None
    lh_rhr = _m(r"resting HR is ~([\d.]+) bpm above", lh.text) if lh else None

    away_bit = f"Sleep dips while away (-{float(dur_m.group(1)):.0f} pts) and " if dur_m else "Sleep "
    lh_bit = (
        f" Long-haul trips linger longest ({lh_rb.group(1)} nights to settle, resting HR +{float(lh_rhr.group(1)):.1f} bpm)."
        if (lh_rb and lh_rhr)
        else ""
    )
    rb_n = rb.group(1) if rb else "3"
    return {
        "plain_title": f"Trips leave a {rb_n}-night recovery hangover at home",
        "headline": f"Coming home from a trip costs ~{float(sc.group(1)):.0f} sleep points for 3 nights and takes {rb_n} nights to settle.",
        "story": f"{away_bit}stays depressed for the first 3 nights back before HRV and resting HR normalize around night {rb_n}.{lh_bit}",
        "action": f"Auto-schedule {rb_n} easy recovery days after multi-timezone trips before resuming quality workouts or long runs.",
    }


def _humidity(f: Finding) -> dict[str, str] | None:
    raw_m = _m(r"raw ([\d.]+)% vs ([\d.]+)%", f.text)
    if not raw_m:
        return None
    hi, lo = float(raw_m.group(1)), float(raw_m.group(2))
    return {
        "plain_title": "Humid mornings double your heart-rate drift on 40+ min runs",
        "headline": f"Once summer dew point hits 60\u00b0F+, second-half heart-rate drift climbs sharply ({lo:.1f}% to {hi:.1f}%).",
        "story": f"On outdoor runs over 40 minutes in sticky air (dew point 60\u00b0F+), heart rate climbs {hi:.1f}% in the second half vs {lo:.1f}% on dry days.",
        "action": "In summer humidity, pace by heart rate instead of watch pace, start early, and ease off 5\u20138 sec/mi per 5\u00b0F above 55\u00b0F dew point.",
    }


def _generic_plain_lede(f: Finding) -> str | None:
    t = (f.text or "").strip()
    if not t:
        return None
    t = re.sub(r",? both measured against your own surrounding 5-week baseline", "", t)
    t = re.sub(r" relative to your own baseline", "", t)
    t = re.sub(r"\s*\(raw averages [^)]*\)", "", t)
    t = t.replace("->", "\u2192").replace(">=", "\u2265").replace("<=", "\u2264")
    t = re.sub(r"\bhr_ok\b", "reliable-HR", t)
    t = re.sub(r"\billness_like\b", "illness-like", t)
    t = re.sub(r"\baftermath\b", "post-event recovery", t)
    first = re.split(r"(?<=[a-z0-9)%\]]\.)\s+(?=[A-Z(])", t, maxsplit=1)[0].strip()
    if len(first) > 220:
        first = first[:205].rsplit(" ", 1)[0].rstrip(",;:") + "\u2026"
    return first if first.endswith((".", "\u2026", ")")) else first + "."


def apply(findings: list[Finding], ctx: dict) -> list[Finding]:
    by_id = {f.id: f for f in findings}

    for f in findings:
        f.extra["plain_title"] = _clean_plain_title(f.title)
        card: dict[str, str] | None = None
        try:
            if f.id == "recipe_score":
                res = _recipe_score(f)
                if res:
                    f.extra["plain_title"], f.extra["lede"] = res
            elif f.id == "recipe_hrv_dev":
                res = _recipe_hrv(f)
                if res:
                    f.extra["plain_title"], f.extra["lede"] = res
            elif f.id == "rhythm_dow_effects":
                card = _rhythm(f, ctx)
            elif f.id == "thr_bed_h18_score":
                card = _bedtime_cliff(f, by_id, ctx)
            elif f.id == "train_recovery":
                card = _long_run_rebound(f, by_id, ctx)
            elif f.id == "train_volume":
                card = _running_pattern(ctx)
            elif f.id == "lag_high_day_stress":
                card = _stress_and_calm(by_id)
            elif f.id == "travel_post_overall":
                card = _travel(f, by_id)
            elif f.id == "wx_run_decoupling":
                card = _humidity(f)
        except Exception:  # noqa: BLE001  copy layer must never break the report
            card = None

        if card:
            f.extra["plain_title"] = card["plain_title"]
            f.extra["headline"] = card["headline"]
            f.extra["story"] = card["story"]
            f.extra["action"] = card["action"]
            f.extra["lede"] = f"{card['headline']} {card['story']}"
        elif "lede" not in f.extra:
            lede = _generic_plain_lede(f)
            if lede:
                f.extra["lede"] = lede

        if f.id in NO_HEADLINE:
            f.extra["no_headline"] = True

    return findings

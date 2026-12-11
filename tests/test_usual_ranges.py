"""Regression tests verifying Today hero and sparklines share one usual-range baseline."""
from __future__ import annotations

import html
import re

import numpy as np
import pandas as pd

from aura import report_v3
from aura.modules import recovery


def _make_regime_shift_df() -> pd.DataFrame:
    """Build a synthetic 370-night history where older (365d) vs recent (60d) baselines differ sharply."""
    rng = np.random.default_rng(12345)
    n_old, n_recent = 300, 70
    n = n_old + n_recent
    dates = pd.date_range("2025-01-01", periods=n, freq="D")

    hrv = np.concatenate([rng.normal(40.0, 3.0, n_old), rng.normal(62.0, 4.0, n_recent)])
    rhr = np.concatenate([rng.normal(58.0, 1.5, n_old), rng.normal(49.0, 1.2, n_recent)])
    sleep_stress = np.concatenate([rng.normal(30.0, 2.5, n_old), rng.normal(17.0, 2.0, n_recent)])
    in_bed_h = np.concatenate([rng.normal(6.6, 0.3, n_old), rng.normal(7.9, 0.35, n_recent)])
    score = np.concatenate([rng.normal(68.0, 4.0, n_old), rng.normal(83.0, 4.0, n_recent)])
    bed_h18 = np.full(n, 4.5)
    resp_avg = np.full(n, 14.0)
    sleep_avg_hr = rhr + 3.0

    # Make the final night clearly off on HRV and RHR, normal on sleep_stress and in_bed_h.
    hrv[-1] = 44.0
    rhr[-1] = 56.0
    sleep_stress[-1] = 17.5
    in_bed_h[-1] = 7.9
    score[-1] = 66.0

    return pd.DataFrame({
        "date": dates,
        "clean_home": np.ones(n, dtype=bool),
        "sleep_present": np.ones(n, dtype=float),
        "away": np.zeros(n, dtype=float),
        "hrv": np.round(hrv, 1),
        "rhr": np.round(rhr, 1),
        "sleep_stress": np.round(sleep_stress, 1),
        "in_bed_h": np.round(in_bed_h, 3),
        "score": np.round(score, 1),
        "bed_h18": bed_h18,
        "resp_avg": resp_avg,
        "sleep_avg_hr": np.round(sleep_avg_hr, 1),
        "ev_tags": [""] * n,
    })


def _extract_today_ranges(hero_html: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in re.finditer(
        r'<span class="vital-lab">([^<]+)</span>.*?<div class="vital-sub">([^<]+)</div>',
        hero_html,
        flags=re.S,
    ):
        lab = html.unescape(m.group(1)).strip()
        sub = html.unescape(m.group(2)).strip()
        rm = re.search(r"\(normal\s+([^)]+)\)", sub)
        assert rm, f"Missing normal range in Today row for {lab}: {sub}"
        out[lab] = rm.group(1).strip()
    return out


def _extract_14d_ranges(week_html: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in re.finditer(
        r'<span class="strip-lab">([^<]+)</span><span class="strip-rng">([^<]+)</span>',
        week_html,
    ):
        lab = html.unescape(m.group(1)).strip()
        rng = html.unescape(m.group(2)).strip()
        assert rng.startswith("usual "), f"Unexpected 14d range prefix for {lab}: {rng}"
        out[lab] = rng.removeprefix("usual ").strip()
    return out


def _extract_30d_ranges(spark_html: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in re.finditer(
        r'<span class="spark-lab">([^<]+)</span>.*?<div class="spark-foot">([^<]+)</div>',
        spark_html,
        flags=re.S,
    ):
        lab = html.unescape(m.group(1)).strip()
        foot = html.unescape(m.group(2)).strip()
        assert foot.startswith("normal "), f"Unexpected 30d range prefix for {lab}: {foot}"
        out[lab] = foot.removeprefix("normal ").strip()
    return out


def test_today_and_sparkline_usual_ranges_match_for_all_vitals():
    df = _make_regime_shift_df()
    _, rec_ctx = recovery.run(df)
    assert "error" not in rec_ctx

    vitals = ("hrv", "rhr", "sleep_stress", "in_bed_h")
    shared = recovery.vital_usual_ranges(df, vitals)
    by_key = {m["key"]: m for m in rec_ctx["today"]["metrics"]}

    for key in vitals:
        med, p10, p90 = shared[key]
        assert p10 is not None and p90 is not None and med is not None
        assert by_key[key]["usual"] == med
        assert by_key[key]["p10"] == p10
        assert by_key[key]["p90"] == p90

    hero_html = report_v3._render_hero_today(df, rec_ctx)
    fallback_hero_html = report_v3._render_hero_today(df, None)
    week_html = report_v3._render_week_and_month(df, [], rec_ctx, None, None)
    spark30_with_ctx = report_v3._render_sparklines(df, rec_ctx)
    spark30_no_ctx = report_v3._render_sparklines(df)

    today_rng = _extract_today_ranges(hero_html)
    fallback_rng = _extract_today_ranges(fallback_hero_html)
    strip14_rng = _extract_14d_ranges(week_html)
    spark30_rng = _extract_30d_ranges(spark30_with_ctx)
    spark30_no_ctx_rng = _extract_30d_ranges(spark30_no_ctx)

    for label in ("Overnight HRV", "Resting HR", "Sleep stress", "Time in bed"):
        assert label in today_rng
        assert fallback_rng[label] == today_rng[label], f"Fallback Today mismatch for {label}"
        assert spark30_rng[label] == today_rng[label], f"30d sparkline mismatch for {label}"
        assert spark30_no_ctx_rng[label] == today_rng[label], f"30d sparkline (no rec_ctx) mismatch for {label}"

    for label in ("Overnight HRV", "Resting HR", "Sleep stress"):
        assert strip14_rng[label] == today_rng[label], (
            f"14-night sparkline ({strip14_rng[label]}) != Today ({today_rng[label]}) for {label}"
        )


def test_signal_verdict_matches_band_and_sparkline_dot():
    df = _make_regime_shift_df()
    _, rec_ctx = recovery.run(df)
    by_key = {m["key"]: m for m in rec_ctx["today"]["metrics"]}

    # Off vitals on the synthetic final night
    assert by_key["hrv"]["status"] == "off"
    assert by_key["rhr"]["status"] == "off"
    # Normal vitals on the synthetic final night
    assert by_key["sleep_stress"]["status"] == "normal"
    assert by_key["in_bed_h"]["status"] == "normal"

    # Boundary values (val == p10 or val == p90) are inside the normal band (not off/better)
    assert recovery.vital_status(50.0, 50.0, 70.0, True) == "normal"
    assert recovery.vital_status(70.0, 50.0, 70.0, True) == "normal"
    assert recovery.vital_status(49.0, 49.0, 51.0, False) == "normal"
    assert recovery.vital_status(51.0, 49.0, 51.0, False) == "normal"

    # Sparkline dot colors match the Today verdict on the rendered 14-night strip
    week_html = report_v3._render_week_and_month(df, [], rec_ctx, None, None)
    rows = re.findall(r'<div class="strip-row">.*?</div></div>', week_html, flags=re.S)
    row_by_lab = {}
    for r in rows:
        lm = re.search(r'<span class="strip-lab">([^<]+)</span>', r)
        if lm:
            row_by_lab[html.unescape(lm.group(1)).strip()] = r
    assert 'class="svg-bad"' in row_by_lab["Overnight HRV"]
    assert 'class="svg-bad"' in row_by_lab["Resting HR"]
    assert 'class="svg-accent"' in row_by_lab["Sleep stress"]

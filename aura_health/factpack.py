"""Deterministic Markdown fact pack builder for Ask Aura."""
from __future__ import annotations

import calendar
import datetime as dt
import re
from typing import Any

import pandas as pd

from .schema import humanize_column

MAX_RANGE_DAYS = 1096  # ~3 years
MAX_CSV_ROWS = 120

CRUNCH_METRIC_GROUPS: dict[str, tuple[str, ...]] = {
    "sleep": ("score", "in_bed_h", "asleep_h", "deep_min", "rem_min", "awake_min", "bed_clock", "wake_clock"),
    "activities": ("run_miles", "run_avg_hr"),
    "stress": ("sleep_stress", "day_stress_avg"),
    "steps": ("day_steps",),
    "heart": ("hrv", "rhr", "resp_avg"),
    "recovery": ("score", "hrv", "rhr", "bb_change"),
}

CRUNCH_METRIC_LABELS: dict[str, str] = {
    "sleep": "Sleep",
    "activities": "Activities",
    "stress": "Stress",
    "steps": "Steps",
    "heart": "Heart & HRV",
    "recovery": "Recovery",
}

CRUNCH_PRESET_DAYS: dict[str, int] = {
    "24h": 1,
    "7d": 6,
    "30d": 29,
}

SUMMARY_METRICS: tuple[tuple[str, str, int], ...] = (
    ("score", "", 1),
    ("hrv", " ms", 1),
    ("rhr", " bpm", 1),
    ("in_bed_h", " h", 2),
    ("asleep_h", " h", 2),
    ("deep_min", " min", 0),
    ("rem_min", " min", 0),
    ("awake_min", " min", 0),
    ("sleep_stress", "", 1),
    ("resp_avg", " /min", 1),
    ("bb_change", " pts", 0),
    ("day_steps", " steps", 0),
    ("day_stress_avg", "", 1),
    ("run_miles", " mi", 1),
)

CSV_COLUMNS: tuple[str, ...] = (
    "date",
    "dow",
    "score",
    "hrv",
    "rhr",
    "in_bed_h",
    "asleep_h",
    "bed_clock",
    "wake_clock",
    "sleep_stress",
    "day_steps",
    "day_stress_avg",
    "run_miles",
    "run_avg_hr",
    "away",
)


def normalize_crunch_metrics(metrics: list[str] | tuple[str, ...] | None) -> list[str]:
    """Validate and order Crunch data-type keys; None defaults to all 6 groups."""
    if metrics is None:
        return list(CRUNCH_METRIC_GROUPS.keys())
    if not isinstance(metrics, (list, tuple)):
        raise ValueError("metrics must be a list of data type names.")
    seen: list[str] = []
    for raw in metrics:
        k = str(raw or "").strip().lower()
        if k in CRUNCH_METRIC_GROUPS and k not in seen:
            seen.append(k)
    if not seen:
        raise ValueError("Pick at least one data type.")
    return [k for k in CRUNCH_METRIC_GROUPS if k in seen]


def resolve_window(
    df: pd.DataFrame,
    mode: str = "ask",
    question: str = "",
    date_from: str | None = None,
    date_to: str | None = None,
    preset: str | None = None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    if df is None or df.empty:
        raise ValueError("No health data is available yet.")

    max_d = pd.Timestamp(df["date"].max()).normalize()
    min_d = pd.Timestamp(df["date"].min()).normalize()

    if mode == "recent":
        start = max(min_d, max_d - pd.Timedelta(days=6))
        return start, max_d

    if mode == "crunch":
        p = (preset or "7d").strip().lower()
        if p in CRUNCH_PRESET_DAYS:
            start = max(min_d, max_d - pd.Timedelta(days=CRUNCH_PRESET_DAYS[p]))
            return start, max_d
        if p == "custom":
            mode = "range"
        else:
            raise ValueError("preset must be one of: 24h, 7d, 30d, custom.")

    if mode == "range":
        if not date_from or not date_to:
            raise ValueError("Range mode requires both 'from' and 'to' dates (YYYY-MM-DD).")
        try:
            s = pd.Timestamp(dt.date.fromisoformat(date_from))
            e = pd.Timestamp(dt.date.fromisoformat(date_to))
        except ValueError as exc:
            raise ValueError("Dates must be valid YYYY-MM-DD strings.") from exc
        if s > e:
            raise ValueError("'from' date must not be after 'to' date.")
        if (e - s).days > MAX_RANGE_DAYS:
            raise ValueError("Date range cannot exceed 3 years.")
        return max(min_d, s), min(max_d, e)

    # mode == "ask": inspect simple date cues in question
    q = (question or "").lower()
    explicit = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", q)
    if len(explicit) >= 2:
        try:
            s, e = pd.Timestamp(explicit[0]), pd.Timestamp(explicit[1])
            if s <= e and (e - s).days <= MAX_RANGE_DAYS:
                return max(min_d, s), min(max_d, e)
        except Exception:
            pass
    elif len(explicit) == 1:
        try:
            d = pd.Timestamp(explicit[0])
            return max(min_d, d - pd.Timedelta(days=3)), min(max_d, d + pd.Timedelta(days=3))
        except Exception:
            pass

    if "last week" in q or "past week" in q or "7 days" in q:
        return max(min_d, max_d - pd.Timedelta(days=6)), max_d
    if "2 weeks" in q or "two weeks" in q or "14 days" in q:
        return max(min_d, max_d - pd.Timedelta(days=13)), max_d
    if "90 days" in q or "3 months" in q or "three months" in q:
        return max(min_d, max_d - pd.Timedelta(days=89)), max_d
    if "yesterday" in q or "last night" in q:
        return max(min_d, max_d - pd.Timedelta(days=6)), max_d

    # Month name match (most recent occurrence in data)
    for m_idx in range(1, 13):
        m_name = calendar.month_name[m_idx].lower()
        if re.search(rf"\b{m_name}\b", q):
            cand = df[df["date"].dt.month == m_idx]
            if not cand.empty:
                yr = int(cand["date"].dt.year.max())
                last_day = calendar.monthrange(yr, m_idx)[1]
                return max(min_d, pd.Timestamp(yr, m_idx, 1)), min(max_d, pd.Timestamp(yr, m_idx, last_day))

    return max(min_d, max_d - pd.Timedelta(days=29)), max_d


def build_fact_pack(
    df: pd.DataFrame,
    activities: list[dict[str, Any]] | None = None,
    findings: list[dict[str, Any]] | None = None,
    mode: str = "ask",
    question: str = "",
    date_from: str | None = None,
    date_to: str | None = None,
    preset: str | None = None,
    metrics: list[str] | tuple[str, ...] | None = None,
    max_bytes: int = 60_000,
) -> dict[str, Any]:
    """Build a compact Markdown fact pack strictly <= max_bytes with human-readable labels."""
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)

    selected_groups: list[str] | None = None
    allowed_cols: set[str] | None = None
    if mode == "crunch":
        selected_groups = normalize_crunch_metrics(metrics)
        allowed_cols = set()
        for gk in selected_groups:
            allowed_cols.update(CRUNCH_METRIC_GROUPS[gk])

    w_start, w_end = resolve_window(
        work,
        mode=mode,
        question=question,
        date_from=date_from,
        date_to=date_to,
        preset=preset,
    )
    win = work[(work["date"] >= w_start) & (work["date"] <= w_end)].copy()
    max_d = work["date"].max()
    base90 = work[work["date"] >= (max_d - pd.Timedelta(days=89))]

    lines: list[str] = [
        f"# Aura Personal Health Fact Pack ({mode})",
        f"- Requested window: {w_start.strftime('%Y-%m-%d')} to {w_end.strftime('%Y-%m-%d')} ({len(win)} days)",
        f"- Full dataset span: {work['date'].min().strftime('%Y-%m-%d')} to {max_d.strftime('%Y-%m-%d')} ({len(work)} days)",
    ]
    if selected_groups is not None:
        lines.append("- Selected data types: " + ", ".join(CRUNCH_METRIC_LABELS[g] for g in selected_groups))
    lines.extend([
        "",
        "## Metrics Summary (Window vs 90-Day & All-Time Baselines)",
        "| Metric | Window Mean | Window Median | 90-Day Mean | All-Time Mean | Window Days |",
        "| --- | --- | --- | --- | --- | --- |",
    ])

    for col, unit, nd in SUMMARY_METRICS:
        if allowed_cols is not None and col not in allowed_cols:
            continue
        if col not in work.columns:
            continue
        w_vals = pd.to_numeric(win[col], errors="coerce").dropna()
        if w_vals.empty:
            continue
        b90_vals = pd.to_numeric(base90[col], errors="coerce").dropna()
        all_vals = pd.to_numeric(work[col], errors="coerce").dropna()
        label = humanize_column(col)
        lines.append(
            f"| {label} | {w_vals.mean():.{nd}f}{unit} | {w_vals.median():.{nd}f}{unit} | "
            f"{(f'{b90_vals.mean():.{nd}f}{unit}' if not b90_vals.empty else 'n/a')} | "
            f"{(f'{all_vals.mean():.{nd}f}{unit}' if not all_vals.empty else 'n/a')} | {len(w_vals)} |"
        )

    # Best and worst nights in window
    include_nights = selected_groups is None or any(g in selected_groups for g in ("sleep", "heart", "recovery"))
    rank_col = (
        "score"
        if ("score" in win.columns and win["score"].notna().sum() >= 2)
        else ("hrv" if ("hrv" in win.columns and win["hrv"].notna().sum() >= 2) else None)
    )
    if include_nights and rank_col:
        valid_nights = win.dropna(subset=[rank_col])
        if len(valid_nights) >= 2:
            best = valid_nights.sort_values(rank_col, ascending=False).head(3)
            worst = valid_nights.sort_values(rank_col, ascending=True).head(3)
            lines.extend(["", f"## Best & Worst Nights (by {humanize_column(rank_col)})"])
            for tag, sub in (("Best", best), ("Worst", worst)):
                for _, r in sub.iterrows():
                    parts = [f"{r['date'].strftime('%Y-%m-%d')} ({r.get('dow', '')})"]
                    for c in ("score", "hrv", "rhr", "in_bed_h", "bed_clock"):
                        if c in r and pd.notna(r[c]):
                            parts.append(f"{humanize_column(c)}: {r[c]}")
                    lines.append(f"- {tag}: " + " | ".join(parts))

    # Activities in window (or most recent activity in recent mode)
    include_acts = selected_groups is None or ("activities" in selected_groups)
    acts = list(activities or [])
    ws_s, we_s = w_start.strftime("%Y-%m-%d"), w_end.strftime("%Y-%m-%d")
    win_acts = [a for a in acts if ws_s <= str(a.get("date") or "") <= we_s] if include_acts else []
    if mode == "recent" and include_acts and not win_acts and acts:
        win_acts = [sorted(acts, key=lambda a: str(a.get("date") or ""))[-1]]
    if win_acts:
        lines.extend(["", f"## Activities ({len(win_acts)})"])
        for a in sorted(win_acts, key=lambda x: str(x.get("date") or ""), reverse=True)[:25]:
            mi = a.get("miles")
            mn = a.get("min")
            hr = a.get("avg_hr")
            pace = a.get("pace_min_mi")
            bits = [f"{a.get('date')} ({a.get('name') or a.get('type')})"]
            if mi:
                bits.append(f"{float(mi):.1f} mi")
            if mn:
                bits.append(f"{float(mn):.0f} min")
            if pace:
                bits.append(f"pace {float(pace):.2f} min/mi")
            if hr:
                bits.append(f"avg HR {float(hr):.0f} bpm")
            lines.append("- " + ", ".join(bits))

    # Validated personal insights
    if findings:
        lines.extend(["", "## Computed Personal Insights"])
        for f in findings[:12]:
            conf = f.get("confidence", "")
            if conf in ("high", "medium", "lead", "info"):
                lines.append(f"- **{f.get('title')}** [{conf}]: {f.get('text')}")

    # Daily rows CSV with human-readable headers
    avail_csv = [
        c
        for c in CSV_COLUMNS
        if c in win.columns
        and win[c].notna().any()
        and (allowed_cols is None or c in ("date", "dow", "away") or c in allowed_cols)
    ]
    if avail_csv and not win.empty:
        csv_df = win[avail_csv].tail(MAX_CSV_ROWS).copy()
        csv_df["date"] = pd.to_datetime(csv_df["date"]).dt.strftime("%Y-%m-%d")
        csv_df = csv_df.rename(columns={c: humanize_column(c) for c in avail_csv})
        csv_text = csv_df.to_csv(index=False)
        lines.extend(["", "## Daily Rows (Human-Readable CSV)", "```csv", csv_text.strip(), "```"])

    md = "\n".join(lines)
    encoded = md.encode("utf-8")
    if len(encoded) > max_bytes:
        # Trim CSV block cleanly first if needed
        marker = "## Daily Rows (Human-Readable CSV)"
        if marker in md:
            head, _ = md.split(marker, 1)
            budget = max(500, max_bytes - len(head.encode("utf-8")) - 200)
            csv_part = md[len(head) :].encode("utf-8")[:budget].decode("utf-8", errors="ignore")
            md = head + csv_part + "\n```\n(truncated to fit 60 KB cap)\n"
        else:
            md = encoded[:max_bytes].decode("utf-8", errors="ignore")

    out: dict[str, Any] = {
        "markdown": md,
        "window_start": ws_s,
        "window_end": we_s,
        "n_rows": int(len(win)),
        "mode": mode,
    }
    if mode == "crunch":
        out["preset"] = (preset or "7d").strip().lower()
        out["metrics"] = selected_groups or list(CRUNCH_METRIC_GROUPS.keys())
    return out

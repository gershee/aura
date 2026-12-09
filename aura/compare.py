"""Aura — "what changed vs the previous scan" section for FINDINGS (numbers re-derived).

Looks for the most recent previous FINDINGS-*.md in $AURA_HOME/out (excluding today's file),
matches current findings by title with numbers stripped, and puts effect / CI / confidence
side by side. If no previous FINDINGS file exists, returns an empty dict.
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pandas as pd

from . import config
from .findings import Finding

EFF_RE = re.compile(r" is ([+-]\d+(?:\.\d+)?)( ?[a-z%/]+)? versus")
CI_RE = re.compile(r"95% CI ([+-]?\d+(?:\.\d+)?) to ([+-]?\d+(?:\.\d+)?)")
NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
SNAPSHOT_IDS = (
    "reg_rhr",
    "reg_hrv",
    "reg_score",
    "arch_now_vs_base",
    "anom_summary",
    "run_ef_trend",
    "run_hr_reliability",
)


def _key(title: str) -> str:
    return re.sub(r"\s+", " ", NUM_RE.sub("#", title.lower())).strip()


def _find_previous_findings(out_dir: Path | None = None, exclude_stamp: str | None = None) -> Path | None:
    d = out_dir if out_dir is not None else config.OUT
    if not d.is_dir():
        return None
    today_name = f"FINDINGS-{exclude_stamp or dt.date.today().isoformat()}.md"
    cands = sorted(p for p in d.glob("FINDINGS-*.md") if p.name != today_name)
    return cands[-1] if cands else None


def _parse_old(path: Path) -> tuple[dict[str, tuple[str, str]], str]:
    out: dict[str, tuple[str, str]] = {}
    txt = path.read_text(encoding="utf-8") if path.exists() else ""
    for line in txt.splitlines():
        m = re.match(r"- \[(\w+)\] (.+?): (.+)$", line)
        if m:
            out.setdefault(_key(m.group(2)), (m.group(1), m.group(3)))
    data_line = next((l for l in txt.splitlines() if l.startswith("Data:")), "")
    return out, data_line


def _eff(text: str) -> str:
    m, c = EFF_RE.search(text), CI_RE.search(text)
    if not m:
        return ""
    return f"{m.group(1)}{(m.group(2) or '').rstrip()}" + (f" (CI {c.group(1)} to {c.group(2)})" if c else "")


def sections(
    df: pd.DataFrame,
    findings: list[Finding],
    ctx: dict,
    baseline: Path | None = None,
) -> dict[str, list[str]]:
    _ = ctx
    prev_path = baseline if baseline is not None else _find_previous_findings()
    if prev_path is None or not prev_path.exists():
        return {}
    old, old_data = _parse_old(prev_path)
    if not old:
        return {}

    prev_label = prev_path.stem.removeprefix("FINDINGS-") or prev_path.name
    lines: list[str] = []
    rec, clean = int(df["sleep_present"].sum()), int(df["clean_home"].sum())
    lines.append(
        f"Data: {prev_label} scan: {old_data.removeprefix('Data: ').split('. ')[0]}. "
        f"Now: {df['date'].min().date()} to {df['date'].max().date()}, {rec} recorded nights, {clean} clean home nights."
    )
    for f in sorted(findings, key=lambda f: -f.rank):
        k = _key(f.title)
        if k not in old or f.module not in ("lagged", "thresholds", "recipes"):
            continue
        oc, ot = old[k]
        oe, ne = _eff(ot), _eff(f.text)
        try:
            a = float(oe.split(" ")[0].rstrip("abcdefghijklmnopqrstuvwxyz%/"))
            b = float(ne.split(" ")[0].rstrip("abcdefghijklmnopqrstuvwxyz%/"))
            moved = abs(b - a) > 0.25 * max(abs(a), 1e-9)
        except (ValueError, IndexError):
            moved = False
        if f.confidence != oc or moved:
            lines.append(f"{f.title}: {prev_label} [{oc}] {oe or '-'} -> now [{f.confidence}] {ne or '-'}.")
    gone = [old[k] for k in old if k not in {_key(f.title) for f in findings}]
    if gone:
        lines.append(
            f"{len(gone)} previous finding titles have no exact counterpart now (thresholds re-derived): "
            + "; ".join(t[1][:80] for t in gone[:4])
            + ("..." if len(gone) > 4 else "")
        )
    by_id = {f.id: f for f in findings}
    for fid in SNAPSHOT_IDS:
        f = by_id.get(fid)
        if not f:
            continue
        k = _key(f.title)
        if k in old:
            lines.append(f"{f.title} - {prev_label}: {old[k][1][:260]} || Now: {f.text[:260]}")
    lines.append("Findings whose confidence is unchanged and whose effect moved < 25% are not repeated here; see the module sections.")
    return {f"What changed vs the previous scan ({prev_label})": lines}

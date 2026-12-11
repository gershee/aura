"""Verify rendered v2 Aura HTML report metrics, self-containment, and UX cleanliness."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

RAW_CODE_TOKENS = (
    "bed_h18",
    "sleep_stress",
    "hrv_dev",
    "rhr_dev",
    "run_miles_28d",
    "cycling_h_28d",
    "day_stress_avg",
    "illness_like",
    "hr_ok",
)


def strip_visible(html_doc: str) -> str:
    txt = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", html_doc, flags=re.I | re.S)
    txt = re.sub(r"<[^>]+>", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def inspect_report(html_path: Path) -> dict[str, object]:
    raw = html_path.read_text(encoding="utf-8")
    visible = strip_visible(raw)
    bad_tokens = [tok for tok in RAW_CODE_TOKENS if re.search(rf"\b{re.escape(tok)}\b", visible)]
    bad_literals = [lit for lit in ("NaN", "None", "NaT", "undefined") if re.search(rf"\b{lit}\b", visible)]
    has_http = ("http://" in raw) or ("https://" in raw)
    return {
        "path": str(html_path),
        "bytes": len(raw.encode("utf-8")),
        "has_external_url": has_http,
        "has_today": 'id="today"' in raw,
        "has_insights": 'id="insights"' in raw,
        "has_universe": 'id="universe-root"' in raw or 'id="globe-canvas"' in raw,
        "deep_cards": len(re.findall(r'class="[^"]*\binsight-card\b', raw)),
        "bad_tokens": bad_tokens,
        "bad_literals": bad_literals,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check Aura HTML report UX invariants")
    ap.add_argument("html_path", type=Path, help="Path to generated Aura HTML report")
    ap.add_argument("--metrics-only", action="store_true", help="Print JSON-like metrics and exit 0 on clean pass")
    args = ap.parse_args(argv)

    metrics = inspect_report(args.html_path)
    for k, v in metrics.items():
        print(f"{k}: {v}")

    ok = (
        not metrics["has_external_url"]
        and metrics["has_today"]
        and metrics["has_insights"]
        and not metrics["bad_tokens"]
        and not metrics["bad_literals"]
    )
    if not ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

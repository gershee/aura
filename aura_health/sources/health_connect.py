"""Android Health Connect / Google Fit export adapter (CSV & Takeout ZIP)."""
from __future__ import annotations

import csv
import datetime as dt
import gzip
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import ensure_private_dir
from . import SourceAdapter, SourceResult

MI_METERS = 1609.344

# Canonical CSV columns + friendly aliases (including Google Takeout Fit Daily activity metrics.csv)
COLUMN_ALIASES: dict[str, str] = {
    "date": "date",
    "day": "date",
    "asleep_h": "asleep_h",
    "sleep_hours": "asleep_h",
    "in_bed_h": "in_bed_h",
    "deep_min": "deep_min",
    "rem_min": "rem_min",
    "light_min": "light_min",
    "awake_min": "awake_min",
    "sleep_score": "score",
    "score": "score",
    "bedtime": "bed_clock",
    "bed_clock": "bed_clock",
    "waketime": "wake_clock",
    "wake_clock": "wake_clock",
    "hrv_ms": "hrv",
    "hrv": "hrv",
    "rhr_bpm": "rhr",
    "rhr": "rhr",
    "resting heart rate (bpm)": "rhr",
    "resting heart rate": "rhr",
    "resp_rate": "resp_avg",
    "resp_avg": "resp_avg",
    "spo2_pct": "spo2_avg",
    "spo2_avg": "spo2_avg",
    "steps": "day_steps",
    "day_steps": "day_steps",
    "step count": "day_steps",
    "run_miles": "run_miles",
    "run_min": "run_min",
    "run_avg_hr": "run_avg_hr",
    "active_kcal": "day_active_kcal",
    "day_active_kcal": "day_active_kcal",
    "calories (kcal)": "day_active_kcal",
    "stress_avg": "day_stress_avg",
    "day_stress_avg": "day_stress_avg",
}


def _float_or_none(v: Any) -> float | None:
    if v is None:
        return None
    s = str(v).strip()
    if not s or s.lower() in ("nan", "none", "null", "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _clock_to_h18(clock_str: str | None) -> float | None:
    if not clock_str:
        return None
    s = str(clock_str).strip()
    parts = s.split(":")
    if len(parts) < 2:
        return None
    try:
        hh = int(parts[0]) % 24
        mm = int(parts[1]) % 60
    except ValueError:
        return None
    return round(((hh + mm / 60.0) - 18.0) % 24.0, 3)


def _clock_to_h(clock_str: str | None) -> float | None:
    if not clock_str:
        return None
    parts = str(clock_str).strip().split(":")
    if len(parts) < 2:
        return None
    try:
        hh = int(parts[0]) % 24
        mm = int(parts[1]) % 60
    except ValueError:
        return None
    return round(hh + mm / 60.0, 3)


def parse_csv_text(text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV file has no header row.")

    col_map: dict[str, str] = {}
    raw_fields = [f.strip() for f in reader.fieldnames]
    for orig in raw_fields:
        low = orig.lower().strip()
        if low in COLUMN_ALIASES:
            col_map[orig] = COLUMN_ALIASES[low]

    # Detect Google Fit duration in ms / min or Running duration (ms)
    fit_sleep_ms_col = next((f for f in raw_fields if f.lower() == "sleep duration (ms)"), None)
    fit_sleep_min_col = next((f for f in raw_fields if f.lower() == "sleep duration (min)"), None)
    fit_dist_m_col = next((f for f in raw_fields if f.lower() == "distance (m)"), None)
    fit_run_ms_col = next((f for f in raw_fields if f.lower() == "running duration (ms)"), None)
    fit_bike_ms_col = next((f for f in raw_fields if f.lower() == "cycling duration (ms)"), None)

    if "date" not in col_map.values():
        raise ValueError(
            "CSV must contain a 'date' (or 'Date') column in YYYY-MM-DD format. See docs/sources.md for schema."
        )

    daily_rows: list[dict[str, Any]] = []
    activities: list[dict[str, Any]] = []

    for raw_row in reader:
        row: dict[str, Any] = {}
        for orig, canon in col_map.items():
            val = raw_row.get(orig)
            if canon == "date":
                s = (val or "").strip()[:10]
                if s:
                    row["date"] = s
            elif canon in ("bed_clock", "wake_clock"):
                if val and val.strip():
                    row[canon] = val.strip()[:5]
            else:
                num = _float_or_none(val)
                if num is not None:
                    row[canon] = num

        if not row.get("date"):
            continue

        if fit_sleep_ms_col and "asleep_h" not in row:
            ms = _float_or_none(raw_row.get(fit_sleep_ms_col))
            if ms and ms > 0:
                row["asleep_h"] = round(ms / 3.6e6, 3)
        if fit_sleep_min_col and "asleep_h" not in row:
            mn = _float_or_none(raw_row.get(fit_sleep_min_col))
            if mn and mn > 0:
                row["asleep_h"] = round(mn / 60.0, 3)

        if fit_run_ms_col and "run_min" not in row:
            ms = _float_or_none(raw_row.get(fit_run_ms_col))
            if ms and ms > 0:
                row["run_min"] = round(ms / 60000.0, 1)
                row["run_n"] = 1
                if fit_dist_m_col and "run_miles" not in row:
                    dm = _float_or_none(raw_row.get(fit_dist_m_col))
                    if dm and dm > 0:
                        row["run_miles"] = round(dm / MI_METERS, 3)
        if fit_bike_ms_col and "cycling_min" not in row:
            ms = _float_or_none(raw_row.get(fit_bike_ms_col))
            if ms and ms > 0:
                row["cycling_min"] = round(ms / 60000.0, 1)

        if "in_bed_h" not in row and "asleep_h" in row:
            row["in_bed_h"] = round(row["asleep_h"] + (row.get("awake_min", 0.0) / 60.0), 3)
        if any(k in row for k in ("asleep_h", "in_bed_h", "score")):
            row["sleep_present"] = 1.0
        if "bed_clock" in row:
            row["bed_h18"] = _clock_to_h18(row["bed_clock"])
        if "wake_clock" in row:
            row["wake_h"] = _clock_to_h(row["wake_clock"])
        if row.get("asleep_h"):
            asleep_m = row["asleep_h"] * 60.0
            if "rem_min" in row and "rem_pct" not in row:
                row["rem_pct"] = round(100.0 * row["rem_min"] / asleep_m, 1)
            if "deep_min" in row and "deep_pct" not in row:
                row["deep_pct"] = round(100.0 * row["deep_min"] / asleep_m, 1)

        if row.get("run_miles", 0) > 0 or row.get("run_min", 0) > 0:
            row.setdefault("run_n", 1)
            row.setdefault("n_activities", 1)
            miles = row.get("run_miles", 0.0)
            rmin = row.get("run_min", 0.0)
            if miles > 0.25 and rmin > 0:
                row.setdefault("run_pace_min_mi", round(rmin / miles, 2))
            activities.append({
                "id": f"hc_{row['date']}",
                "source": "health_connect",
                "date": row["date"],
                "start": f"{row['date']}T08:00:00",
                "type": "running",
                "is_run": True,
                "miles": round(miles, 3),
                "min": round(rmin, 1),
                "avg_hr": row.get("run_avg_hr"),
                "max_hr": None,
                "elev_m": None,
                "pace_min_mi": row.get("run_pace_min_mi"),
                "load": None,
                "name": "Run (Health Connect import)",
            })

        daily_rows.append(row)

    return daily_rows, activities


def parse_export(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Health Connect / Google Fit export not found: {path}")

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as zf:
            names = [n for n in zf.namelist() if not n.startswith("__MACOSX")]
            csv_candidates = [
                n for n in names
                if n.lower().endswith(".csv") and ("daily" in n.lower() or "aura" in n.lower() or len(names) == 1)
            ]
            if not csv_candidates:
                csv_candidates = [n for n in names if n.lower().endswith(".csv")]
            if csv_candidates:
                merged_daily: dict[str, dict[str, Any]] = {}
                all_acts: list[dict[str, Any]] = []
                for name in csv_candidates:
                    text = zf.read(name).decode("utf-8-sig", errors="replace")
                    try:
                        rows, acts = parse_csv_text(text)
                    except ValueError:
                        continue
                    for r in rows:
                        merged_daily.setdefault(r["date"], {}).update(r)
                    all_acts.extend(acts)
                if merged_daily:
                    return {"daily": [merged_daily[k] for k in sorted(merged_daily)], "activities": all_acts}

            if any(n.lower().endswith(".db") for n in names):
                raise ValueError(
                    "This ZIP contains an encrypted/binary Health Connect SQLite (.db) backup rather than CSV files. "
                    "Health Connect has no cloud API; please export to the documented CSV format (e.g. via a Health Connect "
                    "CSV exporter or Google Takeout Fit 'Daily activity metrics.csv'). See docs/sources.md."
                )
            raise ValueError(f"No recognized CSV files found inside {path}. See docs/sources.md for the CSV schema.")

    if path.suffix.lower() == ".db":
        raise ValueError(
            "Binary Health Connect .db backups are not directly supported. Export to CSV using the documented schema "
            "in docs/sources.md."
        )

    text = path.read_text(encoding="utf-8-sig")
    rows, acts = parse_csv_text(text)
    return {"daily": rows, "activities": acts}


class HealthConnectAdapter(SourceAdapter):
    name = "health_connect"
    display_name = "Android Health Connect / Google Fit"
    provides = ("sleep", "hrv", "rhr", "steps", "activities")
    limitations = (
        "Android Health Connect has no cloud API; Aura imports a documented CSV export or Google Takeout Fit ZIP. "
        "Metrics depend on what your exporter includes."
    )

    def pull(
        self,
        raw_root: Path,
        since: dt.date | None = None,
        until: dt.date | None = None,
        export_path: str | Path | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if not export_path:
            raise ValueError("Health Connect import requires a CSV or ZIP export path.")
        src = Path(export_path).expanduser()
        parsed = parse_export(src)

        out_dir = ensure_private_dir(raw_root / "health_connect")
        cache_file = out_dir / "parsed.json.gz"
        payload = {
            "source_file": src.name,
            "imported_at": dt.datetime.now().isoformat(timespec="seconds"),
            "daily": parsed["daily"],
            "activities": parsed["activities"],
        }
        with gzip.open(cache_file, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh)
        try:
            os.chmod(cache_file, 0o600)
        except OSError:
            pass
        return {"source": self.name, "days": len(parsed["daily"]), "activities": len(parsed["activities"])}

    def normalize(self, raw_root: Path, home_tz_offset: float | None = None) -> SourceResult:
        cache_file = raw_root / "health_connect" / "parsed.json.gz"
        if not cache_file.exists():
            return SourceResult(source=self.name, daily=pd.DataFrame(), notes=["No Health Connect CSV/ZIP imported yet."])
        with gzip.open(cache_file, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        df = pd.DataFrame(payload.get("daily") or [])
        acts = payload.get("activities") or []
        return SourceResult(source=self.name, daily=df, activities=acts, notes=[self.limitations])

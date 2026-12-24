"""Apple Health export adapter (streaming iterparse on export.zip or export.xml)."""
from __future__ import annotations

import datetime as dt
import gzip
import json
import os
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import IO, Any

import pandas as pd

from ..config import ensure_private_dir
from ..geo import MI_METERS, encode_polyline, haversine_m, rdp_simplify
from . import SourceAdapter, SourceResult

SLEEP_TYPE = "HKCategoryTypeIdentifierSleepAnalysis"
HRV_TYPE = "HKQuantityTypeIdentifierHeartRateVariabilitySDNN"
RHR_TYPE = "HKQuantityTypeIdentifierRestingHeartRate"
RESP_TYPE = "HKQuantityTypeIdentifierRespiratoryRate"
SPO2_TYPE = "HKQuantityTypeIdentifierOxygenSaturation"
STEPS_TYPE = "HKQuantityTypeIdentifierStepCount"

_QUANTITY_TYPES = frozenset({HRV_TYPE, RHR_TYPE, RESP_TYPE, SPO2_TYPE, STEPS_TYPE})

ASLEEP_VALUES = frozenset({
    "HKCategoryValueSleepAnalysisAsleep",
    "HKCategoryValueSleepAnalysisAsleepUnspecified",
    "HKCategoryValueSleepAnalysisAsleepCore",
    "HKCategoryValueSleepAnalysisAsleepDeep",
    "HKCategoryValueSleepAnalysisAsleepREM",
})


def _parse_apple_dt(val: str | None) -> dt.datetime | None:
    if not val:
        return None
    # Format: "2026-11-05 23:14:00 -0500"
    for fmt in ("%Y-%m-%d %H:%M:%S %z", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(val.strip(), fmt)
        except ValueError:
            continue
    return None


def _merge_intervals(intervals: list[tuple[dt.datetime, dt.datetime]]) -> list[tuple[dt.datetime, dt.datetime]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda x: x[0])
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def _wake_day_key(ts: dt.datetime) -> str:
    """Assign sleep timestamps to wake date using a 12:00 noon cutover."""
    # Anything at/after 12:00 noon belongs to the night waking up the NEXT calendar date.
    local = ts.replace(tzinfo=None)
    if local.hour >= 12:
        return (local.date() + dt.timedelta(days=1)).isoformat()
    return local.date().isoformat()


def _parse_gpx_dt(val: str | None) -> dt.datetime | None:
    if not val:
        return None
    s = val.strip()
    try:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_gpx_route(source: bytes | IO[bytes]) -> list[tuple[float, float, dt.datetime | None]]:
    """Parse a GPX file/stream into a list of (lat, lon, timestamp) tuples."""
    raw = source if isinstance(source, (bytes, bytearray)) else source.read()
    if not raw:
        return []
    pts: list[tuple[float, float, dt.datetime | None]] = []
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return []
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag != "trkpt":
            continue
        try:
            lat = float(elem.attrib["lat"])
            lon = float(elem.attrib["lon"])
        except (KeyError, ValueError):
            continue
        t_val: dt.datetime | None = None
        for child in elem:
            if child.tag.rsplit("}", 1)[-1] == "time" and child.text:
                t_val = _parse_gpx_dt(child.text)
                break
        pts.append((lat, lon, t_val))
    return pts


def _attach_gpx_routes(
    activities: list[dict[str, Any]],
    workout_routes: list[dict[str, Any]],
    gpx_by_name: dict[str, list[tuple[float, float, dt.datetime | None]]],
) -> None:
    """Match parsed GPX tracks to Apple Health workouts via WorkoutRoute FileReference or timestamp."""
    if not activities or not gpx_by_name:
        return

    # Build start-time -> file_ref lookup from <WorkoutRoute> elements
    ref_by_start: list[tuple[dt.datetime, str]] = []
    for wr in workout_routes:
        sdt = _parse_apple_dt(wr.get("start"))
        fref = str(wr.get("file_ref") or "").strip()
        if sdt and fref:
            ref_by_start.append((sdt.replace(tzinfo=None), Path(fref).name.lower()))

    gpx_start_index: list[tuple[str, dt.datetime | None, list[tuple[float, float, dt.datetime | None]]]] = []
    for fname, pts in gpx_by_name.items():
        if len(pts) < 2:
            continue
        first_t = next((p[2] for p in pts if p[2] is not None), None)
        gpx_start_index.append((fname, first_t, pts))

    for act in activities:
        try:
            act_dt = dt.datetime.fromisoformat(str(act["start"])[:19])
        except ValueError:
            continue

        matched_pts: list[tuple[float, float, dt.datetime | None]] | None = None
        # 1) Match via WorkoutRoute FileReference
        for wr_dt, wr_name in ref_by_start:
            if abs((act_dt - wr_dt).total_seconds()) <= 300 and wr_name in gpx_by_name:
                matched_pts = gpx_by_name[wr_name]
                break

        # 2) Fallback: match by first GPX timestamp (UTC or local)
        if matched_pts is None:
            best_diff = 360.0
            for _fname, first_t, pts in gpx_start_index:
                if first_t is None:
                    continue
                t_naive = first_t.replace(tzinfo=None)
                diff = abs((act_dt - t_naive).total_seconds())
                # Also allow timezone-offset matches up to +-12h if exact minute/second aligns? No, keep within +-12h modulo hour?
                # Prefer direct timestamp match or exact UTC-offset match (diff within 14h and (diff % 3600) <= 300)
                if diff <= best_diff:
                    best_diff = diff
                    matched_pts = pts
            if matched_pts is None:
                for _fname, first_t, pts in gpx_start_index:
                    if first_t is None:
                        continue
                    diff_s = abs((act_dt - first_t.replace(tzinfo=None)).total_seconds())
                    if diff_s <= 14 * 3600 and min(diff_s % 3600, 3600 - (diff_s % 3600)) <= 120:
                        matched_pts = pts
                        break

        if not matched_pts or len(matched_pts) < 2:
            continue

        coords = [(p[0], p[1]) for p in matched_pts]
        simp = rdp_simplify(coords, eps_m=10.0)
        if len(simp) >= 2:
            act["polyline"] = encode_polyline(simp, 5)
            act["start_latlng"] = [round(coords[0][0], 5), round(coords[0][1], 5)]
        if act.get("is_run") and float(act.get("miles") or 0.0) >= 6.0:
            step = max(1, len(coords) // 450)
            cum_m = 0.0
            tr: list[list[Any]] = []
            avg_hr = act.get("avg_hr")
            for idx in range(0, len(coords), step):
                la, ln = coords[idx]
                if idx > 0:
                    prev_idx = max(0, idx - step)
                    cum_m += haversine_m(coords[prev_idx][0], coords[prev_idx][1], la, ln)
                tr.append([round(la, 5), round(ln, 5), avg_hr, round(cum_m / MI_METERS, 3)])
            if len(tr) >= 2:
                act["track_stream"] = tr


def parse_export_stream(stream: IO[bytes]) -> dict[str, Any]:
    """Stream-parse Apple Health export.xml into compact daily & activity dictionaries."""
    sleep_buckets: dict[str, dict[str, Any]] = {}
    hrv_by_day: dict[str, list[float]] = {}
    rhr_by_day: dict[str, list[float]] = {}
    resp_by_day: dict[str, list[float]] = {}
    spo2_by_day: dict[str, list[float]] = {}
    steps_by_day_src: dict[str, dict[str, float]] = {}
    activities: list[dict[str, Any]] = []
    workout_routes: list[dict[str, Any]] = []

    root: ET.Element | None = None
    depth = 0
    context = ET.iterparse(stream, events=("start", "end"))
    for event, elem in context:
        if event == "start":
            if root is None:
                root = elem
            depth += 1
            continue
        depth -= 1
        tag = elem.tag
        if tag == "Record":
            rtype = elem.attrib.get("type", "")
            if rtype == SLEEP_TYPE:
                start_dt = _parse_apple_dt(elem.attrib.get("startDate"))
                end_dt = _parse_apple_dt(elem.attrib.get("endDate"))
                if start_dt and end_dt and end_dt > start_dt:
                    val = elem.attrib.get("value", "")
                    src = elem.attrib.get("sourceName", "")
                    wday = _wake_day_key(end_dt)
                    b = sleep_buckets.setdefault(wday, {
                        "in_bed": [],
                        "asleep": [],
                        "by_source": {},
                        "tz_off": None,
                    })
                    if start_dt.utcoffset() is not None and b["tz_off"] is None:
                        b["tz_off"] = round(start_dt.utcoffset().total_seconds() / 3600.0, 2)
                    mins = (end_dt - start_dt).total_seconds() / 60.0
                    if val == "HKCategoryValueSleepAnalysisInBed":
                        b["in_bed"].append((start_dt, end_dt))
                    elif val == "HKCategoryValueSleepAnalysisAwake":
                        src_b = b["by_source"].setdefault(
                            src, {"deep_min": 0.0, "rem_min": 0.0, "core_min": 0.0, "awake_min": 0.0}
                        )
                        src_b["awake_min"] += mins
                        b["in_bed"].append((start_dt, end_dt))
                    elif val in ASLEEP_VALUES:
                        b["asleep"].append((start_dt, end_dt))
                        b["in_bed"].append((start_dt, end_dt))
                        if val.endswith("Deep") or val.endswith("REM") or val.endswith("Core"):
                            src_b = b["by_source"].setdefault(
                                src, {"deep_min": 0.0, "rem_min": 0.0, "core_min": 0.0, "awake_min": 0.0}
                            )
                            if val.endswith("Deep"):
                                src_b["deep_min"] += mins
                            elif val.endswith("REM"):
                                src_b["rem_min"] += mins
                            elif val.endswith("Core"):
                                src_b["core_min"] += mins

            elif rtype in _QUANTITY_TYPES:
                start_dt = _parse_apple_dt(elem.attrib.get("startDate"))
                if start_dt is not None:
                    day = start_dt.date().isoformat()
                    try:
                        num_val = float(elem.attrib.get("value", ""))
                    except (TypeError, ValueError):
                        num_val = None
                    if num_val is not None:
                        if rtype == HRV_TYPE:
                            # Assign overnight HRV (before noon) to that wake date
                            hrv_by_day.setdefault(day, []).append(num_val)
                        elif rtype == RHR_TYPE:
                            rhr_by_day.setdefault(day, []).append(num_val)
                        elif rtype == RESP_TYPE:
                            resp_by_day.setdefault(day, []).append(num_val)
                        elif rtype == SPO2_TYPE:
                            pct = num_val * 100.0 if num_val <= 1.0 else num_val
                            spo2_by_day.setdefault(day, []).append(pct)
                        elif rtype == STEPS_TYPE:
                            src = elem.attrib.get("sourceName", "")
                            day_srcs = steps_by_day_src.setdefault(day, {})
                            day_srcs[src] = day_srcs.get(src, 0.0) + num_val
            elem.clear()

        elif tag == "WorkoutRoute":
            fref = ""
            for child in elem:
                if child.tag.rsplit("}", 1)[-1] == "FileReference":
                    fref = child.attrib.get("path", "") or fref
            workout_routes.append({
                "start": elem.attrib.get("startDate", ""),
                "end": elem.attrib.get("endDate", ""),
                "file_ref": fref,
            })
            elem.clear()

        elif tag == "Workout":
            wtype = elem.attrib.get("workoutActivityType", "HKWorkoutActivityTypeOther")
            short_type = wtype.replace("HKWorkoutActivityType", "")
            start_dt = _parse_apple_dt(elem.attrib.get("startDate"))
            if start_dt:
                try:
                    dur_min = float(elem.attrib.get("duration") or 0.0)
                except ValueError:
                    dur_min = 0.0
                dur_unit = (elem.attrib.get("durationUnit") or "min").lower()
                if dur_unit.startswith("s"):
                    dur_min /= 60.0
                elif dur_unit.startswith("h"):
                    dur_min *= 60.0

                dist_mi = 0.0
                try:
                    dist_raw = float(elem.attrib.get("totalDistance") or 0.0)
                    d_unit = (elem.attrib.get("totalDistanceUnit") or "mi").lower()
                    if d_unit == "km":
                        dist_mi = dist_raw * 0.621371
                    elif d_unit == "m":
                        dist_mi = dist_raw / MI_METERS
                    else:
                        dist_mi = dist_raw
                except ValueError:
                    dist_mi = 0.0

                avg_hr = None
                max_hr = None
                for st in elem.findall("WorkoutStatistics"):
                    stype = st.attrib.get("type", "")
                    if "HeartRate" in stype:
                        try:
                            avg_hr = float(st.attrib["average"]) if st.attrib.get("average") else avg_hr
                            max_hr = float(st.attrib["maximum"]) if st.attrib.get("maximum") else max_hr
                        except ValueError:
                            pass
                    elif "Distance" in stype and dist_mi == 0.0 and st.attrib.get("sum"):
                        try:
                            sval = float(st.attrib["sum"])
                            u = (st.attrib.get("unit") or "mi").lower()
                            dist_mi = sval * 0.621371 if u == "km" else (sval / MI_METERS if u == "m" else sval)
                        except ValueError:
                            pass

                is_run = "running" in short_type.lower()
                activities.append({
                    "id": f"ah_{start_dt.strftime('%Y%m%dT%H%M%S')}",
                    "source": "apple_health",
                    "date": start_dt.date().isoformat(),
                    "start": start_dt.strftime("%Y-%m-%dT%H:%M:%S"),
                    "type": short_type,
                    "is_run": is_run,
                    "miles": round(dist_mi, 3),
                    "min": round(dur_min, 1),
                    "avg_hr": avg_hr,
                    "max_hr": max_hr,
                    "elev_m": None,
                    "pace_min_mi": round(dur_min / dist_mi, 2) if (is_run and dist_mi > 0.25) else None,
                    "load": round(dur_min * max(0.3, (avg_hr - 60.0) / 100.0), 1) if (avg_hr and dur_min > 0) else None,
                    "name": short_type,
                })
            elem.clear()

        if depth == 1 and root is not None:
            # Clear completed top-level children from root so iterparse does not
            # retain emptied Record elements; depth >= 2 keeps children of any
            # open Workout or WorkoutRoute intact until it closes.
            root.clear()

    # Aggregate daily rows
    per_day_acts: dict[str, dict[str, Any]] = {}
    for a in activities:
        d = a["date"]
        row = per_day_acts.setdefault(d, {
            "n_activities": 0,
            "run_n": 0,
            "run_miles": 0.0,
            "run_min": 0.0,
            "run_load": 0.0,
            "load_total": 0.0,
            "run_hr_x_min": 0.0,
            "run_hr_min_w": 0.0,
            "run_max_hr": None,
            "run_last_end_h": None,
            "cycling_min": 0.0,
            "other_min": 0.0,
        })
        row["n_activities"] += 1
        ld = a.get("load") or 0.0
        row["load_total"] += ld
        start_h = int(a["start"][11:13]) + int(a["start"][14:16]) / 60.0
        end_h = start_h + a["min"] / 60.0
        if a["is_run"]:
            row["run_n"] += 1
            row["run_miles"] += a["miles"]
            row["run_min"] += a["min"]
            row["run_load"] += ld
            if a.get("avg_hr"):
                row["run_hr_x_min"] += a["avg_hr"] * a["min"]
                row["run_hr_min_w"] += a["min"]
            if a.get("max_hr"):
                row["run_max_hr"] = max(a["max_hr"], row["run_max_hr"] or 0.0)
            row["run_last_end_h"] = end_h if row["run_last_end_h"] is None else max(row["run_last_end_h"], end_h)
        elif "cycling" in a["type"].lower():
            row["cycling_min"] += a["min"]
        else:
            row["other_min"] += a["min"]

    for row in per_day_acts.values():
        row["run_avg_hr"] = (row["run_hr_x_min"] / row["run_hr_min_w"]) if row["run_hr_min_w"] else None
        row["run_pace_min_mi"] = (row["run_min"] / row["run_miles"]) if row["run_miles"] > 0.25 else None
        row["run_evening"] = 1.0 if (row["run_last_end_h"] is not None and row["run_last_end_h"] >= 18.0) else 0.0
        del row["run_hr_x_min"], row["run_hr_min_w"], row["run_last_end_h"]

    all_days = sorted(
        set(sleep_buckets) | set(hrv_by_day) | set(rhr_by_day) | set(resp_by_day) | set(spo2_by_day) | set(steps_by_day_src) | set(per_day_acts)
    )
    daily_rows: list[dict[str, Any]] = []
    for day in all_days:
        row: dict[str, Any] = {"date": day}
        sb = sleep_buckets.get(day)
        if sb:
            merged_bed = _merge_intervals(sb["in_bed"])
            merged_asleep = _merge_intervals(sb["asleep"])
            in_bed_h = sum((e - s).total_seconds() for s, e in merged_bed) / 3600.0
            asleep_h = sum((e - s).total_seconds() for s, e in merged_asleep) / 3600.0
            span = merged_asleep or merged_bed
            bed_dt = span[0][0].replace(tzinfo=None) if span else None
            wake_dt = span[-1][1].replace(tzinfo=None) if span else None
            if asleep_h > 0 or in_bed_h > 0:
                row["sleep_present"] = 1.0
                row["in_bed_h"] = round(in_bed_h, 3) if in_bed_h > 0 else None
                row["asleep_h"] = round(asleep_h, 3) if asleep_h > 0 else None
                by_src = sb["by_source"]
                if by_src:
                    chosen = max(
                        by_src.values(),
                        key=lambda s: (s["deep_min"] + s["rem_min"] + s["core_min"], s["awake_min"]),
                    )
                    deep_min = chosen["deep_min"]
                    rem_min = chosen["rem_min"]
                    core_min = chosen["core_min"]
                    awake_min = chosen["awake_min"]
                else:
                    deep_min = rem_min = core_min = awake_min = 0.0
                if deep_min > 0:
                    row["deep_min"] = round(deep_min, 1)
                if rem_min > 0:
                    row["rem_min"] = round(rem_min, 1)
                if core_min > 0:
                    row["light_min"] = round(core_min, 1)
                if awake_min > 0:
                    row["awake_min"] = round(awake_min, 1)
                elif in_bed_h > asleep_h > 0:
                    row["awake_min"] = round((in_bed_h - asleep_h) * 60.0, 1)
                if asleep_h > 0 and rem_min > 0:
                    row["rem_pct"] = round(100.0 * rem_min / (asleep_h * 60.0), 1)
                if asleep_h > 0 and deep_min > 0:
                    row["deep_pct"] = round(100.0 * deep_min / (asleep_h * 60.0), 1)
                if bed_dt and wake_dt:
                    row["bed_clock"] = bed_dt.strftime("%H:%M")
                    row["wake_clock"] = wake_dt.strftime("%H:%M")
                    row["bed_h18"] = round(((bed_dt.hour + bed_dt.minute / 60.0) - 18.0) % 24.0, 3)
                    row["wake_h"] = round(wake_dt.hour + wake_dt.minute / 60.0, 3)
                if sb["tz_off"] is not None:
                    row["tz_offset_h"] = sb["tz_off"]

        if day in hrv_by_day:
            row["hrv"] = round(sum(hrv_by_day[day]) / len(hrv_by_day[day]), 1)
        if day in rhr_by_day:
            row["rhr"] = round(sum(rhr_by_day[day]) / len(rhr_by_day[day]), 1)
        if day in resp_by_day:
            row["resp_avg"] = round(sum(resp_by_day[day]) / len(resp_by_day[day]), 1)
        if day in spo2_by_day:
            row["spo2_avg"] = round(sum(spo2_by_day[day]) / len(spo2_by_day[day]), 1)
        if day in steps_by_day_src:
            # Take the largest single source per day: a slight undercount when
            # devices were worn at different times beats a double count.
            row["day_steps"] = round(max(steps_by_day_src[day].values()), 0)
        if day in per_day_acts:
            row.update(per_day_acts[day])
        daily_rows.append(row)

    return {"daily": daily_rows, "activities": activities, "workout_routes": workout_routes}


def parse_export_file(export_path: Path) -> dict[str, Any]:
    if not export_path.exists():
        raise FileNotFoundError(f"Apple Health export not found: {export_path}")
    if zipfile.is_zipfile(export_path):
        with zipfile.ZipFile(export_path, "r") as zf:
            xml_names = [n for n in zf.namelist() if n.endswith("export.xml") and not n.startswith("__MACOSX")]
            if not xml_names:
                raise ValueError(f"No export.xml found inside {export_path}")
            # Prefer apple_health_export/export.xml if present
            xml_name = sorted(xml_names, key=len)[0]
            with zf.open(xml_name, "r") as fh:
                parsed = parse_export_stream(fh)
            gpx_by_name: dict[str, list[tuple[float, float, dt.datetime | None]]] = {}
            for member in zf.namelist():
                low = member.lower()
                if member.startswith("__MACOSX") or not low.endswith(".gpx"):
                    continue
                if "workout-routes/" in low or low.endswith(".gpx"):
                    with zf.open(member, "r") as gfh:
                        pts = parse_gpx_route(gfh)
                    if len(pts) >= 2:
                        gpx_by_name[Path(member).name.lower()] = pts
            _attach_gpx_routes(parsed["activities"], parsed.get("workout_routes") or [], gpx_by_name)
            return parsed
    with export_path.open("rb") as fh:
        parsed = parse_export_stream(fh)
    routes_dir = export_path.parent / "workout-routes"
    if routes_dir.is_dir():
        gpx_by_name = {}
        for gp in sorted(routes_dir.glob("*.gpx")):
            pts = parse_gpx_route(gp.read_bytes())
            if len(pts) >= 2:
                gpx_by_name[gp.name.lower()] = pts
        _attach_gpx_routes(parsed["activities"], parsed.get("workout_routes") or [], gpx_by_name)
    return parsed


class AppleHealthAdapter(SourceAdapter):
    name = "apple_health"
    display_name = "Apple Health"
    provides = ("sleep", "hrv", "rhr", "respiration", "spo2", "steps", "workouts", "gps_routes")
    limitations = (
        "Manual export from iPhone Health app (export.zip). Apple Health records HRV SDNN rather than "
        "Garmin RMSSD and does not include Garmin sleep scores or Body Battery."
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
            raise ValueError("Apple Health import requires an export.zip or export.xml path.")
        src = Path(export_path).expanduser()
        parsed = parse_export_file(src)

        out_dir = ensure_private_dir(raw_root / "apple_health")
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
        cache_file = raw_root / "apple_health" / "parsed.json.gz"
        if not cache_file.exists():
            return SourceResult(source=self.name, daily=pd.DataFrame(), notes=["No Apple Health export imported yet."])
        with gzip.open(cache_file, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        df = pd.DataFrame(payload.get("daily") or [])
        acts = payload.get("activities") or []
        return SourceResult(source=self.name, daily=df, activities=acts, notes=[self.limitations])

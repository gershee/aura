"""Garmin Connect source adapter (unofficial API via optional garminconnect/garth)."""
from __future__ import annotations

import datetime as dt
import gzip
import itertools
import json
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from ..config import ensure_private_dir
from ..geo import MI_METERS, encode_polyline, rdp_simplify
from . import SourceAdapter, SourceResult
from .apple_health import parse_gpx_route

DAILY_ENDPOINTS: tuple[str, ...] = ("sleep", "stats", "hrv", "readiness")

CANON_SLEEP = {
    "deep": "deepSleepSeconds",
    "light": "lightSleepSeconds",
    "rem": "remSleepSeconds",
    "awake": "awakeSleepSeconds",
}

RUN_TYPES = frozenset({
    "running",
    "trail_running",
    "treadmill_running",
    "track_running",
    "street_running",
    "indoor_running",
    "virtual_run",
    "ultra_run",
})

_GARMIN_MISSING_DEP_MSG = (
    "Garmin support is an optional extra. If you used install.sh, add it with:\n"
    '  uv pip install --python ~/.aura/venv/bin/python "aura-health[garmin] @ git+https://github.com/gershee/aura"\n'
    "or, if you don't have uv:\n"
    '  ~/.aura/venv/bin/pip install "aura-health[garmin] @ git+https://github.com/gershee/aura"\n'
    "From a clone of the repo:\n"
    '  .venv/bin/pip install -e ".[garmin]"'
)

MI_METERS_UNUSED = MI_METERS


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _wall_clock(ms: Any) -> dt.datetime | None:
    if not isinstance(ms, (int, float)):
        return None
    return dt.datetime.fromtimestamp(ms / 1000.0, dt.timezone.utc).replace(tzinfo=None)


def _parse_utc(v: Any) -> dt.datetime | None:
    if v is None:
        return None
    try:
        if isinstance(v, (int, float)):
            return dt.datetime.fromtimestamp(v / 1000.0, dt.timezone.utc)
        s = str(v).strip().replace("Z", "+00:00")
        # Garmin sends e.g. "2026-10-14T03:00:00.0"; Python 3.10's fromisoformat only accepts 3 or 6 fraction digits.
        m = re.match(r"^(.*T\d{2}:\d{2}:\d{2})\.(\d+)(.*)$", s)
        if m:
            s = f"{m.group(1)}.{(m.group(2) + '000000')[:6]}{m.group(3)}"
        t = dt.datetime.fromisoformat(s)
        return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
    except Exception:
        return None


def _raw_file(raw_root: Path, endpoint: str, key: str) -> Path:
    d = ensure_private_dir(raw_root / "garmin" / endpoint)
    return d / f"{key}.json.gz"


def save_raw(raw_root: Path, endpoint: str, key: str, payload: Any) -> Path:
    p = _raw_file(raw_root, endpoint, key)
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, default=str)
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass
    return p


def load_raw(raw_root: Path, endpoint: str, key: str) -> Any:
    p = raw_root / "garmin" / endpoint / f"{key}.json.gz"
    if not p.exists():
        return None
    try:
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            rec = json.load(fh)
    except Exception:
        return None
    if isinstance(rec, dict) and "ok" in rec:
        return rec.get("data") if rec.get("ok") else None
    return rec


def derive_level_mapping(segments: list[dict[str, Any]], dto: dict[str, Any]) -> tuple[dict[float, str], float]:
    totals: dict[float, float] = {}
    for s in segments:
        totals[s["level"]] = totals.get(s["level"], 0.0) + s["sec"]
    targets = {name: float(dto.get(key) or 0) for name, key in CANON_SLEEP.items()}
    levels = list(totals)
    if not levels or not any(targets.values()):
        return {}, float("inf")
    names = list(CANON_SLEEP)
    best_map: dict[float, str] = {}
    best_err = float("inf")
    for chosen in itertools.permutations(names, len(levels)):
        err = sum(abs(totals[lvl] - targets[name]) for lvl, name in zip(levels, chosen))
        err += sum(targets[n] for n in names if n not in chosen)
        if err < best_err:
            best_map = {lvl: name for lvl, name in zip(levels, chosen)}
            best_err = err
    return best_map, best_err


def parse_night_detail(raw: dict[str, Any], tz: dt.tzinfo) -> dict[str, Any] | None:
    """Extract awakenings (>=60s after sleep onset) and SpO2/HR epoch summaries."""
    levels = raw.get("sleepLevels") or []
    if not levels:
        return None
    dto = raw.get("dailySleepDTO") or {}
    segs = []
    for s in levels:
        a, b = _parse_utc(s.get("startGMT")), _parse_utc(s.get("endGMT"))
        if a and b:
            segs.append({
                "start": a.astimezone(tz),
                "end": b.astimezone(tz),
                "level": float(s.get("activityLevel", -1)),
                "sec": max(0.0, (b - a).total_seconds()),
            })
    if not segs:
        return None
    mapping, err = derive_level_mapping(segs, dto)
    declared = sum(float(dto.get(k) or 0) for k in CANON_SLEEP.values())
    ok = err <= max(180.0, 0.05 * max(declared, 1.0))
    onset_i = next((i for i, s in enumerate(segs) if mapping.get(s["level"]) != "awake"), None)
    if onset_i is None:
        return {"mapping_ok": ok, "awakenings": [], "awk_n": 0, "awk_core_min": 0.0, "awk_last90_min": 0.0}
    end = segs[-1]["end"]
    awk, core, last90 = [], 0.0, 0.0
    for s in segs[onset_i:]:
        if mapping.get(s["level"]) == "awake" and s["sec"] >= 60:
            m = s["sec"] / 60.0
            is_last = (end - s["start"]).total_seconds() <= 90 * 60
            awk.append({"clock": s["start"].strftime("%H:%M"), "min": round(m, 1), "last90": is_last})
            if is_last:
                last90 += m
            else:
                core += m
    by_hour: dict[str, float] = {}
    for a in awk:
        if not a["last90"]:
            h = a["clock"][:2]
            by_hour[h] = round(by_hour.get(h, 0.0) + a["min"], 1)

    sp = [(e.get("spo2Reading"), e.get("readingConfidence")) for e in (raw.get("wellnessEpochSPO2DataDTOList") or [])]
    sp_vals = [int(v) for v, _ in sp if isinstance(v, (int, float)) and v > 0]
    below = [v < 90 for v in sp_vals]
    dips, run = 0, 0
    for b in below:
        run = run + 1 if b else 0
        if run == 3:
            dips += 1
    hr = [int(h["value"]) for h in (raw.get("sleepHeartRate") or []) if isinstance(h.get("value"), (int, float))]
    return {
        "mapping_ok": ok,
        "awakenings": awk,
        "awk_n": sum(1 for a in awk if not a["last90"]),
        "awk_core_min": round(core, 1),
        "awk_last90_min": round(last90, 1),
        "awk_by_hour": by_hour,
        "spo2_epochs": len(sp_vals),
        "spo2_below90_pct": round(100 * sum(below) / len(sp_vals), 1) if sp_vals else None,
        "spo2_sustained_dips": dips if sp_vals else None,
        "sleep_hr_min": min(hr) if hr else None,
        "sleep_hr_mean": round(statistics.mean(hr), 1) if hr else None,
    }


def parse_sleep_row(day: str, raw: dict[str, Any] | None) -> dict[str, Any]:
    r: dict[str, Any] = {"date": day}
    if not raw:
        return r
    dto = raw.get("dailySleepDTO") or {}
    if not dto or not dto.get("sleepStartTimestampGMT"):
        return r
    g0, g1 = _num(dto.get("sleepStartTimestampGMT")), _num(dto.get("sleepEndTimestampGMT"))
    l0, l1 = _num(dto.get("sleepStartTimestampLocal")), _num(dto.get("sleepEndTimestampLocal"))
    off = round((l0 - g0) / 3.6e6, 2) if (g0 is not None and l0 is not None) else None
    bed, wake = _wall_clock(l0), _wall_clock(l1)
    asleep = _num(dto.get("sleepTimeSeconds"))
    deep = _num(dto.get(CANON_SLEEP["deep"]))
    light = _num(dto.get(CANON_SLEEP["light"]))
    rem = _num(dto.get(CANON_SLEEP["rem"]))
    awake = _num(dto.get(CANON_SLEEP["awake"]))
    in_bed_h = (g1 - g0) / 3.6e6 if (g0 is not None and g1 is not None) else None
    score = ((dto.get("sleepScores") or {}).get("overall") or {}).get("value")
    r.update({
        "sleep_present": 1.0,
        "score": _num(score),
        "in_bed_h": round(in_bed_h, 3) if in_bed_h else None,
        "asleep_h": round(asleep / 3600.0, 3) if asleep else None,
        "deep_min": deep / 60.0 if deep is not None else None,
        "light_min": light / 60.0 if light is not None else None,
        "rem_min": rem / 60.0 if rem is not None else None,
        "awake_min": awake / 60.0 if awake is not None else None,
        "nap_min": (_num(dto.get("napTimeSeconds")) or 0.0) / 60.0,
        "rem_pct": (100.0 * rem / asleep) if (rem is not None and asleep) else None,
        "deep_pct": (100.0 * deep / asleep) if (deep is not None and asleep) else None,
        "awake_count": _num(dto.get("awakeCount")),
        "sleep_avg_hr": _num(dto.get("avgHeartRate")),
        "sleep_stress": _num(dto.get("avgSleepStress")),
        "resp_avg": _num(dto.get("averageRespirationValue")),
        "spo2_avg": _num(dto.get("averageSpO2Value")),
        "spo2_low": _num(dto.get("lowestSpO2Value")),
        "rhr": _num(raw.get("restingHeartRate")),
        "hrv": _num(raw.get("avgOvernightHrv")),
        "bb_change": _num(raw.get("bodyBatteryChange")),
        "bed_clock": bed.strftime("%H:%M") if bed else None,
        "wake_clock": wake.strftime("%H:%M") if wake else None,
        "bed_h18": round(((bed.hour + bed.minute / 60.0) - 18.0) % 24.0, 3) if bed else None,
        "wake_h": round(wake.hour + wake.minute / 60.0, 3) if wake else None,
        "tz_offset_h": off,
    })
    return r


def parse_hrv_row(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    s = raw.get("hrvSummary") or {}
    val = _num(s.get("lastNightAvg"))
    return {"hrv": val} if val is not None else {}


def parse_stats_row(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    return {
        "day_steps": _num(raw.get("totalSteps")),
        "day_active_kcal": _num(raw.get("activeKilocalories")),
        "day_stress_avg": _num(raw.get("averageStressLevel")),
        "day_bb_high": _num(raw.get("bodyBatteryHighestValue")),
        "day_bb_low": _num(raw.get("bodyBatteryLowestValue")),
        "day_bb_wake": _num(raw.get("bodyBatteryAtWakeTime")),
        "day_rhr": _num(raw.get("restingHeartRate")),
    }


def parse_readiness_row(raw: Any) -> dict[str, Any]:
    if isinstance(raw, list) and raw:
        raw = raw[0]
    if not isinstance(raw, dict):
        return {}
    val = _num(raw.get("score"))
    return {"readiness": val} if val is not None else {}


def parse_activities(raw_index: list[dict[str, Any]] | None) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    per: dict[str, dict[str, Any]] = {}
    acts: list[dict[str, Any]] = []
    for a in raw_index or []:
        start = (a.get("startTimeLocal") or "")[:19]
        if len(start) < 16:
            continue
        d = start[:10]
        typ = (a.get("activityType") or {}).get("typeKey") or "other"
        dur_min = (_num(a.get("duration")) or 0.0) / 60.0
        dist_m = _num(a.get("distance")) or 0.0
        miles = dist_m / MI_METERS
        load = _num(a.get("activityTrainingLoad")) or 0.0
        avg_hr = _num(a.get("averageHR"))
        max_hr = _num(a.get("maxHR"))
        elev_m = _num(a.get("elevationGain")) or 0.0

        row = per.setdefault(d, {
            "n_activities": 0,
            "load_total": 0.0,
            "run_n": 0,
            "run_miles": 0.0,
            "run_min": 0.0,
            "run_load": 0.0,
            "run_hr_x_min": 0.0,
            "run_hr_min_w": 0.0,
            "run_max_hr": None,
            "run_elev_m": 0.0,
            "run_last_end_h": None,
            "cycling_min": 0.0,
            "other_min": 0.0,
        })
        row["n_activities"] += 1
        row["load_total"] += load
        start_h = int(start[11:13]) + int(start[14:16]) / 60.0
        end_h = start_h + dur_min / 60.0

        is_run = typ in RUN_TYPES or "running" in typ
        if is_run:
            row["run_n"] += 1
            row["run_miles"] += miles
            row["run_min"] += dur_min
            row["run_load"] += load
            if avg_hr:
                row["run_hr_x_min"] += avg_hr * dur_min
                row["run_hr_min_w"] += dur_min
            if max_hr:
                row["run_max_hr"] = max(max_hr, row["run_max_hr"] or 0.0)
            row["run_elev_m"] += elev_m
            row["run_last_end_h"] = end_h if row["run_last_end_h"] is None else max(row["run_last_end_h"], end_h)
        elif "cycling" in typ or "biking" in typ:
            row["cycling_min"] += dur_min
        else:
            row["other_min"] += dur_min

        start_la = _num(a.get("startLatitude"))
        start_ln = _num(a.get("startLongitude"))
        start_ll = [round(start_la, 5), round(start_ln, 5)] if (start_la is not None and start_ln is not None and (start_la != 0.0 or start_ln != 0.0)) else None

        act_rec: dict[str, Any] = {
            "id": str(a.get("activityId") or ""),
            "source": "garmin",
            "date": d,
            "start": start,
            "type": typ,
            "is_run": is_run,
            "miles": round(miles, 3),
            "min": round(dur_min, 1),
            "avg_hr": avg_hr,
            "max_hr": max_hr,
            "elev_m": round(elev_m, 1) if elev_m else None,
            "pace_min_mi": round(dur_min / miles, 2) if (is_run and miles > 0.25) else None,
            "load": round(load, 1) if load else None,
            "name": a.get("activityName") or typ.replace("_", " "),
        }
        if start_ll is not None:
            act_rec["start_latlng"] = start_ll
        acts.append(act_rec)

    for row in per.values():
        row["run_avg_hr"] = (row["run_hr_x_min"] / row["run_hr_min_w"]) if row["run_hr_min_w"] else None
        row["run_pace_min_mi"] = (row["run_min"] / row["run_miles"]) if row["run_miles"] > 0.25 else None
        row["run_evening"] = 1.0 if (row["run_last_end_h"] is not None and row["run_last_end_h"] >= 18.0) else 0.0
        del row["run_hr_x_min"], row["run_hr_min_w"], row["run_last_end_h"]
    return per, acts


def _token_client(g: Any) -> tuple[Any, str]:
    """The object that saves tokens, and the file it writes.

    garminconnect 0.2 signs in through garth; 0.3 dropped garth for its own client.
    """
    if hasattr(g, "garth"):
        return g.garth, "oauth1_token.json"
    return g.client, "garmin_tokens.json"


def login_garmin(
    email: str,
    password: str,
    token_dir: Path,
    prompt_mfa: Callable[[], str] | None = None,
) -> Any:
    """Authenticate against Garmin Connect and cache OAuth tokens in token_dir."""
    try:
        from garminconnect import Garmin  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(_GARMIN_MISSING_DEP_MSG) from exc

    ensure_private_dir(token_dir)
    g = Garmin(email=email, password=password, prompt_mfa=prompt_mfa)
    g.login()
    _token_client(g)[0].dump(str(token_dir))
    for p in token_dir.glob("*"):
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass
    return g


def _resume_garmin(token_dir: Path) -> Any:
    try:
        from garminconnect import Garmin  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(_GARMIN_MISSING_DEP_MSG) from exc
    g = Garmin()
    if not (token_dir / _token_client(g)[1]).exists():
        raise RuntimeError("No cached Garmin tokens found. Run 'aura setup' to sign in.")
    g.login(str(token_dir))
    return g


def _call_with_backoff(fn: Callable[..., Any], *args: Any, tries: int = 4, pause: float = 0.15) -> dict[str, Any]:
    last = ""
    for attempt in range(tries):
        try:
            out = fn(*args)
            time.sleep(pause)
            return {"ok": True, "data": out, "fetched": dt.datetime.now().isoformat(timespec="seconds")}
        except Exception as exc:
            last = f"{type(exc).__name__}: {str(exc)[:160]}"
            msg = str(exc).lower()
            wait = 60 * (attempt + 1) if ("429" in msg or "rate" in msg) else 3 * (attempt + 1)
            time.sleep(wait)
    return {"ok": False, "error": last, "fetched": dt.datetime.now().isoformat(timespec="seconds")}


class GarminAdapter(SourceAdapter):
    name = "garmin"
    display_name = "Garmin Connect"
    provides = ("sleep", "hrv", "rhr", "stress", "body_battery", "steps", "activities")
    limitations = (
        "Uses an unofficial community client (garminconnect); Garmin may occasionally require MFA re-login. "
        "Garmin Connect pulls activity summaries and start coordinates only (no automatic GPX/FIT track download; "
        "pair with Strava or Apple Health for full route polylines)."
    )

    def pull(
        self,
        raw_root: Path,
        since: dt.date | None = None,
        until: dt.date | None = None,
        refresh_days: int = 3,
        token_dir: Path | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        tdir = token_dir or (raw_root.parent / "tokens" / "garmin")
        g = _resume_garmin(tdir)
        until = until or dt.date.today()
        since = since or (until - dt.timedelta(days=90))

        fns = {
            "sleep": g.get_sleep_data,
            "stats": g.get_stats,
            "hrv": g.get_hrv_data,
            "readiness": g.get_training_readiness,
        }
        counts = {ep: {"fetched": 0, "cached": 0, "failed": 0} for ep in DAILY_ENDPOINTS}
        day = until
        while day >= since:
            key = day.isoformat()
            fresh = (until - day).days < refresh_days
            for ep in DAILY_ENDPOINTS:
                existing = _raw_file(raw_root, ep, key)
                if existing.exists() and not fresh:
                    counts[ep]["cached"] += 1
                    continue
                rec = _call_with_backoff(fns[ep], key)
                save_raw(raw_root, ep, key, rec)
                counts[ep]["fetched" if rec["ok"] else "failed"] += 1
            day -= dt.timedelta(days=1)

        # Activities index
        prev = load_raw(raw_root, "activities", "index") or []
        index_map: dict[Any, dict[str, Any]] = {a["activityId"]: a for a in prev if isinstance(a, dict) and "activityId" in a}
        rec = _call_with_backoff(g.get_activities_by_date, since.isoformat(), until.isoformat())
        if rec["ok"]:
            for act in rec["data"] or []:
                if isinstance(act, dict) and "activityId" in act:
                    index_map[act["activityId"]] = act
            acts_sorted = sorted(index_map.values(), key=lambda a: a.get("startTimeLocal") or "")
            save_raw(raw_root, "activities", "index", {"ok": True, "data": acts_sorted})
        return {"source": self.name, "daily": counts, "activities": len(index_map)}

    def normalize(self, raw_root: Path, home_tz_offset: float | None = None) -> SourceResult:
        g_dir = raw_root / "garmin"
        sleep_days = sorted(p.name[:-8] for p in (g_dir / "sleep").glob("*.json.gz")) if (g_dir / "sleep").exists() else []
        stats_days = sorted(p.name[:-8] for p in (g_dir / "stats").glob("*.json.gz")) if (g_dir / "stats").exists() else []
        all_days = sorted(set(sleep_days) | set(stats_days))
        raw_acts = load_raw(raw_root, "activities", "index")
        per_day_acts, acts = parse_activities(raw_acts if isinstance(raw_acts, list) else [])

        # Attach optional cached GPX files if user placed them under raw/garmin/gpx/<activityId>.gpx
        gpx_dir = g_dir / "gpx"
        if gpx_dir.is_dir():
            for act in acts:
                gp = gpx_dir / f"{act['id']}.gpx"
                if gp.exists():
                    pts = parse_gpx_route(gp.read_bytes())
                    coords = [(p[0], p[1]) for p in pts]
                    if len(coords) >= 2:
                        simp = rdp_simplify(coords, eps_m=12.0)
                        if len(simp) >= 2:
                            act["polyline"] = encode_polyline(simp, 5)
                            act.setdefault("start_latlng", [round(coords[0][0], 5), round(coords[0][1], 5)])

        all_days = sorted(set(all_days) | set(per_day_acts))
        if not all_days:
            return SourceResult(source=self.name, daily=pd.DataFrame(), activities=acts, notes=["No Garmin raw files found."])

        rows: list[dict[str, Any]] = []
        details: dict[str, dict[str, Any]] = {}
        fallback_tz = dt.timezone(dt.timedelta(hours=home_tz_offset if home_tz_offset is not None else 0.0))

        for key in all_days:
            raw_sleep = load_raw(raw_root, "sleep", key)
            row = parse_sleep_row(key, raw_sleep)
            for k, v in parse_hrv_row(load_raw(raw_root, "hrv", key)).items():
                row.setdefault(k, v)
                if row.get(k) is None:
                    row[k] = v
            row.update({k: v for k, v in parse_stats_row(load_raw(raw_root, "stats", key)).items() if v is not None})
            row.update({k: v for k, v in parse_readiness_row(load_raw(raw_root, "readiness", key)).items() if v is not None})
            if row.get("rhr") is None and row.get("day_rhr") is not None:
                row["rhr"] = row["day_rhr"]
            row.pop("day_rhr", None)
            row.update(per_day_acts.get(key, {}))

            if raw_sleep and row.get("sleep_present"):
                off = row.get("tz_offset_h")
                tz = dt.timezone(dt.timedelta(hours=off)) if off is not None else fallback_tz
                det = parse_night_detail(raw_sleep, tz)
                if det:
                    details[key] = det
                    for dk in ("awk_n", "awk_core_min", "awk_last90_min"):
                        row[dk] = det.get(dk)
            rows.append(row)

        df = pd.DataFrame(rows)
        return SourceResult(source=self.name, daily=df, activities=acts, nights_detail=details)

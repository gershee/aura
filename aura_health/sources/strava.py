"""Strava API source adapter (official OAuth2 API — activities + HR streams only)."""
from __future__ import annotations

import datetime as dt
import gzip
import html
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import ensure_private_dir
from ..credentials import CredentialStore
from ..geo import MI_METERS, decode_polyline, encode_polyline, haversine_m, rdp_simplify
from . import SourceAdapter, SourceResult

STRAVA_AUTH_URL = "https://www.strava.com/oauth/authorize"
STRAVA_TOKEN_URL = "https://www.strava.com/oauth/token"
STRAVA_API_BASE = "https://www.strava.com/api/v3"

RUN_SPORTS = frozenset({"Run", "TrailRun", "VirtualRun", "Treadmill"})
RIDE_SPORTS = frozenset({"Ride", "VirtualRide", "GravelRide", "MountainBikeRide", "EBikeRide"})


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _http_json(url: str, method: str = "GET", headers: dict[str, str] | None = None, form: dict[str, str] | None = None, timeout: float = 30.0) -> Any:
    hdrs = {"Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    data = None
    if form is not None:
        data = urllib.parse.urlencode(form).encode("utf-8")
        hdrs["Content-Type"] = "application/x-www-form-urlencoded"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def exchange_code(client_id: str, client_secret: str, code: str, token_url: str = STRAVA_TOKEN_URL) -> dict[str, Any]:
    return _http_json(
        token_url,
        method="POST",
        form={
            "client_id": client_id,
            "client_secret": client_secret,
            "code": code,
            "grant_type": "authorization_code",
        },
    )


def refresh_access_token(client_id: str, client_secret: str, refresh_token: str, token_url: str = STRAVA_TOKEN_URL) -> dict[str, Any]:
    return _http_json(
        token_url,
        method="POST",
        form={
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        },
    )


def run_local_oauth(
    client_id: str,
    client_secret: str,
    creds: CredentialStore,
    port: int = 8789,
    open_browser: bool = True,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Run a localhost-only OAuth callback on 127.0.0.1 to obtain and store Strava tokens."""
    result: dict[str, Any] = {}
    done = threading.Event()

    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if "error" in qs:
                result["error"] = qs["error"][0]
                body = f"<html><body><h2>Strava authorization declined</h2><p>{html.escape(result['error'])}</p></body></html>"
                self.send_response(400)
            elif "code" in qs:
                result["code"] = qs["code"][0]
                body = "<html><body><h2>Aura connected to Strava</h2><p>You can close this tab and return to your terminal.</p></body></html>"
                self.send_response(200)
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))
            done.set()

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", port), CallbackHandler)
    actual_port = server.server_address[1]
    redirect_uri = f"http://127.0.0.1:{actual_port}/callback"
    auth_url = (
        f"{STRAVA_AUTH_URL}?"
        + urllib.parse.urlencode({
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "approval_prompt": "auto",
            "scope": "read,activity:read_all",
        })
    )

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        print(f"Open this URL to authorize Aura with Strava:\n  {auth_url}", flush=True)
        if open_browser:
            try:
                webbrowser.open(auth_url)
            except Exception:
                pass
        if not done.wait(timeout_s):
            raise TimeoutError("Timed out waiting for Strava OAuth callback.")
    finally:
        server.shutdown()
        server.server_close()

    if "error" in result:
        raise RuntimeError(f"Strava authorization failed: {result['error']}")
    token_data = exchange_code(client_id, client_secret, result["code"])
    creds.set("strava_client_secret", client_secret)
    creds.set("strava_refresh_token", str(token_data["refresh_token"]))
    creds.set("strava_access_token", str(token_data["access_token"]))
    creds.set("strava_expires_at", str(token_data.get("expires_at", 0)))
    return token_data


def _valid_access_token(client_id: str, creds: CredentialStore) -> str:
    access = creds.get("strava_access_token") or ""
    expires = int(float(creds.get("strava_expires_at") or "0"))
    if access and expires > int(time.time()) + 60:
        return access
    refresh = creds.get("strava_refresh_token")
    secret = creds.get("strava_client_secret")
    if not (client_id and secret and refresh):
        raise RuntimeError("Missing Strava credentials. Run 'aura setup' to connect Strava.")
    tok = refresh_access_token(client_id, secret, refresh)
    creds.set("strava_refresh_token", str(tok["refresh_token"]))
    creds.set("strava_access_token", str(tok["access_token"]))
    creds.set("strava_expires_at", str(tok.get("expires_at", 0)))
    return str(tok["access_token"])


def parse_strava_activities(raw_items: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Convert Strava summary activities (+ optional attached stream) into daily aggregates and activity list."""
    per: dict[str, dict[str, Any]] = {}
    acts: list[dict[str, Any]] = []

    for item in raw_items:
        a = item.get("activity", item) if isinstance(item, dict) else None
        if not isinstance(a, dict):
            continue
        start = (a.get("start_date_local") or a.get("start_date") or "")[:19]
        if len(start) < 16:
            continue
        d = start[:10]
        sport = str(a.get("sport_type") or a.get("type") or "Workout")
        dur_s = _num(a.get("moving_time")) or _num(a.get("elapsed_time")) or 0.0
        dur_min = dur_s / 60.0
        dist_m = _num(a.get("distance")) or 0.0
        miles = dist_m / MI_METERS
        avg_hr = _num(a.get("average_heartrate"))
        max_hr = _num(a.get("max_heartrate"))
        elev_m = _num(a.get("total_elevation_gain")) or 0.0
        load = _num(a.get("suffer_score"))
        if load is None and avg_hr and dur_min > 0:
            # Simple HR-weighted load proxy when Strava relative effort is absent
            load = round(dur_min * max(0.3, (avg_hr - 60.0) / 100.0), 1)
        load = load or 0.0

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

        is_run = sport in RUN_SPORTS or "run" in sport.lower()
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
        elif sport in RIDE_SPORTS or "ride" in sport.lower() or "cycl" in sport.lower():
            row["cycling_min"] += dur_min
        else:
            row["other_min"] += dur_min

        streams = item.get("streams") or {} if isinstance(item, dict) else {}
        hr_stream = (streams.get("heartrate") or {}).get("data")
        latlng_stream = (streams.get("latlng") or {}).get("data")
        dist_stream = (streams.get("distance") or {}).get("data")

        poly_str = str((a.get("map") or {}).get("summary_polyline") or (a.get("map") or {}).get("polyline") or "")
        raw_coords: list[tuple[float, float]] = []
        if isinstance(latlng_stream, list) and latlng_stream:
            for pt in latlng_stream:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    la, ln = _num(pt[0]), _num(pt[1])
                    if la is not None and ln is not None:
                        raw_coords.append((la, ln))
            if not poly_str and len(raw_coords) >= 2:
                poly_str = encode_polyline(rdp_simplify(raw_coords, eps_m=12.0), 5)

        start_ll: list[float] | None = None
        raw_start = a.get("start_latlng")
        if isinstance(raw_start, (list, tuple)) and len(raw_start) >= 2:
            sla, sln = _num(raw_start[0]), _num(raw_start[1])
            if sla is not None and sln is not None and (sla != 0.0 or sln != 0.0):
                start_ll = [round(sla, 5), round(sln, 5)]
        if start_ll is None and poly_str:
            dec = decode_polyline(poly_str, 5)
            if dec:
                start_ll = [round(dec[0][0], 5), round(dec[0][1], 5)]

        track_stream: list[list[Any]] | None = None
        if len(raw_coords) >= 2:
            n_pts = len(raw_coords)
            step = max(1, n_pts // 500)
            cum_m = 0.0
            track_stream = []
            for idx in range(0, n_pts, step):
                la, ln = raw_coords[idx]
                if isinstance(dist_stream, list) and idx < len(dist_stream) and _num(dist_stream[idx]) is not None:
                    cum_mi = float(dist_stream[idx]) / MI_METERS
                else:
                    if idx > 0:
                        prev_idx = max(0, idx - step)
                        cum_m += haversine_m(raw_coords[prev_idx][0], raw_coords[prev_idx][1], la, ln)
                    cum_mi = cum_m / MI_METERS
                hr_v = _num(hr_stream[idx]) if (isinstance(hr_stream, list) and idx < len(hr_stream)) else None
                track_stream.append([round(la, 5), round(ln, 5), round(hr_v, 1) if hr_v is not None else None, round(cum_mi, 3)])

        act_rec: dict[str, Any] = {
            "id": str(a.get("id") or ""),
            "source": "strava",
            "date": d,
            "start": start,
            "type": sport,
            "is_run": is_run,
            "miles": round(miles, 3),
            "min": round(dur_min, 1),
            "avg_hr": avg_hr,
            "max_hr": max_hr,
            "elev_m": round(elev_m, 1) if elev_m else None,
            "pace_min_mi": round(dur_min / miles, 2) if (is_run and miles > 0.25) else None,
            "load": round(load, 1) if load else None,
            "name": a.get("name") or sport,
            "has_hr_stream": bool(hr_stream),
        }
        if poly_str:
            act_rec["polyline"] = poly_str
        if start_ll is not None:
            act_rec["start_latlng"] = start_ll
        if track_stream:
            act_rec["track_stream"] = track_stream
        acts.append(act_rec)

    for row in per.values():
        row["run_avg_hr"] = (row["run_hr_x_min"] / row["run_hr_min_w"]) if row["run_hr_min_w"] else None
        row["run_pace_min_mi"] = (row["run_min"] / row["run_miles"]) if row["run_miles"] > 0.25 else None
        row["run_evening"] = 1.0 if (row["run_last_end_h"] is not None and row["run_last_end_h"] >= 18.0) else 0.0
        del row["run_hr_x_min"], row["run_hr_min_w"], row["run_last_end_h"]
    return per, acts


class StravaAdapter(SourceAdapter):
    name = "strava"
    display_name = "Strava API"
    provides = ("activities", "hr_streams", "gps_routes")
    limitations = (
        "Strava provides activities and heart-rate streams only (plus GPS polylines/streams). Sleep, overnight HRV, and resting HR insights "
        "require connecting Garmin Connect or importing Apple Health / Health Connect."
    )

    def pull(
        self,
        raw_root: Path,
        since: dt.date | None = None,
        until: dt.date | None = None,
        client_id: str = "",
        creds: CredentialStore | None = None,
        fetch_streams: bool = True,
        api_base: str = STRAVA_API_BASE,
        **kwargs: Any,
    ) -> dict[str, Any]:
        store = creds or CredentialStore()
        token = _valid_access_token(client_id, store)
        headers = {"Authorization": f"Bearer {token}"}

        until = until or dt.date.today()
        since = since or (until - dt.timedelta(days=180))
        after_epoch = int(dt.datetime.combine(since, dt.time.min, tzinfo=dt.timezone.utc).timestamp())
        before_epoch = int(dt.datetime.combine(until + dt.timedelta(days=1), dt.time.min, tzinfo=dt.timezone.utc).timestamp())

        act_dir = ensure_private_dir(raw_root / "strava" / "activities")
        fetched = 0
        page = 1
        while True:
            qs = urllib.parse.urlencode({"after": after_epoch, "before": before_epoch, "page": page, "per_page": 100})
            batch = _http_json(f"{api_base}/athlete/activities?{qs}", headers=headers)
            if not batch:
                break
            for act in batch:
                aid = act["id"]
                d = (act.get("start_date_local") or act.get("start_date") or "unknown")[:10]
                out_path = act_dir / f"{d}_{aid}.json.gz"
                streams = {}
                if fetch_streams and not out_path.exists():
                    try:
                        streams = _http_json(
                            f"{api_base}/activities/{aid}/streams?keys=time,heartrate,latlng,distance,velocity_smooth,cadence&key_by_type=true",
                            headers=headers,
                        )
                    except Exception:
                        streams = {}
                with gzip.open(out_path, "wt", encoding="utf-8") as fh:
                    json.dump({"activity": act, "streams": streams}, fh)
                try:
                    os.chmod(out_path, 0o600)
                except OSError:
                    pass
                fetched += 1
            if len(batch) < 100:
                break
            page += 1
        return {"source": self.name, "activities_fetched": fetched}

    def normalize(self, raw_root: Path, home_tz_offset: float | None = None) -> SourceResult:
        act_dir = raw_root / "strava" / "activities"
        if not act_dir.exists():
            return SourceResult(source=self.name, daily=pd.DataFrame(), notes=["No Strava cached activities found."])

        raw_items: list[dict[str, Any]] = []
        for p in sorted(act_dir.glob("*.json.gz")):
            try:
                with gzip.open(p, "rt", encoding="utf-8") as fh:
                    data = json.load(fh)
                    if isinstance(data, list):
                        raw_items.extend(data)
                    elif isinstance(data, dict):
                        raw_items.append(data)
            except Exception:
                continue

        if not raw_items:
            return SourceResult(source=self.name, daily=pd.DataFrame(), notes=["Strava cache is empty."])

        per_day, acts = parse_strava_activities(raw_items)
        rows = [{"date": d, **vals} for d, vals in sorted(per_day.items())]
        df = pd.DataFrame(rows)
        return SourceResult(
            source=self.name,
            daily=df,
            activities=acts,
            notes=[self.limitations],
        )

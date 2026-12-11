"""Geographic utilities: polyline codec, RDP simplification, privacy zones, city/country lookup, TopoJSON reader."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

EARTH_RADIUS_M = 6_371_008.8
MI_METERS = 1609.344


def encode_polyline(points: Sequence[tuple[float, float]], precision: int = 5) -> str:
    """Encode a sequence of (lat, lng) pairs into a Google encoded polyline string."""
    if not points:
        return ""
    out: list[str] = []
    plat = 0
    plng = 0
    scale = 10 ** precision
    for lat, lng in points:
        ilat = int(round(float(lat) * scale))
        ilng = int(round(float(lng) * scale))
        for diff in (ilat - plat, ilng - plng):
            v = ~(diff << 1) if diff < 0 else (diff << 1)
            while v >= 0x20:
                out.append(chr((0x20 | (v & 0x1F)) + 63))
                v >>= 5
            out.append(chr(v + 63))
        plat, plng = ilat, ilng
    return "".join(out)


def decode_polyline(encoded: str, precision: int = 5) -> list[tuple[float, float]]:
    """Decode a Google encoded polyline string into a list of (lat, lng) tuples."""
    if not encoded:
        return []
    pts: list[tuple[float, float]] = []
    idx = 0
    n = len(encoded)
    lat = 0
    lng = 0
    scale = float(10 ** precision)
    while idx < n:
        for which in (0, 1):
            shift = 0
            res = 0
            while idx < n:
                b = ord(encoded[idx]) - 63
                idx += 1
                res |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            d = ~(res >> 1) if (res & 1) else (res >> 1)
            if which == 0:
                lat += d
            else:
                lng += d
        pts.append((lat / scale, lng / scale))
    return pts


def haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance in meters between two WGS84 points."""
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lng2 - lng1)
    h = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(max(0.0, h))))


def haversine_km_vec(lat1: float, lng1: float, lats: np.ndarray, lngs: np.ndarray) -> np.ndarray:
    """Vectorized great-circle distance in kilometers from (lat1, lng1) to arrays of coords."""
    p1 = math.radians(lat1)
    p2 = np.radians(lats)
    dp = p2 - p1
    dl = np.radians(lngs) - math.radians(lng1)
    h = np.sin(dp * 0.5) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl * 0.5) ** 2
    return (2.0 * EARTH_RADIUS_M / 1000.0) * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def rdp_simplify(points: Sequence[tuple[float, float]], eps_m: float = 12.0) -> list[tuple[float, float]]:
    """Simplify a (lat, lng) path using iterative Ramer-Douglas-Peucker in local meters."""
    n = len(points)
    if n < 3 or eps_m <= 0:
        return list(points)
    arr = np.asarray(points, dtype=float)
    lat0 = math.radians(float(np.mean(arr[:, 0])))
    xy = np.column_stack((arr[:, 1] * 111320.0 * math.cos(lat0), arr[:, 0] * 110540.0))

    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p = xy[a]
        q = xy[b]
        seg = q - p
        seg_len = float(math.hypot(seg[0], seg[1]))
        sub = xy[a + 1 : b]
        if seg_len == 0.0:
            dists = np.hypot(sub[:, 0] - p[0], sub[:, 1] - p[1])
        else:
            dists = np.abs(seg[0] * (sub[:, 1] - p[1]) - seg[1] * (sub[:, 0] - p[0])) / seg_len
        rel = int(np.argmax(dists))
        if float(dists[rel]) > eps_m:
            mid = a + 1 + rel
            keep[mid] = True
            stack.append((a, mid))
            stack.append((mid, b))
    return [tuple(map(float, points[i])) for i in np.nonzero(keep)[0]]


def trim_polyline_ends(points: Sequence[tuple[float, float]], trim_m: float = 300.0) -> list[tuple[float, float]]:
    """Trim the first and last `trim_m` meters from a polyline, interpolating exact cut points."""
    pts = list(points)
    if len(pts) < 2:
        return []
    if trim_m <= 0:
        return pts

    cum = [0.0]
    for i in range(1, len(pts)):
        d = haversine_m(pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1])
        cum.append(cum[-1] + d)
    total = cum[-1]
    if total <= 2.0 * trim_m + 10.0:
        return []

    start_target = trim_m
    end_target = total - trim_m

    def _interp(target: float) -> tuple[float, float]:
        for i in range(1, len(cum)):
            if cum[i] >= target:
                span = cum[i] - cum[i - 1]
                frac = (target - cum[i - 1]) / span if span > 1e-6 else 0.0
                lat = pts[i - 1][0] + frac * (pts[i][0] - pts[i - 1][0])
                lng = pts[i - 1][1] + frac * (pts[i][1] - pts[i - 1][1])
                return (lat, lng)
        return pts[-1]

    trimmed: list[tuple[float, float]] = [_interp(start_target)]
    for i, c in enumerate(cum):
        if start_target < c < end_target:
            trimmed.append(pts[i])
    trimmed.append(_interp(end_target))
    return trimmed if len(trimmed) >= 2 else []


def greedy_cluster(lats: Any, lngs: Any, radius_km: float) -> tuple[np.ndarray, list[tuple[float, float, int]]]:
    """Leader clustering in descending-density order; returns (labels, [(lat, lng, count), ...])."""
    la = np.asarray(lats, dtype=float)
    ln = np.asarray(lngs, dtype=float)
    n = len(la)
    if n == 0:
        return np.array([], dtype=int), []
    pts = np.column_stack((la, ln))
    counts = np.array([(haversine_km_vec(pts[i, 0], pts[i, 1], pts[:, 0], pts[:, 1]) < radius_km).sum() for i in range(n)])
    order = np.argsort(-counts)
    labels = -np.ones(n, dtype=int)
    centers: list[tuple[float, float, int]] = []
    for i in order:
        if labels[i] >= 0:
            continue
        dists = haversine_km_vec(pts[i, 0], pts[i, 1], pts[:, 0], pts[:, 1])
        mask = (dists < radius_km) & (labels < 0)
        labels[mask] = len(centers)
        centers.append((float(pts[mask, 0].mean()), float(pts[mask, 1].mean()), int(mask.sum())))
    return labels, centers


def detect_home_clusters(
    start_points: Sequence[tuple[float, float]],
    cluster_radius_m: float = 300.0,
    min_starts: int | None = None,
) -> list[tuple[float, float, int]]:
    """Detect frequent start clusters ('home' areas) from activity start coordinates."""
    if len(start_points) < 3:
        return []
    lats = np.array([p[0] for p in start_points], dtype=float)
    lngs = np.array([p[1] for p in start_points], dtype=float)
    _, centers = greedy_cluster(lats, lngs, radius_km=max(0.05, cluster_radius_m / 1000.0))
    if not centers:
        return []
    centers.sort(key=lambda c: -c[2])
    thresh = min_starts if min_starts is not None else max(3, int(round(len(start_points) * 0.15)))
    homes = [c for c in centers if c[2] >= thresh]
    if not homes and centers[0][2] >= 3:
        homes = [centers[0]]
    return homes


def _valid_latlng(val: Any) -> tuple[float, float] | None:
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        try:
            la, ln = float(val[0]), float(val[1])
            if math.isfinite(la) and math.isfinite(ln) and -90.0 <= la <= 90.0 and -180.0 <= ln <= 180.0 and (la != 0.0 or ln != 0.0):
                return (la, ln)
        except (TypeError, ValueError):
            return None
    return None


def apply_privacy_zones(
    activities: list[dict[str, Any]],
    *,
    enabled: bool = True,
    trim_m: float = 300.0,
    privacy_radius_m: float = 500.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Trim route endpoints and mask start points/tracks within detected home privacy zones."""
    start_pts: list[tuple[float, float]] = []
    decoded_cache: list[list[tuple[float, float]]] = []
    resolved_starts: list[tuple[float, float] | None] = []

    for act in activities:
        poly_s = str(act.get("polyline") or "")
        pts = decode_polyline(poly_s, 5) if poly_s else []
        decoded_cache.append(pts)
        st = _valid_latlng(act.get("start_latlng")) or (pts[0] if pts else None)
        resolved_starts.append(st)
        if st is not None:
            start_pts.append(st)

    homes = detect_home_clusters(start_pts) if (enabled and privacy_radius_m > 0) else []
    starts_hidden = 0
    sanitized: list[dict[str, Any]] = []

    for act, pts, st in zip(activities, decoded_cache, resolved_starts):
        copy = dict(act)
        near_home_start = False
        if enabled and st is not None and homes:
            for hlat, hlng, _ in homes:
                if haversine_m(st[0], st[1], hlat, hlng) <= privacy_radius_m:
                    near_home_start = True
                    break

        if near_home_start:
            copy["start_latlng"] = None
            starts_hidden += 1
        elif st is not None:
            copy["start_latlng"] = [round(st[0], 5), round(st[1], 5)]

        # Route segments
        if pts:
            if not enabled:
                simp = rdp_simplify(pts, eps_m=12.0)
                copy["route_segments"] = [encode_polyline(simp, 5)] if len(simp) >= 2 else []
            else:
                trimmed = trim_polyline_ends(pts, trim_m=trim_m) if trim_m > 0 else pts
                if trimmed and homes and privacy_radius_m > 0:
                    arr = np.asarray(trimmed, dtype=float)
                    near = np.zeros(len(arr), dtype=bool)
                    for hlat, hlng, _ in homes:
                        near |= haversine_km_vec(hlat, hlng, arr[:, 0], arr[:, 1]) * 1000.0 <= privacy_radius_m
                    pieces: list[list[tuple[float, float]]] = []
                    cur: list[tuple[float, float]] = []
                    for pt, bad in zip(trimmed, near):
                        if bad:
                            if len(cur) >= 2:
                                pieces.append(cur)
                            cur = []
                        else:
                            cur.append(pt)
                    if len(cur) >= 2:
                        pieces.append(cur)
                elif len(trimmed) >= 2:
                    pieces = [trimmed]
                else:
                    pieces = []

                segs: list[str] = []
                for pc in pieces:
                    simp = rdp_simplify(pc, eps_m=12.0)
                    if len(simp) >= 2:
                        segs.append(encode_polyline(simp, 5))
                copy["route_segments"] = segs
        else:
            copy["route_segments"] = []

        # Track stream (used by Race HR replay)
        tr = act.get("track_stream")
        if isinstance(tr, list) and tr:
            if not enabled:
                copy["track_stream"] = tr
            else:
                # Trim by cumulative miles if present, plus home mask
                valid_pts = [p for p in tr if isinstance(p, (list, tuple)) and len(p) >= 2]
                max_mi = max((float(p[3]) for p in valid_pts if len(p) >= 4 and p[3] is not None), default=0.0)
                total_m = max_mi * MI_METERS
                filtered: list[list[Any] | None] = []
                for p in tr:
                    if not isinstance(p, (list, tuple)) or len(p) < 2:
                        filtered.append(None)
                        continue
                    la, ln = float(p[0]), float(p[1])
                    cum_m = float(p[3]) * MI_METERS if len(p) >= 4 and p[3] is not None else None
                    cut_end = False
                    if trim_m > 0 and cum_m is not None and total_m > 2.0 * trim_m:
                        if cum_m < trim_m or (total_m - cum_m) < trim_m:
                            cut_end = True
                    near_h = any(haversine_m(la, ln, h[0], h[1]) <= privacy_radius_m for h in homes) if homes else False
                    filtered.append(None if (cut_end or near_h) else list(p))
                copy["track_stream"] = filtered

        sanitized.append(copy)

    meta = {
        "enabled": bool(enabled),
        "trim_m": float(trim_m),
        "privacy_radius_m": float(privacy_radius_m),
        "home_clusters_count": len(homes),
        "starts_hidden": starts_hidden,
    }
    return sanitized, meta


# Compact offline world-city gazetteer for neutral cluster labeling (no external geocoding requests)
MAJOR_CITIES: tuple[tuple[str, float, float], ...] = (
    ("New York", 40.7128, -74.0060),
    ("Chicago", 41.8781, -87.6298),
    ("Boston", 42.3601, -71.0589),
    ("Seattle", 47.6062, -122.3321),
    ("Denver", 39.7392, -104.9903),
    ("San Francisco", 37.7749, -122.4194),
    ("Los Angeles", 34.0522, -118.2437),
    ("Austin", 30.2672, -97.7431),
    ("Portland", 45.5152, -122.6784),
    ("Minneapolis", 44.9778, -93.2650),
    ("Washington", 38.9072, -77.0369),
    ("Philadelphia", 39.9526, -75.1652),
    ("Atlanta", 33.7490, -84.3880),
    ("Miami", 25.7617, -80.1918),
    ("San Diego", 32.7157, -117.1611),
    ("Phoenix", 33.4484, -112.0740),
    ("Boulder", 40.0150, -105.2705),
    ("Salt Lake City", 40.7608, -111.8910),
    ("Nashville", 36.1627, -86.7816),
    ("Charlotte", 35.2271, -80.8431),
    ("Raleigh", 35.7796, -78.6382),
    ("Detroit", 42.3314, -83.0458),
    ("Pittsburgh", 40.4406, -79.9959),
    ("Madison", 43.0731, -89.4012),
    ("Eugene", 44.0521, -123.0868),
    ("Flagstaff", 35.1983, -111.6513),
    ("Honolulu", 21.3069, -157.8583),
    ("Anchorage", 61.2181, -149.9003),
    ("Toronto", 43.6532, -79.3832),
    ("Vancouver", 49.2827, -123.1207),
    ("Montreal", 45.5017, -73.5673),
    ("Calgary", 51.0447, -114.0719),
    ("Ottawa", 45.4215, -75.6972),
    ("Mexico City", 19.4326, -99.1332),
    ("London", 51.5074, -0.1278),
    ("Edinburgh", 55.9533, -3.1883),
    ("Dublin", 53.3498, -6.2603),
    ("Paris", 48.8566, 2.3522),
    ("Chamonix", 45.9237, 6.8694),
    ("Amsterdam", 52.3676, 4.9041),
    ("Berlin", 52.5200, 13.4050),
    ("Munich", 48.1351, 11.5820),
    ("Zurich", 47.3769, 8.5417),
    ("Geneva", 46.2044, 6.1432),
    ("Vienna", 48.2082, 16.3738),
    ("Madrid", 40.4168, -3.7038),
    ("Barcelona", 41.3874, 2.1686),
    ("Lisbon", 38.7223, -9.1393),
    ("Rome", 41.9028, 12.4964),
    ("Milan", 45.4642, 9.1900),
    ("Stockholm", 59.3293, 18.0686),
    ("Oslo", 59.9139, 10.7522),
    ("Copenhagen", 55.6761, 12.5683),
    ("Reykjavik", 64.1466, -21.9426),
    ("Prague", 50.0755, 14.4378),
    ("Athens", 37.9838, 23.7275),
    ("Istanbul", 41.0082, 28.9784),
    ("Cape Town", -33.9249, 18.4241),
    ("Nairobi", -1.2921, 36.8219),
    ("Marrakesh", 31.6295, -7.9811),
    ("Dubai", 25.2048, 55.2708),
    ("Tel Aviv", 32.0853, 34.7818),
    ("Tokyo", 35.6762, 139.6503),
    ("Kyoto", 35.0116, 135.7681),
    ("Seoul", 37.5665, 126.9780),
    ("Taipei", 25.0330, 121.5654),
    ("Hong Kong", 22.3193, 114.1694),
    ("Singapore", 1.3521, 103.8198),
    ("Bangkok", 13.7563, 100.5018),
    ("Mumbai", 19.0760, 72.8777),
    ("Delhi", 28.6139, 77.2090),
    ("Sydney", -33.8688, 151.2093),
    ("Melbourne", -37.8136, 144.9631),
    ("Auckland", -36.8485, 174.7633),
    ("Queenstown", -45.0312, 168.6626),
    ("Rio de Janeiro", -22.9068, -43.1729),
    ("Sao Paulo", -23.5505, -46.6333),
    ("Buenos Aires", -34.6037, -58.3816),
    ("Santiago", -33.4489, -70.6693),
    ("Bogota", 4.7110, -74.0721),
    ("Lima", -12.0464, -77.0428),
)


def nearest_city_label(lat: float, lng: float, max_km: float = 65.0) -> str | None:
    """Return nearest major city name within max_km, or a coarse lat/lng fallback."""
    best_name: str | None = None
    best_d = max_km * 1000.0
    for name, clat, clng in MAJOR_CITIES:
        d = haversine_m(lat, lng, clat, clng)
        if d < best_d:
            best_d = d
            best_name = name
    return best_name


def _read_json_maybe_gz(path: Path) -> Any:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def _decode_topo_arcs(topo: dict[str, Any]) -> list[list[tuple[float, float]]]:
    tf = topo.get("transform") or {}
    sx, sy = tf.get("scale", (1.0, 1.0))
    tx, ty = tf.get("translate", (0.0, 0.0))
    arcs: list[list[tuple[float, float]]] = []
    for raw_arc in topo.get("arcs") or []:
        x = 0
        y = 0
        pts: list[tuple[float, float]] = []
        for dx, dy in raw_arc:
            x += dx
            y += dy
            pts.append((x * sx + tx, y * sy + ty))
        arcs.append(pts)
    return arcs


def _extract_geometries_rings(arcs: list[list[tuple[float, float]]], geom: dict[str, Any]) -> list[list[tuple[float, float]]]:
    def _arc(i: int) -> list[tuple[float, float]]:
        return arcs[i] if i >= 0 else arcs[~i][::-1]

    gtype = geom.get("type")
    raw_arcs = geom.get("arcs") or []
    polys = raw_arcs if gtype == "MultiPolygon" else ([raw_arcs] if gtype == "Polygon" else [])
    rings: list[list[tuple[float, float]]] = []
    for poly in polys:
        for ring in poly:
            pts: list[tuple[float, float]] = []
            for idx in ring:
                seg = _arc(int(idx))
                pts.extend(seg if not pts else seg[1:])
            if pts:
                rings.append(pts)
    return rings


def load_topo_rings(path: Path, obj_name: str = "land") -> list[list[tuple[float, float]]]:
    """Load TopoJSON polygon rings as [(lng, lat), ...] lists."""
    topo = _read_json_maybe_gz(path)
    arcs = _decode_topo_arcs(topo)
    obj = (topo.get("objects") or {}).get(obj_name) or {}
    rings: list[list[tuple[float, float]]] = []
    for geom in obj.get("geometries") or []:
        rings.extend(_extract_geometries_rings(arcs, geom))
    return rings


def load_country_polygons(
    path: Path,
) -> list[tuple[str, tuple[float, float, float, float], list[list[tuple[float, float]]]]]:
    """Load countries from countries-110m.json as (name, (min_lng, min_lat, max_lng, max_lat), rings)."""
    topo = _read_json_maybe_gz(path)
    arcs = _decode_topo_arcs(topo)
    obj = (topo.get("objects") or {}).get("countries") or {}
    out: list[tuple[str, tuple[float, float, float, float], list[list[tuple[float, float]]]]] = []
    for geom in obj.get("geometries") or []:
        name = str((geom.get("properties") or {}).get("name") or "").strip()
        if not name:
            continue
        rings = _extract_geometries_rings(arcs, geom)
        if not rings:
            continue
        xs = [p[0] for r in rings for p in r]
        ys = [p[1] for r in rings for p in r]
        out.append((name, (min(xs), min(ys), max(xs), max(ys)), rings))
    return out


def _point_in_ring(lng: float, lat: float, ring: Sequence[tuple[float, float]]) -> bool:
    inside = False
    n = len(ring)
    if n < 3:
        return False
    x1, y1 = ring[0]
    for i in range(1, n + 1):
        x2, y2 = ring[i % n]
        if ((y1 > lat) != (y2 > lat)) and (lng < (x2 - x1) * (lat - y1) / ((y2 - y1) or 1e-12) + x1):
            inside = not inside
        x1, y1 = x2, y2
    return inside


def country_for_point(
    lat: float,
    lng: float,
    country_polys: Sequence[tuple[str, tuple[float, float, float, float], list[list[tuple[float, float]]]]],
) -> str | None:
    """Return country name containing (lat, lng), or nearest bounding match within ~0.35 deg for coastal starts."""
    for name, (x0, y0, x1, y1), rings in country_polys:
        if x0 <= lng <= x1 and y0 <= lat <= y1:
            if any(_point_in_ring(lng, lat, r) for r in rings):
                return name
    # Coastal tolerance (~0.35 deg) for waterfront trails in coarse 110m polygons
    best_name: str | None = None
    best_d2 = 0.35 ** 2
    for name, (x0, y0, x1, y1), rings in country_polys:
        if x0 - 0.5 <= lng <= x1 + 0.5 and y0 - 0.5 <= lat <= y1 + 0.5:
            for r in rings:
                for rx, ry in r:
                    d2 = (rx - lng) ** 2 + (ry - lat) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_name = name
    return best_name

"""Deterministic synthetic sample data generator for `aura demo` and tests."""
from __future__ import annotations

import datetime as dt
import gzip
import heapq
import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ensure_private_dir
from ..context import approx_daylight_hours
from ..geo import MI_METERS, encode_polyline, haversine_m
from ..schema import fmt_clock
from . import SourceAdapter, SourceResult

DEFAULT_DEMO_DAYS = 1120
DEFAULT_DEMO_END = dt.date(2026, 11, 15)
DEFAULT_DEMO_SEED = 202601

# Synthetic city centers and trailheads (public waterfronts/parks only; zero real user routes)
_CITY_PROFILES: dict[str, dict[str, Any]] = {
    "chicago": {
        "center": (41.8940, -87.6200),
        "home": (41.9060, -87.6460),
        "trailheads": [
            (41.8825, -87.6195),
            (41.9180, -87.6285),
            (41.8660, -87.6120),
            (41.9340, -87.6340),
            (41.8520, -87.6090),
        ],
    },
    "seattle": {
        "center": (47.6280, -122.3450),
        "home": (47.6520, -122.3500),
        "trailheads": [
            (47.6180, -122.3550),
            (47.6790, -122.3370),
            (47.6380, -122.3330),
            (47.6030, -122.3390),
            (47.6650, -122.3820),
        ],
    },
    "boston": {
        "center": (42.3560, -71.0720),
        "home": (42.3495, -71.0815),
        "trailheads": [
            (42.3555, -71.0740),
            (42.3620, -71.0920),
            (42.3450, -71.0450),
            (42.3710, -71.0610),
            (42.3380, -71.0950),
        ],
    },
    "denver": {
        "center": (39.7320, -104.9710),
        "home": None,
        "trailheads": [(39.7290, -104.9710), (39.7475, -104.9510), (39.7180, -104.9960)],
    },
    "london": {
        "center": (51.5074, -0.1657),
        "home": None,
        "trailheads": [(51.5074, -0.1657)],
    },
    "vancouver": {
        "center": (49.3017, -123.1417),
        "home": None,
        "trailheads": [(49.3017, -123.1417)],
    },
}


_CITY_NETWORK_SPECS: dict[str, dict[str, Any]] = {
    "chicago": {
        "seed": 31201,
        "grid_deg": 0.0,
        "waterfront_side": "east",
        "shore_x0": 1850.0,
        "shore_slope": -0.17,
        "shore_wave1": (340.0, 2350.0, 0.2),
        "shore_wave2": (145.0, 1050.0, 1.1),
        "diagonals": [
            [(950.0, -4500.0), (220.0, -1300.0), (-420.0, 1250.0), (-1250.0, 4400.0)],   # Clark-style NNW
            [(350.0, -1650.0), (-1150.0, 100.0), (-2650.0, 1950.0), (-3900.0, 3450.0)],  # Milwaukee-style NW
            [(-3350.0, -3550.0), (-1750.0, -1750.0), (-100.0, 150.0), (1100.0, 1650.0)], # SW-NE avenue
        ],
        "river": [
            (-1600.0, 4800.0), (-1850.0, 3250.0), (-1550.0, 1950.0), (-1250.0, 750.0),
            (-1050.0, -350.0), (-420.0, -1250.0), (450.0, -1480.0), (1450.0, -1450.0),
        ],
        "parks": [
            {"center": (650.0, 2250.0), "rx": 460.0, "ry": 860.0, "rot": -10.0, "n": 14},   # North lakefront park
            {"center": (-2350.0, 450.0), "rx": 540.0, "ry": 440.0, "rot": 6.0, "n": 12},    # West neighborhood park
            {"center": (1350.0, -2850.0), "rx": 420.0, "ry": 680.0, "rot": -6.0, "n": 12},  # South lakefront park
        ],
        "hubs": {
            "home": (-1100.0, 1300.0),
            "office": (260.0, -1480.0),
            "park_north": (620.0, 2850.0),
            "park_south": (1420.0, -2950.0),
            "park_west": (-2300.0, 420.0),
            "river": (-1220.0, 380.0),
        },
    },
    "seattle": {
        "seed": 20601,
        "grid_deg": -5.0,
        "waterfront_side": "west",
        "shore_x0": -1850.0,
        "shore_slope": -0.14,
        "shore_wave1": (380.0, 2200.0, -0.4),
        "shore_wave2": (160.0, 980.0, 0.7),
        "diagonals": [
            [(-1550.0, -3400.0), (-450.0, -900.0), (650.0, 1450.0), (1700.0, 3900.0)],
            [(1800.0, -3600.0), (400.0, -1350.0), (-900.0, 750.0), (-1650.0, 2400.0)],
        ],
        "river": [
            (-1650.0, 1250.0), (-750.0, 1050.0), (180.0, 1180.0), (1120.0, 960.0),
            (2150.0, 1150.0), (3100.0, 900.0),
        ],
        "parks": [
            {"center": (350.0, 2850.0), "rx": 640.0, "ry": 480.0, "rot": 14.0, "n": 14},    # Green Lake oval
            {"center": (1150.0, -1100.0), "rx": 460.0, "ry": 640.0, "rot": -8.0, "n": 12},
        ],
        "hubs": {
            "home": (480.0, 1650.0),
            "office": (-320.0, -1350.0),
            "park_north": (320.0, 2950.0),
            "park_south": (1100.0, -1550.0),
            "park_west": (-1450.0, 550.0),
            "river": (220.0, 1080.0),
        },
    },
    "boston": {
        "seed": 61701,
        "grid_deg": 19.0,
        "waterfront_side": "east",
        "shore_x0": 2050.0,
        "shore_slope": 0.16,
        "shore_wave1": (360.0, 2100.0, 0.8),
        "shore_wave2": (150.0, 950.0, -0.5),
        "diagonals": [
            [(-3400.0, -2100.0), (-1400.0, -700.0), (450.0, 620.0), (1750.0, 1700.0)],
            [(-1200.0, 3600.0), (-250.0, 1200.0), (420.0, -1100.0), (1250.0, -3400.0)],
        ],
        "river": [
            (-4200.0, 650.0), (-3050.0, 920.0), (-1850.0, 520.0), (-650.0, 820.0),
            (550.0, 980.0), (1650.0, 520.0),
        ],
        "parks": [
            {"center": (-1850.0, -1650.0), "rx": 520.0, "ry": 620.0, "rot": 22.0, "n": 12},
            {"center": (250.0, -250.0), "rx": 460.0, "ry": 360.0, "rot": 15.0, "n": 10},
        ],
        "hubs": {
            "home": (-950.0, -550.0),
            "office": (950.0, 150.0),
            "park_north": (-1200.0, 1150.0),
            "park_south": (-1800.0, -1700.0),
            "park_west": (-2850.0, 650.0),
            "river": (-450.0, 780.0),
        },
    },
    "denver": {
        "seed": 30301,
        "grid_deg": 0.0,
        "waterfront_side": "none",
        "diagonals": [
            [(-3200.0, 2800.0), (-900.0, 800.0), (1200.0, -1100.0), (3100.0, -2900.0)],
            [(-2800.0, -2400.0), (-500.0, -400.0), (1600.0, 1500.0)],
        ],
        "river": [
            (-3600.0, 3100.0), (-2200.0, 1850.0), (-950.0, 900.0), (200.0, -180.0),
            (1550.0, -1350.0), (2950.0, -2700.0),
        ],
        "parks": [
            {"center": (1250.0, 1450.0), "rx": 620.0, "ry": 480.0, "rot": 0.0, "n": 12},
            {"center": (-1100.0, -1650.0), "rx": 460.0, "ry": 560.0, "rot": 0.0, "n": 12},
        ],
        "hubs": {
            "home": None,
            "office": (-150.0, 150.0),
            "park_north": (1200.0, 1450.0),
            "park_south": (-1050.0, -1650.0),
            "river": (-1200.0, 1050.0),
        },
    },
    "london": {
        "seed": 44201,
        "grid_deg": 11.0,
        "waterfront_side": "none",
        "diagonals": [
            [(-3200.0, -1400.0), (-600.0, -200.0), (2200.0, 1100.0)],
            [(-1800.0, 2600.0), (100.0, 300.0), (1900.0, -2100.0)],
        ],
        "river": [
            (-3600.0, -1650.0), (-2100.0, -1150.0), (-650.0, -1480.0), (950.0, -1100.0),
            (2450.0, -1350.0), (3600.0, -900.0),
        ],
        "parks": [
            {"center": (-250.0, 350.0), "rx": 880.0, "ry": 560.0, "rot": 8.0, "n": 16},
            {"center": (1450.0, 1550.0), "rx": 520.0, "ry": 440.0, "rot": -12.0, "n": 12},
        ],
        "hubs": {
            "home": None,
            "office": (650.0, -350.0),
            "park_north": (-200.0, 420.0),
            "river": (-650.0, -1400.0),
        },
    },
    "vancouver": {
        "seed": 60401,
        "grid_deg": -26.0,
        "waterfront_side": "west",
        "shore_x0": -1750.0,
        "shore_slope": 0.10,
        "shore_wave1": (390.0, 2100.0, 0.5),
        "shore_wave2": (170.0, 900.0, -0.8),
        "diagonals": [
            [(-1200.0, -2800.0), (150.0, -200.0), (1450.0, 2400.0)],
            [(-1400.0, 2100.0), (450.0, 200.0), (2100.0, -1800.0)],
        ],
        "river": [
            (-1600.0, 1850.0), (-600.0, 2400.0), (500.0, 2100.0), (1450.0, 1200.0), (1750.0, 50.0),
        ],
        "parks": [
            {"center": (-650.0, 1750.0), "rx": 780.0, "ry": 680.0, "rot": -18.0, "n": 16},
        ],
        "hubs": {
            "home": None,
            "office": (350.0, -850.0),
            "park_north": (-600.0, 1700.0),
            "river": (-1200.0, 1100.0),
        },
    },
}


def _shore_x(spec: dict[str, Any], y: float) -> float:
    w1_a, w1_p, w1_ph = spec["shore_wave1"]
    w2_a, w2_p, w2_ph = spec["shore_wave2"]
    return (
        float(spec["shore_x0"])
        + float(spec["shore_slope"]) * y
        + w1_a * math.sin(y / w1_p + w1_ph)
        + w2_a * math.cos(y / w2_p + w2_ph)
    )


@lru_cache(maxsize=16)
def _get_city_network(city: str) -> dict[str, Any]:
    """Build a deterministic local-meter street grid + diagonal avenues + waterfront/river + park graph."""
    spec = _CITY_NETWORK_SPECS.get(city, _CITY_NETWORK_SPECS["chicago"])
    prng = np.random.default_rng(int(spec["seed"]))
    nodes: list[tuple[float, float]] = []
    adj: list[list[tuple[int, float, str]]] = []

    def add_node(x: float, y: float) -> int:
        idx = len(nodes)
        nodes.append((float(x), float(y)))
        adj.append([])
        return idx

    def add_edge(u: int, v: int, kind: str) -> None:
        if u == v:
            return
        for nb, _, _ in adj[u]:
            if nb == v:
                return
        d = math.hypot(nodes[u][0] - nodes[v][0], nodes[u][1] - nodes[v][1])
        if d < 15.0:
            return
        adj[u].append((v, d, kind))
        adj[v].append((u, d, kind))

    def nearest_nodes(x: float, y: float, pool: list[int], k: int = 1, max_d: float = 1e9) -> list[int]:
        scored = [((nodes[i][0] - x) ** 2 + (nodes[i][1] - y) ** 2, i) for i in pool]
        scored.sort()
        return [i for d2, i in scored[:k] if d2 <= max_d * max_d]

    wf_side = spec.get("waterfront_side", "none")

    def on_land(x: float, y: float, margin: float = 180.0) -> bool:
        if wf_side == "east":
            return x <= _shore_x(spec, y) - margin
        if wf_side == "west":
            return x >= _shore_x(spec, y) + margin
        return True

    # 1. Fine-grained, slightly irregular, jittered city street grid (~340-480m blocks)
    xs: list[float] = [-4100.0]
    while xs[-1] < 2700.0:
        xs.append(xs[-1] + float(prng.uniform(350.0, 490.0)))
    ys: list[float] = [-4600.0]
    while ys[-1] < 4600.0:
        ys.append(ys[-1] + float(prng.uniform(360.0, 510.0)))

    grid_idx: dict[tuple[int, int], int] = {}
    grid_nodes: list[int] = []
    for ix, gx in enumerate(xs):
        for iy, gy in enumerate(ys):
            jx = gx + float(prng.normal(0.0, 22.0))
            jy = gy + float(prng.normal(0.0, 22.0))
            if not on_land(jx, jy, margin=130.0):
                continue
            nid = add_node(jx, jy)
            grid_idx[(ix, iy)] = nid
            grid_nodes.append(nid)

    for (ix, iy), u in grid_idx.items():
        if (ix + 1, iy) in grid_idx and prng.random() < 0.89:
            add_edge(u, grid_idx[(ix + 1, iy)], "grid")
        if (ix, iy + 1) in grid_idx and prng.random() < 0.91:
            add_edge(u, grid_idx[(ix, iy + 1)], "grid")

    # 2. Waterfront spine trail (continuous sinuous lakeside/seawall path)
    waterfront_chain: list[int] = []
    if wf_side in ("east", "west"):
        wy_vals = np.linspace(-5600.0, 5600.0, 33)
        for wy in wy_vals:
            wx = _shore_x(spec, float(wy)) + float(prng.normal(0.0, 14.0))
            nid = add_node(wx, float(wy))
            if waterfront_chain:
                add_edge(waterfront_chain[-1], nid, "waterfront")
            waterfront_chain.append(nid)
        for j, w_nid in enumerate(waterfront_chain):
            if j % 2 == 0:
                wx, wy = nodes[w_nid]
                # Only connect shore to adjacent inland streets at similar latitude (no long diagonal jumps)
                for g_nid in nearest_nodes(wx, wy, grid_nodes, k=1, max_d=780.0):
                    if abs(nodes[g_nid][1] - wy) <= 460.0:
                        add_edge(w_nid, g_nid, "connector")

    # 3. Meandering inland river / greenway path
    river_chain: list[int] = []
    river_ctrl = spec.get("river") or []
    if len(river_ctrl) >= 2:
        dense_r = _subdivide_polyline(river_ctrl, n_pts=24, variant=int(spec["seed"]) + 7, jitter_scale=28.0)
        for rx, ry in dense_r:
            nid = add_node(rx, ry)
            if river_chain:
                add_edge(river_chain[-1], nid, "river")
            river_chain.append(nid)
        for j, r_nid in enumerate(river_chain):
            if j % 2 == 0:
                rx, ry = nodes[r_nid]
                for g_nid in nearest_nodes(rx, ry, grid_nodes, k=2, max_d=680.0):
                    add_edge(r_nid, g_nid, "connector")
        if waterfront_chain:
            ex, ey = nodes[river_chain[-1]]
            for w_nid in nearest_nodes(ex, ey, waterfront_chain, k=1, max_d=850.0):
                add_edge(river_chain[-1], w_nid, "connector")

    # 4. Diagonal avenues cutting smoothly across the street grid
    diagonal_chains: list[list[int]] = []
    for d_i, ctrl in enumerate(spec.get("diagonals") or []):
        dense_d = _subdivide_polyline(ctrl, n_pts=18, variant=int(spec["seed"]) + 101 + d_i * 19, jitter_scale=16.0)
        chain: list[int] = []
        for dx, dy in dense_d:
            if not on_land(dx, dy, margin=70.0):
                continue
            nid = add_node(dx, dy)
            if chain:
                add_edge(chain[-1], nid, "diagonal")
            chain.append(nid)
            for g_nid in nearest_nodes(dx, dy, grid_nodes, k=2, max_d=520.0):
                add_edge(nid, g_nid, "diagonal_link")
        if len(chain) >= 3:
            diagonal_chains.append(chain)

    # 5. Organic park perimeter paths (irregular polygon paths blended into the grid)
    park_loops: list[list[int]] = []
    for p_i, pk in enumerate(spec.get("parks") or []):
        cx, cy = float(pk["center"][0]), float(pk["center"][1])
        rx, ry = float(pk["rx"]) * 1.15, float(pk["ry"]) * 1.15
        rot = math.radians(float(pk.get("rot", 0.0)))
        cr, sr = math.cos(rot), math.sin(rot)
        n_pk = int(pk.get("n", 12))
        loop: list[int] = []
        for k in range(n_pk):
            ang = 2.0 * math.pi * k / n_pk
            rmod = 1.0 + 0.22 * math.sin(2.0 * ang + p_i * 1.3) + 0.14 * math.cos(3.0 * ang - p_i)
            lx = rx * rmod * math.cos(ang)
            ly = ry * rmod * math.sin(ang)
            px = cx + lx * cr - ly * sr
            py = cy + lx * sr + ly * cr
            if not on_land(px, py, margin=30.0):
                if wf_side == "east":
                    px = min(px, _shore_x(spec, py) - 35.0)
                elif wf_side == "west":
                    px = max(px, _shore_x(spec, py) + 35.0)
            nid = add_node(px, py)
            if loop:
                add_edge(loop[-1], nid, "park")
            loop.append(nid)
        if len(loop) >= 4:
            add_edge(loop[-1], loop[0], "park")
            park_loops.append(loop)
            pool_connect = grid_nodes + waterfront_chain + river_chain
            for k in range(0, len(loop), max(2, len(loop) // 4)):
                px, py = nodes[loop[k]]
                for target_nid in nearest_nodes(px, py, pool_connect, k=1, max_d=650.0):
                    add_edge(loop[k], target_nid, "connector")

    # Ensure entire graph is one connected component
    visited = [False] * len(nodes)
    comps: list[list[int]] = []
    for i in range(len(nodes)):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb, _, _ in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    main_comp = comps[0]
    for other in comps[1:]:
        best_pair = (other[0], main_comp[0], 1e18)
        for u in other:
            ux, uy = nodes[u]
            for v in main_comp:
                d2 = (ux - nodes[v][0]) ** 2 + (uy - nodes[v][1]) ** 2
                if d2 < best_pair[2]:
                    best_pair = (u, v, d2)
        add_edge(best_pair[0], best_pair[1], "connector")
        main_comp.extend(other)

    # Resolve named start hubs to graph nodes
    all_nodes = list(range(len(nodes)))
    hub_nodes: dict[str, int] = {}
    for h_name, h_xy in (spec.get("hubs") or {}).items():
        if h_xy is None:
            continue
        pref_pool = grid_nodes if h_name in ("home", "office") and grid_nodes else all_nodes
        found = nearest_nodes(float(h_xy[0]), float(h_xy[1]), pref_pool, k=1)
        if found:
            hub_nodes[h_name] = found[0]

    return {
        "nodes": nodes,
        "adj": adj,
        "grid_nodes": grid_nodes,
        "waterfront": waterfront_chain,
        "river": river_chain,
        "diagonals": diagonal_chains,
        "parks": park_loops,
        "hubs": hub_nodes,
        "grid_deg": float(spec.get("grid_deg", 0.0)),
    }


def _dijkstra_path(
    adj: list[list[tuple[int, float, str]]],
    start: int,
    goal: int,
    penalized_edges: set[tuple[int, int]] | None = None,
    penalty: float = 4.2,
    prefer_kinds: set[str] | None = None,
) -> list[int]:
    if start == goal:
        return [start]
    n = len(adj)
    dist = [1e18] * n
    prev = [-1] * n
    dist[start] = 0.0
    pq: list[tuple[float, int]] = [(0.0, start)]
    pen = penalized_edges or set()
    pref = prefer_kinds or set()
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == goal:
            break
        for v, w, kind in adj[u]:
            mult = 1.0
            if (u, v) in pen or (v, u) in pen:
                mult *= penalty
            if pref and kind in pref:
                mult *= 0.80
            nd = d + w * mult
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    if prev[goal] == -1:
        return [start]
    path = [goal]
    cur = goal
    while cur != start and cur != -1:
        cur = prev[cur]
        if cur != -1:
            path.append(cur)
    path.reverse()
    return path


def _path_length_m(nodes: list[tuple[float, float]], path_xy: list[tuple[float, float]]) -> float:
    return sum(
        math.hypot(path_xy[i][0] - path_xy[i - 1][0], path_xy[i][1] - path_xy[i - 1][1])
        for i in range(1, len(path_xy))
    )


def _walk_chain_for_distance(
    nodes: list[tuple[float, float]],
    chain: list[int],
    entry_idx: int,
    direction: int,
    dist_budget_m: float,
) -> tuple[list[tuple[float, float]], int]:
    """Walk along an ordered polyline chain up to dist_budget_m, interpolating the turnaround point."""
    pts: list[tuple[float, float]] = [nodes[chain[entry_idx]]]
    used = 0.0
    idx = entry_idx
    last_node = chain[entry_idx]
    while used < dist_budget_m:
        nxt = idx + direction
        if nxt < 0 or nxt >= len(chain):
            break
        x0, y0 = nodes[chain[idx]]
        x1, y1 = nodes[chain[nxt]]
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg < 1e-6:
            idx = nxt
            last_node = chain[idx]
            continue
        if used + seg >= dist_budget_m:
            frac = max(0.05, min(1.0, (dist_budget_m - used) / seg))
            pts.append((x0 + frac * (x1 - x0), y0 + frac * (y1 - y0)))
            last_node = chain[nxt if frac > 0.5 else idx]
            break
        pts.append((x1, y1))
        used += seg
        idx = nxt
        last_node = chain[idx]
    return pts, last_node


def _offset_return_track(pts: list[tuple[float, float]], offset_m: float = 14.0) -> list[tuple[float, float]]:
    """Reverse an outbound track with a subtle lateral GPS/sidewalk offset so return paths look natural."""
    if len(pts) < 2:
        return list(reversed(pts))
    rev = list(reversed(pts))
    out: list[tuple[float, float]] = [rev[0]]
    n = len(rev)
    for i in range(1, n - 1):
        dx = rev[i + 1][0] - rev[i - 1][0]
        dy = rev[i + 1][1] - rev[i - 1][1]
        norm = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / norm, dx / norm
        taper = math.sin(math.pi * i / (n - 1))
        out.append((rev[i][0] + nx * offset_m * taper, rev[i][1] + ny * offset_m * taper))
    out.append(rev[-1])
    return out


def _chamfer_corners(pts: list[tuple[float, float]], chamfer_m: float = 28.0) -> list[tuple[float, float]]:
    """Soften sharp intersections slightly so routes resemble runners turning city street corners."""
    if len(pts) < 3:
        return pts
    out: list[tuple[float, float]] = [pts[0]]
    for i in range(1, len(pts) - 1):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        d1 = math.hypot(x1 - x0, y1 - y0)
        d2 = math.hypot(x2 - x1, y2 - y1)
        if d1 < 40.0 or d2 < 40.0:
            out.append((x1, y1))
            continue
        c1 = min(chamfer_m, d1 * 0.22) / d1
        c2 = min(chamfer_m, d2 * 0.22) / d2
        p_in = (x1 - (x1 - x0) * c1, y1 - (y1 - y0) * c1)
        p_out = (x1 + (x2 - x1) * c2, y1 + (y2 - y1) * c2)
        out.append(p_in)
        out.append(p_out)
    out.append(pts[-1])
    return out


def _resample_with_gps_noise(
    waypoints: list[tuple[float, float]],
    n_pts: int,
    prng: np.random.Generator,
    drift_m: float = 11.0,
    jitter_m: float = 4.5,
) -> list[tuple[float, float]]:
    """Resample a local-meter polyline to n_pts with smooth correlated GPS drift + receiver jitter."""
    if len(waypoints) < 2:
        return waypoints
    pts = _chamfer_corners(waypoints, chamfer_m=26.0)
    seg_lens = [math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, len(pts))]
    total = sum(seg_lens) or 1.0
    cum = [0.0]
    for sl in seg_lens:
        cum.append(cum[-1] + sl / total)

    # Low-frequency correlated GPS drift (unique per run so stacked routes form soft glowing bands)
    ph1, ph2 = float(prng.uniform(0.0, 2.0 * math.pi)), float(prng.uniform(0.0, 2.0 * math.pi))
    ph3, ph4 = float(prng.uniform(0.0, 2.0 * math.pi)), float(prng.uniform(0.0, 2.0 * math.pi))
    amp_x = float(prng.uniform(0.55, 1.25)) * drift_m
    amp_y = float(prng.uniform(0.55, 1.25)) * drift_m

    out: list[tuple[float, float]] = []
    j = 0
    for k in range(n_pts):
        f = k / max(1, n_pts - 1)
        while j < len(seg_lens) - 1 and cum[j + 1] < f:
            j += 1
        span = max(cum[j + 1] - cum[j], 1e-9)
        u = max(0.0, min(1.0, (f - cum[j]) / span))
        x = pts[j][0] + u * (pts[j + 1][0] - pts[j][0])
        y = pts[j][1] + u * (pts[j + 1][1] - pts[j][1])
        if 0 < k < n_pts - 1:
            taper = min(1.0, math.sin(math.pi * f) * 2.2)
            dx = (
                amp_x * (0.65 * math.sin(2.0 * math.pi * f + ph1) + 0.35 * math.sin(5.0 * math.pi * f + ph2))
                + float(prng.normal(0.0, jitter_m))
            ) * taper
            dy = (
                amp_y * (0.65 * math.sin(2.0 * math.pi * f + ph3) + 0.35 * math.sin(5.0 * math.pi * f + ph4))
                + float(prng.normal(0.0, jitter_m))
            ) * taper
            x += dx
            y += dy
        out.append((x, y))
    out[0] = pts[0]
    out[-1] = pts[-1]
    return out


def _subdivide_polyline(
    waypoints: list[tuple[float, float]],
    n_pts: int,
    variant: int,
    jitter_scale: float = 0.008,
) -> list[tuple[float, float]]:
    """Interpolate piecewise waypoints into n_pts with subtle GPS receiver wander."""
    if len(waypoints) < 2 or n_pts <= len(waypoints):
        return waypoints
    seg_lens = [
        math.hypot(waypoints[i][0] - waypoints[i - 1][0], waypoints[i][1] - waypoints[i - 1][1])
        for i in range(1, len(waypoints))
    ]
    total = sum(seg_lens) or 1.0
    cum = [0.0]
    for sl in seg_lens:
        cum.append(cum[-1] + sl / total)

    prng = np.random.default_rng(104729 + variant * 31)
    out: list[tuple[float, float]] = []
    for k in range(n_pts):
        f = k / max(1, n_pts - 1)
        idx = min(len(seg_lens) - 1, max(0, next((j for j in range(len(seg_lens)) if cum[j + 1] >= f), len(seg_lens) - 1)))
        span = max(cum[idx + 1] - cum[idx], 1e-9)
        u = (f - cum[idx]) / span
        x0, y0 = waypoints[idx]
        x1, y1 = waypoints[idx + 1]
        bx = x0 + u * (x1 - x0)
        by = y0 + u * (y1 - y0)
        if 0 < k < n_pts - 1:
            taper = math.sin(math.pi * f)
            bx += float(prng.normal(0.0, jitter_scale)) * taper
            by += float(prng.normal(0.0, jitter_scale)) * taper
        out.append((bx, by))
    out[0] = waypoints[0]
    out[-1] = waypoints[-1]
    return out


def _route_points_for_city(
    city: str,
    miles: float,
    variant: int,
    from_home: bool,
    n_pts: int = 56,
) -> list[tuple[float, float]]:
    """Generate a deterministic, organic city run/ride on a shared street + diagonal + waterfront + park network."""
    prof = _CITY_PROFILES[city]
    net = _get_city_network(city)
    nodes: list[tuple[float, float]] = net["nodes"]
    adj: list[list[tuple[int, float, str]]] = net["adj"]
    hubs: dict[str, int] = net["hubs"]

    city_salt = sum((idx + 1) * ord(ch) for idx, ch in enumerate(city)) * 997
    prng = np.random.default_rng(city_salt + int(variant) * 7919 + 17)

    # Pick start hub: home (triggers privacy zone cleanly), office, parks, or riverfront
    if from_home and "home" in hubs:
        if "office" in hubs and prng.random() < 0.24:
            hub_name = "office"
        else:
            hub_name = "home"
    else:
        non_home = [k for k in hubs if k != "home"]
        if non_home:
            weights = np.array([1.45 if k == "office" else (1.15 if "park" in k else 0.95) for k in non_home], dtype=float)
            weights /= weights.sum()
            hub_name = str(non_home[int(prng.choice(len(non_home), p=weights))])
        else:
            hub_name = next(iter(hubs))
    start_node = hubs[hub_name]

    target_m = max(1600.0, float(miles) * MI_METERS)
    wf: list[int] = net["waterfront"]
    rv: list[int] = net["river"]
    diags: list[list[int]] = net["diagonals"]
    parks: list[list[int]] = net["parks"]

    # Choose route archetype (weighted by distance & available city features)
    choices: list[tuple[str, float]] = [("grid_loop", 0.34)]
    if wf:
        choices.append(("waterfront", 0.33 if miles >= 6.5 else 0.25))
    if diags:
        choices.append(("diagonal", 0.18))
    if parks:
        choices.append(("park_loop", 0.08))
    if rv:
        choices.append(("river", 0.15))
    names = [c[0] for c in choices]
    probs = np.array([c[1] for c in choices], dtype=float)
    probs /= probs.sum()
    archetype = str(names[int(prng.choice(len(names), p=probs))])

    sx, sy = nodes[start_node]
    raw_xy: list[tuple[float, float]] = []

    if archetype == "waterfront" and wf:
        # Run via streets/diagonals to a nearby waterfront access point, follow shoreline, return
        ranked_wf = sorted(range(len(wf)), key=lambda i: (nodes[wf[i]][0] - sx) ** 2 + (nodes[wf[i]][1] - sy) ** 2)
        pick_k = min(len(ranked_wf), 4)
        entry_i = ranked_wf[int(prng.integers(0, pick_k))]
        to_wf = _dijkstra_path(adj, start_node, wf[entry_i], prefer_kinds={"diagonal", "grid"})
        to_wf_xy = [nodes[u] for u in to_wf]
        stem_m = _path_length_m(nodes, to_wf_xy)
        rem_half = max(900.0, (target_m - 2.0 * stem_m) * 0.5)
        # Prefer direction with more room on the trail, with random variety
        dir_pref = 1 if entry_i < len(wf) // 3 else (-1 if entry_i > (2 * len(wf)) // 3 else (1 if prng.random() < 0.5 else -1))
        if prng.random() < 0.22:
            dir_pref = -dir_pref
        shore_xy, turn_node = _walk_chain_for_distance(nodes, wf, entry_i, dir_pref, rem_half)
        if prng.random() < 0.52:
            # Pure waterfront out-and-back with parallel lane return
            out_xy = to_wf_xy + shore_xy[1:]
            ret_xy = _offset_return_track(out_xy, offset_m=float(prng.uniform(11.0, 19.0)))
            raw_xy = out_xy + ret_xy[1:]
        else:
            # Lollipop return: exit waterfront via inland diagonal/streets back to start
            used_edges = {(to_wf[k], to_wf[k + 1]) for k in range(len(to_wf) - 1)}
            for k in range(len(wf) - 1):
                used_edges.add((wf[k], wf[k + 1]))
            ret_nodes = _dijkstra_path(adj, turn_node, start_node, penalized_edges=used_edges, penalty=3.8, prefer_kinds={"diagonal", "river"})
            raw_xy = to_wf_xy + shore_xy[1:] + [nodes[u] for u in ret_nodes[1:]]

    elif archetype == "river" and rv:
        ranked_rv = sorted(range(len(rv)), key=lambda i: (nodes[rv[i]][0] - sx) ** 2 + (nodes[rv[i]][1] - sy) ** 2)
        entry_i = ranked_rv[int(prng.integers(0, min(len(ranked_rv), 3)))]
        to_rv = _dijkstra_path(adj, start_node, rv[entry_i], prefer_kinds={"grid", "diagonal"})
        to_rv_xy = [nodes[u] for u in to_rv]
        stem_m = _path_length_m(nodes, to_rv_xy)
        rem_half = max(800.0, (target_m - 2.0 * stem_m) * 0.5)
        direction = 1 if entry_i < len(rv) // 2 else -1
        if prng.random() < 0.25:
            direction = -direction
        rv_xy, turn_node = _walk_chain_for_distance(nodes, rv, entry_i, direction, rem_half)
        if prng.random() < 0.58:
            out_xy = to_rv_xy + rv_xy[1:]
            ret_xy = _offset_return_track(out_xy, offset_m=float(prng.uniform(10.0, 17.0)))
            raw_xy = out_xy + ret_xy[1:]
        else:
            used_edges = {(to_rv[k], to_rv[k + 1]) for k in range(len(to_rv) - 1)}
            for k in range(len(rv) - 1):
                used_edges.add((rv[k], rv[k + 1]))
            ret_nodes = _dijkstra_path(adj, turn_node, start_node, penalized_edges=used_edges, penalty=4.0, prefer_kinds={"diagonal", "grid"})
            raw_xy = to_rv_xy + rv_xy[1:] + [nodes[u] for u in ret_nodes[1:]]

    elif archetype == "diagonal" and diags:
        chain = diags[int(prng.integers(0, len(diags)))]
        ranked_d = sorted(range(len(chain)), key=lambda i: (nodes[chain[i]][0] - sx) ** 2 + (nodes[chain[i]][1] - sy) ** 2)
        entry_i = ranked_d[int(prng.integers(0, min(len(ranked_d), 3)))]
        to_d = _dijkstra_path(adj, start_node, chain[entry_i])
        to_d_xy = [nodes[u] for u in to_d]
        stem_m = _path_length_m(nodes, to_d_xy)
        rem_half = max(900.0, (target_m - 2.0 * stem_m) * 0.5)
        direction = 1 if entry_i < len(chain) // 2 else -1
        if prng.random() < 0.25:
            direction = -direction
        diag_xy, turn_node = _walk_chain_for_distance(nodes, chain, entry_i, direction, rem_half)
        if prng.random() < 0.45:
            out_xy = to_d_xy + diag_xy[1:]
            ret_xy = _offset_return_track(out_xy, offset_m=float(prng.uniform(11.0, 18.0)))
            raw_xy = out_xy + ret_xy[1:]
        else:
            used_edges = {(to_d[k], to_d[k + 1]) for k in range(len(to_d) - 1)}
            for k in range(len(chain) - 1):
                used_edges.add((chain[k], chain[k + 1]))
            ret_nodes = _dijkstra_path(adj, turn_node, start_node, penalized_edges=used_edges, penalty=4.5, prefer_kinds={"waterfront", "river", "grid"})
            raw_xy = to_d_xy + diag_xy[1:] + [nodes[u] for u in ret_nodes[1:]]

    elif archetype == "park_loop" and parks:
        # Pick nearest or second-nearest park loop, run perimeter (1-2 laps), return
        ranked_p = sorted(
            range(len(parks)),
            key=lambda p_i: min((nodes[u][0] - sx) ** 2 + (nodes[u][1] - sy) ** 2 for u in parks[p_i]),
        )
        pk = parks[ranked_p[0 if (len(ranked_p) == 1 or prng.random() < 0.65) else 1]]
        entry_i = min(range(len(pk)), key=lambda i: (nodes[pk[i]][0] - sx) ** 2 + (nodes[pk[i]][1] - sy) ** 2)
        to_pk = _dijkstra_path(adj, start_node, pk[entry_i], prefer_kinds={"diagonal", "grid"})
        cw = 1 if prng.random() < 0.5 else -1
        n_pk = len(pk)
        lap_nodes = [pk[(entry_i + cw * k) % n_pk] for k in range(n_pk + 1)]
        lap_xy = [nodes[u] for u in lap_nodes]
        lap_len = _path_length_m(nodes, lap_xy)
        stem_len = _path_length_m(nodes, [nodes[u] for u in to_pk])
        laps = 2 if (target_m - 2.0 * stem_len > lap_len * 1.55) else 1
        park_path_xy = list(lap_xy)
        if laps == 2:
            park_path_xy.extend(lap_xy[1:])
        exit_i = (entry_i + cw * int(prng.integers(1, max(2, n_pk // 2)))) % n_pk
        used_edges = {(to_pk[k], to_pk[k + 1]) for k in range(len(to_pk) - 1)}
        ret_nodes = _dijkstra_path(adj, pk[exit_i], start_node, penalized_edges=used_edges, penalty=3.5)
        raw_xy = [nodes[u] for u in to_pk] + park_path_xy[1:] + [nodes[u] for u in ret_nodes[1:]]

    if len(raw_xy) < 4:
        # Archetype: Organic multi-turn city loop (jittered grid + diagonals + river/waterfront)
        out_nodes = [start_node]
        used_edges: set[tuple[int, int]] = set()
        visited_set = {start_node}
        dist_out = 0.0
        target_out = target_m * float(prng.uniform(0.44, 0.54))
        pref_ang = float(prng.uniform(0.0, 2.0 * math.pi))
        prev_ang: float | None = None
        cur = start_node

        for _ in range(28):
            if dist_out >= target_out:
                break
            cands = adj[cur]
            if not cands:
                break
            scored: list[tuple[float, int, float]] = []
            cx, cy = nodes[cur]
            for nb, w, kind in cands:
                if len(out_nodes) >= 2 and nb == out_nodes[-2]:
                    continue
                ang = math.atan2(nodes[nb][1] - cy, nodes[nb][0] - cx)
                score = 1.0
                if nb in visited_set:
                    score *= 0.12
                if prev_ang is not None:
                    diff = abs(math.atan2(math.sin(ang - prev_ang), math.cos(ang - prev_ang)))
                    # Favor smooth avenues / gentle turns over sharp zig-zags
                    score *= 1.55 if diff < 0.45 else (1.15 if diff < 1.15 else 0.72)
                # Gently expand outward in chosen compass sector during first half, then arc sideways
                goal_ang = pref_ang + (0.0 if dist_out < target_out * 0.55 else (1.15 if variant % 2 == 0 else -1.15))
                adiff = abs(math.atan2(math.sin(ang - goal_ang), math.cos(ang - goal_ang)))
                score *= 0.55 + 1.15 * max(0.0, math.cos(adiff))
                if kind in ("diagonal", "waterfront", "river", "park"):
                    score *= 1.35
                scored.append((max(0.02, score), nb, w))
            if not scored:
                break
            ws = np.array([s[0] for s in scored], dtype=float)
            ws /= ws.sum()
            pick = int(prng.choice(len(scored), p=ws))
            _, nxt, seg_w = scored[pick]
            prev_ang = math.atan2(nodes[nxt][1] - cy, nodes[nxt][0] - cx)
            used_edges.add((cur, nxt))
            out_nodes.append(nxt)
            visited_set.add(nxt)
            dist_out += seg_w
            cur = nxt
            if dist_out >= target_m * 0.35 and math.hypot(nodes[cur][0] - sx, nodes[cur][1] - sy) + dist_out >= target_m * 0.94:
                break

        ret_nodes = _dijkstra_path(adj, cur, start_node, penalized_edges=used_edges, penalty=4.8, prefer_kinds={"diagonal", "waterfront", "river"})
        full_nodes = out_nodes + ret_nodes[1:]
        raw_xy = [nodes[u] for u in full_nodes]

    # Small per-run start offset for non-home hubs (home stays tightly clustered for privacy-zone detection)
    start_jit = 14.0 if hub_name == "home" else 24.0
    ox = float(prng.normal(0.0, start_jit))
    oy = float(prng.normal(0.0, start_jit))
    shifted_xy = [(x + ox, y + oy) for x, y in raw_xy]

    # Resample with smooth GPS drift + subtle receiver noise
    noisy_xy = _resample_with_gps_noise(shifted_xy, n_pts=max(42, n_pts), prng=prng, drift_m=7.5, jitter_m=3.2)

    # Rotate by city grid orientation and project to WGS84 lat/lng around city center
    rot = math.radians(float(net["grid_deg"]))
    cr, sr = math.cos(rot), math.sin(rot)
    lat0, lng0 = float(prof["center"][0]), float(prof["center"][1])
    cos_lat = math.cos(math.radians(lat0))

    pts: list[tuple[float, float]] = []
    for ux, uy in noisy_xy:
        dx = ux * cr - uy * sr
        dy = ux * sr + uy * cr
        la = lat0 + dy / 110540.0
        ln = lng0 + dx / (111320.0 * cos_lat)
        pts.append((round(la, 5), round(ln, 5)))
    return pts


def _make_marathon_payload(
    date_iso: str,
    rng: np.random.Generator,
) -> tuple[dict[str, Any], float, float, float, float]:
    """Create a 26.22-mile Charles River / Back Bay marathon course with per-second HR and track_stream."""
    miles = 26.22
    dur_min = 224.8
    dur_sec = int(round(dur_min * 60))

    # Realistic multi-bridge Boston / Charles River out-and-back + Common perimeter course
    # Waypoints in relative (east_km, north_km) around Boston center, scaled cleanly to 26.22 mi
    lat0, lng0 = _CITY_PROFILES["boston"]["center"]
    cos_lat = math.cos(math.radians(lat0))
    course_km = [
        (0.0, 0.0),      # Start at Common / Back Bay
        (0.9, 0.4),      # Boylston -> Beacon St
        (1.3, 1.1),      # Cross Longfellow into Cambridge side
        (-0.8, 0.9),     # Memorial Dr west past Kendall
        (-2.9, 0.2),     # Memorial Dr west past MIT / Harvard Bridge
        (-4.7, 0.8),     # Magazine Beach -> Riverbend Park
        (-6.8, 1.6),     # Mt Auburn St -> Watertown greenway turn
        (-9.1, 1.1),     # Watertown Square river bend
        (-11.2, 0.6),    # Turnaround along nonantum bank
        (-9.2, 0.9),     # Soldiers Field Rd return bank
        (-6.9, 1.3),     # Allston / Harvard Stadium
        (-4.6, 0.4),     # Western Ave -> BU Bridge
        (-2.7, -0.3),    # Commonwealth Ave east
        (-1.4, -0.2),    # Kenmore -> Comm Ave mall
        (-0.5, -0.1),    # Exeter -> Copley finish stretch
        (0.0, 0.0),
    ]
    # Add realistic secondary double-loop around Chestnut Hill Reservoir (miles 13..18)
    # Wait: the waypoints above naturally form ~26.2 miles once scaled; check total length and preserve geometry
    raw_xy = _subdivide_polyline(course_km, n_pts=520, variant=2026, jitter_scale=0.015)
    raw_len = sum(math.hypot(raw_xy[i][0] - raw_xy[i - 1][0], raw_xy[i][1] - raw_xy[i - 1][1]) for i in range(1, len(raw_xy)))
    scale_m = (miles * MI_METERS) / max(raw_len, 1e-6)
    pts_full = [
        (
            round(lat0 + (ry * scale_m) / 110540.0, 5),
            round(lng0 + (rx * scale_m) / (111320.0 * cos_lat), 5),
        )
        for rx, ry in raw_xy
    ]

    cum_m = [0.0]
    for i in range(1, len(pts_full)):
        cum_m.append(cum_m[-1] + haversine_m(pts_full[i - 1][0], pts_full[i - 1][1], pts_full[i][0], pts_full[i][1]))
    total_m = cum_m[-1] or (miles * MI_METERS)

    t_frac = np.linspace(0.0, 1.0, dur_sec)
    hr_curve = (
        139.0
        + 16.0 * (1.0 - np.exp(-t_frac * 12.0))
        + 16.5 * (t_frac ** 1.4)
        + 6.5 * np.maximum(0.0, (t_frac - 0.88) / 0.12)
        + 2.2 * np.sin(t_frac * 26.2 * 2.0 * math.pi)
        + rng.normal(0.0, 1.4, size=dur_sec)
    )
    hr_stream = [int(round(float(np.clip(v, 118.0, 188.0)))) for v in hr_curve]
    avg_hr = round(float(np.mean(hr_stream)), 1)
    max_hr = float(max(hr_stream))

    track_stream: list[list[Any]] = []
    for idx, (la, ln) in enumerate(pts_full):
        frac = cum_m[idx] / total_m
        s_idx = min(dur_sec - 1, max(0, int(round(frac * (dur_sec - 1)))))
        track_stream.append([la, ln, hr_stream[s_idx], round(frac * miles, 3)])

    poly = encode_polyline(pts_full[::2], 5)
    elev_m = 215.0
    load = round(dur_min * ((avg_hr - 60.0) / 85.0) * 1.75, 1)
    act = {
        "id": f"demo_race_{date_iso}",
        "source": "demo",
        "date": date_iso,
        "start": f"{date_iso}T08:00:00",
        "type": "running",
        "is_run": True,
        "is_race": True,
        "miles": miles,
        "min": dur_min,
        "avg_hr": avg_hr,
        "max_hr": max_hr,
        "elev_m": elev_m,
        "pace_min_mi": round(dur_min / miles, 2),
        "load": load,
        "name": "Charles River Marathon",
        "polyline": poly,
        "start_latlng": [pts_full[0][0], pts_full[0][1]],
        "has_hr_stream": True,
        "hr_stream": hr_stream,
        "track_stream": track_stream,
    }
    return act, miles, dur_min, avg_hr, max_hr


def _generate_historical_gps_activities(
    window_start: dt.date,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Fallback multi-city GPS history used only when days < 730 in short unit tests."""
    hist_days = 1095
    hist_start = window_start - dt.timedelta(days=hist_days)
    acts: list[dict[str, Any]] = []

    for i in range(hist_days):
        d = hist_start + dt.timedelta(days=i)
        dow = d.weekday()
        frac = i / hist_days
        if 180 <= i <= 192 or 710 <= i <= 722:
            city = "denver"
        elif 420 <= i <= 426:
            city = "london"
        elif 860 <= i <= 866:
            city = "vancouver"
        elif frac < 0.44:
            city = "chicago"
        elif frac < 0.84:
            city = "seattle"
        else:
            city = "boston"

        is_travel_city = city in ("denver", "london", "vancouver")
        did_run = False
        mi = 0.0
        start_h = 7.5
        if dow == 6 and rng.random() < (0.80 if not is_travel_city else 0.65):
            did_run = True
            mi = float(np.clip(9.4 + rng.normal(0.0, 1.8), 6.2, 16.5))
            start_h = 8.0
        elif dow in (0, 2, 4) and rng.random() < (0.68 if not is_travel_city else 0.55):
            did_run = True
            mi = float(np.clip(4.8 + rng.normal(0.0, 1.1), 2.6, 8.2))
            start_h = 18.0 if (dow == 2 and rng.random() < 0.3) else 7.25

        if did_run:
            pace = float(np.clip(9.25 - 0.45 * frac + rng.normal(0.0, 0.30), 7.45, 10.6))
            name = "Morning Run"
            if i in (240, 560, 910):
                mi = 6.22 if i == 560 else 3.12
                pace = 7.15 if i == 910 else 7.38
                name = "10K Tempo" if mi > 5.0 else "5K Time Trial"
            elif mi >= 8.5:
                name = "Long Run"
            elif start_h >= 17.5:
                name = "Evening Run"

            dur_m = mi * pace
            hr = float(np.clip(144.0 + (mi - 4.5) * 1.3 + (14.0 if pace < 7.6 else 0.0) + rng.normal(0.0, 4.0), 128.0, 178.0))
            mx = float(min(194.0, hr + rng.uniform(10.0, 22.0)))
            elev = float(max(12.0, mi * rng.uniform(12.0, 32.0 if city == "denver" else 22.0)))
            load = float(round(dur_m * ((hr - 60.0) / 85.0) * 1.6, 1))
            from_home = (not is_travel_city) and (rng.random() < 0.52)
            pts = _route_points_for_city(city, miles=mi, variant=i, from_home=from_home, n_pts=48)
            hh = int(start_h)
            mm = int(round((start_h % 1.0) * 60)) % 60
            acts.append({
                "id": f"demo_hist_run_{d.isoformat()}",
                "source": "demo",
                "date": d.isoformat(),
                "start": f"{d.isoformat()}T{hh:02d}:{mm:02d}:00",
                "type": "running",
                "is_run": True,
                "miles": round(mi, 2),
                "min": round(dur_m, 1),
                "avg_hr": round(hr, 1),
                "max_hr": round(mx, 1),
                "elev_m": round(elev, 1),
                "pace_min_mi": round(pace, 2),
                "load": load,
                "name": name,
                "polyline": encode_polyline(pts, 5),
                "start_latlng": [pts[0][0], pts[0][1]],
            })
        elif dow == 5 and rng.random() < 0.35:
            cmin = float(round(rng.uniform(42.0, 88.0), 1))
            cmi = round(cmin * 0.27, 2)
            pts = _route_points_for_city(city, miles=cmi, variant=i + 13, from_home=False, n_pts=52)
            acts.append({
                "id": f"demo_hist_ride_{d.isoformat()}",
                "source": "demo",
                "date": d.isoformat(),
                "start": f"{d.isoformat()}T09:30:00",
                "type": "cycling",
                "is_run": False,
                "miles": cmi,
                "min": cmin,
                "avg_hr": 136.0,
                "max_hr": 158.0,
                "elev_m": round(cmi * 14.0, 1),
                "pace_min_mi": None,
                "load": round(cmin * 1.1, 1),
                "name": "Weekend Ride",
                "polyline": encode_polyline(pts, 5),
                "start_latlng": [pts[0][0], pts[0][1]],
            })
    return acts


def generate_synthetic_data(
    days: int = DEFAULT_DEMO_DAYS,
    end_date: dt.date | None = None,
    seed: int = DEFAULT_DEMO_SEED,
) -> SourceResult:
    """Generate realistic multi-year health, weather, and GPS data without any real user records."""
    rng = np.random.default_rng(seed)
    end_d = end_date or DEFAULT_DEMO_END
    start_d = end_d - dt.timedelta(days=days - 1)
    dates = [start_d + dt.timedelta(days=i) for i in range(days)]

    long_span = days >= 730

    # Schedule travel windows and illness-like episodes
    if long_span:
        travel_starts = [int(days * 0.14), int(days * 0.36), int(days * 0.58), int(days * 0.78), int(days * 0.91)]
        travel_map: dict[int, tuple[str, float]] = {}
        trip_cities = [("denver", -7.0), ("london", 0.0), ("vancouver", -8.0), ("denver", -7.0), ("london", 0.0)]
        for ts, (tc, tz_v) in zip(travel_starts, trip_cities):
            for k in range(ts, min(days - 8, ts + 5)):
                travel_map[k] = (tc, tz_v)
        travel_days = set(travel_map.keys())

        sick_starts = [int(days * 0.18), int(days * 0.34), int(days * 0.50), int(days * 0.66), int(days * 0.82), days - 26]
        sick_days: set[int] = set()
        sick_lead_days: set[int] = set()
        for ss in sick_starts:
            if 20 <= ss < days - 4:
                for k in range(ss, min(days - 2, ss + 3)):
                    sick_days.add(k)
                sick_lead_days.add(ss - 1)
    else:
        travel_start = max(35, days // 4)
        travel_days = set(range(travel_start, min(days - 10, travel_start + 5)))
        travel_map = {k: ("denver", -7.0) for k in travel_days}
        sick1_start = max(70, days // 2)
        sick2_start = max(110, days - 35)
        sick_days = set(range(sick1_start, min(days - 5, sick1_start + 3))) | set(range(sick2_start, min(days - 3, sick2_start + 3)))
        sick_lead_days = {sick1_start - 1, sick2_start - 1}

    # Marathon Sunday inside recent window
    target_m = max(18, days - 75) if long_span else max(18, min(days - 12, days // 3))
    race_idx: int | None = None
    for offset in range(0, 14):
        cand = target_m + offset
        if 10 <= cand < days - 7 and dates[cand].weekday() == 6 and cand not in sick_days and cand not in travel_days:
            race_idx = cand
            break
    if race_idx is None and days >= 14:
        race_idx = min(days - 7, max(7, days // 3))

    activities: list[dict[str, Any]] = [] if long_span else _generate_historical_gps_activities(start_d, rng)

    # Astronomical daylight + synthetic weather
    daylight_arr = approx_daylight_hours(pd.Series(dates), 42.1)
    doy_arr = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    wx_tmean = np.clip(56.0 + 23.0 * np.sin(2.0 * math.pi * (doy_arr - 108.0) / 365.24) + rng.normal(0.0, 5.5, size=days), 16.0, 93.0)
    wx_dew = np.clip(wx_tmean - rng.uniform(7.0, 19.0, size=days), 10.0, 74.0)
    wx_night_temp = wx_tmean - rng.uniform(7.0, 14.0, size=days)
    wx_day_precip = np.where(rng.random(days) < 0.22, rng.exponential(5.5, size=days), 0.0)

    run_miles = np.zeros(days, dtype=float)
    run_min = np.zeros(days, dtype=float)
    run_load = np.zeros(days, dtype=float)
    run_avg_hr = np.full(days, np.nan, dtype=float)
    run_max_hr = np.full(days, np.nan, dtype=float)
    run_elev_m = np.zeros(days, dtype=float)
    run_evening = np.zeros(days, dtype=float)
    run_n = np.zeros(days, dtype=float)
    cycling_min = np.zeros(days, dtype=float)
    yoga_min = np.zeros(days, dtype=float)
    day_steps = np.zeros(days, dtype=float)
    day_stress = np.zeros(days, dtype=float)
    bed_h18 = np.zeros(days, dtype=float)
    in_bed_h = np.zeros(days, dtype=float)
    tz_offset = np.full(days, -5.0, dtype=float)

    for i, d in enumerate(dates):
        dow = d.weekday()
        frac = i / max(1, days - 1)
        is_travel = i in travel_days
        is_sick = i in sick_days
        dl_c = float(daylight_arr[i] - 12.1)

        if is_travel:
            city, tz_v = travel_map[i]
            tz_offset[i] = tz_v
        else:
            if long_span:
                city = "chicago" if frac < 0.44 else ("seattle" if frac < 0.80 else "boston")
            else:
                city = "boston"
            tz_offset[i] = (-4.0 if 3 <= d.month <= 10 else -5.0)

        # Bedtime: Fri/Sat nights later by ~1.05 h + mild daylight shift
        prev_dow = (d - dt.timedelta(days=1)).weekday()
        base_bed = 4.55 + (1.15 if prev_dow == 4 else (0.95 if prev_dow == 5 else 0.0)) + 0.12 * dl_c
        if is_travel:
            base_bed += 0.75
        bed_h18[i] = float(np.clip(base_bed + rng.normal(0.0, 0.50), 2.8, 8.6))

        late_pen = max(0.0, bed_h18[i] - 5.5) * 0.42
        in_bed_h[i] = float(np.clip(8.05 - late_pen + rng.normal(0.0, 0.42), 5.0, 9.8))

        # 8-week training frequency cycle (2 to 5 runs/wk across blocks) + seasonal daylight modulation
        block_idx = i // 56
        block_mode = block_idx % 3  # 0=base, 1=build, 2=peak
        freq_boost = (0.0 if block_mode == 0 else (0.20 if block_mode == 1 else 0.36)) + 0.04 * dl_c

        if race_idx is not None and i == race_idx:
            race_act, r_mi, r_min, r_hr, r_mx = _make_marathon_payload(d.isoformat(), rng)
            run_n[i] = 1.0
            run_miles[i] = r_mi
            run_min[i] = r_min
            run_load[i] = float(race_act["load"])
            run_avg_hr[i] = r_hr
            run_max_hr[i] = r_mx
            run_elev_m[i] = float(race_act["elev_m"])
            activities.append(race_act)
        else:
            did_run = False
            mi = 0.0
            start_hr_clock = 7.5
            if not is_sick:
                if is_travel:
                    if i % 3 == 1:
                        did_run = True
                        mi = float(round(rng.uniform(4.0, 6.8), 2))
                        start_hr_clock = 8.0
                elif dow == 6 and rng.random() < np.clip(0.76 + 0.25 * freq_boost, 0.55, 0.94):
                    did_run = True
                    mi = float(np.clip(9.3 + 0.3 * dl_c + rng.normal(0.0, 1.5), 6.2, 16.0))
                    start_hr_clock = 8.0
                elif dow in (0, 2, 4) and rng.random() < np.clip(0.56 + freq_boost, 0.35, 0.92):
                    did_run = True
                    mi = float(np.clip(4.6 + 0.15 * dl_c + rng.normal(0.0, 1.0), 2.6, 8.2))
                    start_hr_clock = 18.2 if (dow == 2 and rng.random() < 0.35) else 7.5
                elif dow == 1 and block_mode == 2 and rng.random() < 0.55:
                    did_run = True
                    mi = float(np.clip(4.2 + rng.normal(0.0, 0.8), 2.6, 6.5))
                    start_hr_clock = 7.25

            if did_run:
                # Temperature + block frequency shape pace at ~148 bpm
                run_temp = float(wx_tmean[i] + (9.0 if start_hr_clock >= 14.0 else -5.0))
                run_dew = float(wx_dew[i])
                heat_slow = 0.42 if run_temp >= 80.0 else (0.18 if run_temp >= 74.0 else 0.0)
                freq_fast = -0.35 * (0.0 if block_mode == 0 else (0.5 if block_mode == 1 else 1.0))
                pace = float(np.clip(9.05 + freq_fast + heat_slow - 0.22 * frac + rng.normal(0.0, 0.22), 7.25, 10.6))
                name = "Long Run" if mi >= 8.0 else ("Evening Run" if start_hr_clock >= 17.5 else "Morning Run")
                if long_span and i in (int(days * 0.28), int(days * 0.55), int(days * 0.82)):
                    mi = 6.22 if i == int(days * 0.55) else 3.12
                    pace = 7.12 if i == int(days * 0.82) else 7.36
                    name = "10K Tempo" if mi > 5.0 else "5K Time Trial"

                dur_m = mi * pace
                hr = float(np.clip(146.0 + (mi - 4.5) * 1.1 + (4.5 if run_temp >= 80.0 else 0.0) + (12.0 if pace < 7.5 else 0.0) + rng.normal(0.0, 3.2), 132.0, 174.0))
                mx = float(min(193.0, hr + rng.uniform(10.0, 22.0)))
                elev = float(max(12.0, mi * rng.uniform(10.0, 28.0 if city == "denver" else 22.0)))
                load = float(round(dur_m * ((hr - 60.0) / 85.0) * 1.6, 1))
                run_n[i] = 1.0
                run_miles[i] = round(mi, 2)
                run_min[i] = round(dur_m, 1)
                run_load[i] = load
                run_avg_hr[i] = round(hr, 1)
                run_max_hr[i] = round(mx, 1)
                run_elev_m[i] = round(elev, 1)
                end_clock = start_hr_clock + dur_m / 60.0
                run_evening[i] = 1.0 if end_clock >= 18.0 else 0.0

                from_home = (not is_travel) and (rng.random() < 0.52)
                pts = _route_points_for_city(city, miles=mi, variant=i + 1000, from_home=from_home, n_pts=48)
                hh = int(start_hr_clock)
                mm = int(round((start_hr_clock % 1.0) * 60)) % 60
                activities.append({
                    "id": f"demo_run_{d.isoformat()}",
                    "source": "demo",
                    "date": d.isoformat(),
                    "start": f"{d.isoformat()}T{hh:02d}:{mm:02d}:00",
                    "type": "running",
                    "is_run": True,
                    "miles": round(mi, 2),
                    "min": round(dur_m, 1),
                    "avg_hr": round(hr, 1),
                    "max_hr": round(mx, 1),
                    "elev_m": round(elev, 1),
                    "pace_min_mi": round(pace, 2),
                    "load": load,
                    "name": name,
                    "wx_temp_f": round(run_temp, 1),
                    "wx_dew_f": round(run_dew, 1),
                    "polyline": encode_polyline(pts, 5),
                    "start_latlng": [pts[0][0], pts[0][1]],
                })
            elif dow in (3, 5) and not is_sick and not is_travel:
                # Cycling blocks vary across 16-week waves so 28d cycling hours vary meaningfully
                cyc_wave = 0.5 + 0.4 * math.sin(2.0 * math.pi * i / 112.0)
                if rng.random() < cyc_wave * 0.65:
                    cmin = float(round(rng.uniform(42.0, 82.0), 1))
                    cmi = round(cmin * 0.26, 2)
                    cycling_min[i] = cmin
                    pts = _route_points_for_city(city, miles=cmi, variant=i + 1500, from_home=False, n_pts=48)
                    activities.append({
                        "id": f"demo_ride_{d.isoformat()}",
                        "source": "demo",
                        "date": d.isoformat(),
                        "start": f"{d.isoformat()}T10:00:00",
                        "type": "cycling",
                        "is_run": False,
                        "miles": cmi,
                        "min": cmin,
                        "avg_hr": 135.0,
                        "max_hr": 157.0,
                        "elev_m": round(cmi * 13.0, 1),
                        "pace_min_mi": None,
                        "load": round(cmin * 1.1, 1),
                        "name": "Aerobic Ride",
                        "polyline": encode_polyline(pts, 5),
                        "start_latlng": [pts[0][0], pts[0][1]],
                    })

        # Yoga sessions ~1-2x/week on non-race, non-sick days
        if not is_sick and not is_travel and (race_idx is None or i != race_idx):
            if (dow in (1, 3) and rng.random() < 0.34) or (dow == 5 and cycling_min[i] == 0 and rng.random() < 0.25):
                ymin = float(round(rng.uniform(35.0, 55.0), 0))
                yoga_min[i] = ymin
                activities.append({
                    "id": f"demo_yoga_{d.isoformat()}",
                    "source": "demo",
                    "date": d.isoformat(),
                    "start": f"{d.isoformat()}T18:30:00",
                    "type": "yoga",
                    "is_run": False,
                    "miles": 0.0,
                    "min": ymin,
                    "avg_hr": 94.0,
                    "max_hr": 112.0,
                    "elev_m": 0.0,
                    "pace_min_mi": None,
                    "load": round(ymin * 0.35, 1),
                    "name": "Mobility & Yoga",
                })

        base_steps = 6600.0 + run_miles[i] * 1650.0 + (1200.0 if is_travel else 0.0)
        if is_sick:
            base_steps *= 0.45
        day_steps[i] = float(np.clip(base_steps + rng.normal(0.0, 1750.0), 2200.0, 26000.0))

        ds_val = (
            24.0
            + (5.0 if dow in (0, 1, 2, 3) else -2.0)
            + (18.0 if i in sick_lead_days else (10.0 if is_sick else 0.0))
            + (4.0 if is_travel else 0.0)
            + rng.normal(0.0, 5.5)
        )
        day_stress[i] = float(np.clip(ds_val, 10.0, 75.0))

    # Pre-compute rolling 28d run miles & cycling hours for physiological couplings
    s_run = pd.Series(run_miles).rolling(28, min_periods=1).sum().to_numpy()
    s_cyc_h = (pd.Series(cycling_min) / 60.0).rolling(28, min_periods=1).sum().to_numpy()
    low_step_cut = float(np.percentile(day_steps, 25))

    rows: list[dict[str, Any]] = []
    nights_detail: dict[str, dict[str, Any]] = {}

    hrv_hist = np.full(days, 58.0, dtype=float)

    for i, d in enumerate(dates):
        dl_c = float(daylight_arr[i] - 12.1)
        prev_dow = (d - dt.timedelta(days=1)).weekday()
        is_wknd_night = prev_dow in (4, 5)
        late_bed = bed_h18[i] >= 5.5

        prev_any_run = 1.0 if (i >= 1 and run_miles[i - 1] > 0.0) else 0.0
        two_days_after_run = 1.0 if (i >= 2 and run_miles[i - 2] > 0.0) else 0.0
        prev_long_run = 1.0 if (i >= 1 and run_miles[i - 1] >= 8.0) else 0.0
        two_days_after_long = 1.0 if (i >= 2 and run_miles[i - 2] >= 8.0) else 0.0
        prev_high_stress = 1.0 if (i >= 1 and day_stress[i - 1] >= 32.0) else 0.0
        prev_evening_run = 1.0 if (i >= 1 and run_evening[i - 1] > 0) else 0.0
        sed_72h = 1.0 if (i >= 3 and day_steps[i - 3] <= low_step_cut) else 0.0
        prev_ride_48h = 1.0 if ((i >= 1 and cycling_min[i - 1] >= 20.0) or (i >= 2 and cycling_min[i - 2] >= 20.0)) else 0.0
        prev_yoga = 1.0 if (i >= 1 and yoga_min[i - 1] >= 15.0) else 0.0
        prev_hrv_dev = (hrv_hist[i - 1] - 58.0) if i >= 1 else 0.0

        # Weekend late-night extra penalty + stressor stacking cliff
        wknd_late_pen = 1.0 if (is_wknd_night and bed_h18[i] >= 5.0) else 0.0
        n_stressors = int(late_bed) + int(prev_high_stress) + int(prev_long_run)
        super_cliff = 1.0 if n_stressors >= 2 else 0.0

        cliff = max(0.0, bed_h18[i] - 5.5)
        fitness_tide = 0.09 * s_run[i] + 0.75 * dl_c

        hrv = (
            51.0
            + fitness_tide
            + 0.22 * prev_hrv_dev
            - 3.2 * cliff
            - 4.8 * wknd_late_pen
            - 7.5 * super_cliff
            - 2.2 * prev_any_run
            - 4.2 * prev_long_run
            + 3.0 * two_days_after_run
            + 2.0 * two_days_after_long
            - 3.6 * prev_high_stress
            - 2.4 * prev_evening_run
            - 3.0 * sed_72h
            + 2.5 * prev_ride_48h
            + 2.6 * prev_yoga
            + rng.normal(0.0, 3.3)
        )
        rhr = (
            52.5
            - 0.03 * s_run[i]
            - 0.32 * s_cyc_h[i]
            - 0.35 * dl_c
            + 1.3 * cliff
            + 2.4 * prev_long_run
            - 0.8 * two_days_after_long
            + 1.3 * prev_high_stress
            + 1.1 * sed_72h
            - 0.8 * prev_yoga
            + rng.normal(0.0, 1.3)
        )
        resp_avg = 14.3 + 0.25 * cliff + 0.4 * prev_long_run + rng.normal(0.0, 0.4)
        sleep_stress = (
            15.0
            + 3.0 * cliff
            + 3.8 * wknd_late_pen
            + 5.5 * super_cliff
            + 3.8 * prev_long_run
            + 3.6 * prev_high_stress
            - 2.2 * prev_yoga
            + rng.normal(0.0, 2.6)
        )

        if i in sick_days:
            hrv -= 19.5
            rhr += 7.8
            resp_avg += 2.5
            sleep_stress += 13.0

        if i in travel_days:
            hrv -= 6.0
            rhr += 2.5
            sleep_stress += 4.0

        hrv = float(np.clip(hrv, 22.0, 110.0))
        hrv_hist[i] = hrv
        rhr = float(np.clip(rhr, 38.0, 82.0))
        resp_avg = float(np.clip(resp_avg, 11.0, 22.0))
        sleep_stress = float(np.clip(sleep_stress, 6.0, 55.0))
        sleep_avg_hr = float(np.clip(rhr + 3.5 + 0.1 * sleep_stress + rng.normal(0.0, 1.1), 40.0, 90.0))

        awake_min = float(np.clip(22.0 + 9.0 * cliff + (16.0 if i in sick_days else 0.0) + rng.normal(0.0, 8.0), 6.0, 95.0))
        asleep_h = float(max(3.5, in_bed_h[i] - awake_min / 60.0))
        asleep_min = asleep_h * 60.0
        rem_pct = float(np.clip(22.5 - 1.8 * cliff - 1.5 * prev_long_run + rng.normal(0.0, 2.2), 10.0, 32.0))
        deep_pct = float(np.clip(17.5 + 0.8 * prev_long_run - 1.1 * cliff + rng.normal(0.0, 2.0), 8.0, 28.0))
        rem_min = asleep_min * rem_pct / 100.0
        deep_min = asleep_min * deep_pct / 100.0
        light_min = max(0.0, asleep_min - rem_min - deep_min)

        score = float(
            np.clip(
                76.0
                + 5.2 * (asleep_h - 7.3)
                - 6.2 * cliff
                - 4.8 * wknd_late_pen
                - 6.5 * super_cliff
                - 0.25 * (sleep_stress - 16.0)
                - 4.2 * prev_long_run
                - (14.0 if i in sick_days else 0.0)
                + rng.normal(0.0, 3.5),
                32.0,
                98.0,
            )
        )
        bb_change = float(np.clip(32.0 + 0.7 * (score - 70.0) - 0.5 * sleep_stress + rng.normal(0.0, 6.0), 10.0, 85.0))
        day_bb_wake = float(np.clip(40.0 + bb_change * 0.75, 25.0, 100.0))
        day_bb_high = float(min(100.0, day_bb_wake + rng.uniform(0.0, 6.0)))
        day_bb_low = float(max(5.0, day_bb_wake - 28.0 - 0.55 * day_stress[i] - 0.35 * run_load[i] * 0.2 - rng.uniform(0.0, 10.0)))
        readiness = float(np.clip(62.0 + 1.2 * (hrv - 55.0) - 4.0 * prev_long_run + rng.normal(0.0, 6.0), 10.0, 99.0))

        wake_h = (bed_h18[i] + 18.0 + in_bed_h[i]) % 24.0
        wake_clock = f"{int(wake_h):02d}:{int(round((wake_h % 1.0) * 60)) % 60:02d}"
        bed_clock = fmt_clock(bed_h18[i]) or "22:30"
        pace_day = round(run_min[i] / run_miles[i], 2) if run_miles[i] > 0.25 else None

        rows.append({
            "date": d.isoformat(),
            "sleep_present": 1.0,
            "score": round(score, 1),
            "in_bed_h": round(in_bed_h[i], 2),
            "asleep_h": round(asleep_h, 2),
            "deep_min": round(deep_min, 1),
            "light_min": round(light_min, 1),
            "rem_min": round(rem_min, 1),
            "awake_min": round(awake_min, 1),
            "rem_pct": round(rem_pct, 1),
            "deep_pct": round(deep_pct, 1),
            "awake_count": int(max(1, round(awake_min / 11.0))),
            "sleep_avg_hr": round(sleep_avg_hr, 1),
            "sleep_stress": round(sleep_stress, 1),
            "bed_clock": bed_clock,
            "wake_clock": wake_clock,
            "bed_h18": round(bed_h18[i], 3),
            "wake_h": round(wake_h, 3),
            "tz_offset_h": float(tz_offset[i]),
            "nap_min": 0.0,
            "hrv": round(hrv, 1),
            "rhr": round(rhr, 1),
            "resp_avg": round(resp_avg, 1),
            "spo2_avg": round(float(np.clip(96.5 + rng.normal(0.0, 0.6), 92.0, 99.5)), 1),
            "spo2_low": round(float(np.clip(92.0 + rng.normal(0.0, 1.2), 86.0, 97.0)), 1),
            "bb_change": round(bb_change, 1),
            "readiness": round(readiness, 1),
            "day_steps": round(day_steps[i], 0),
            "day_active_kcal": round(day_steps[i] * 0.04 + run_miles[i] * 85.0, 0),
            "day_stress_avg": round(day_stress[i], 1),
            "day_bb_high": round(day_bb_high, 0),
            "day_bb_low": round(day_bb_low, 0),
            "day_bb_wake": round(day_bb_wake, 0),
            "n_activities": int(run_n[i] + (1 if cycling_min[i] > 0 else 0) + (1 if yoga_min[i] > 0 else 0)),
            "run_n": int(run_n[i]),
            "run_miles": round(run_miles[i], 2),
            "run_min": round(run_min[i], 1),
            "run_load": round(run_load[i], 1),
            "run_avg_hr": None if math.isnan(run_avg_hr[i]) else float(run_avg_hr[i]),
            "run_max_hr": None if math.isnan(run_max_hr[i]) else float(run_max_hr[i]),
            "run_elev_m": round(run_elev_m[i], 1),
            "run_pace_min_mi": pace_day,
            "run_evening": float(run_evening[i]),
            "cycling_min": round(cycling_min[i], 1),
            "yoga_min": round(yoga_min[i], 1),
            "other_min": round(yoga_min[i], 1),
            "load_total": round(run_load[i] + cycling_min[i] * 1.1 + yoga_min[i] * 0.35, 1),
            "wx_daylight_h": round(float(daylight_arr[i]), 2),
            "wx_tmean_f": round(float(wx_tmean[i]), 1),
            "wx_dew_mean_f": round(float(wx_dew[i]), 1),
            "wx_night_temp_f": round(float(wx_night_temp[i]), 1),
            "wx_day_precip_mm": round(float(wx_day_precip[i]), 1),
        })

        if i >= days - 60:
            core = round(awake_min * 0.62, 1)
            last90 = round(awake_min * 0.38, 1)
            nights_detail[d.isoformat()] = {
                "mapping_ok": True,
                "awk_n": 2 if core >= 12 else 1,
                "awk_core_min": core,
                "awk_last90_min": last90,
                "awk_by_hour": {"02": round(core * 0.45, 1), "03": round(core * 0.35, 1), "04": round(core * 0.20, 1)},
            }

    return SourceResult(
        source="demo",
        daily=pd.DataFrame(rows),
        activities=activities,
        nights_detail=nights_detail,
        notes=["Synthetic demo dataset (generated locally; no real user data)."],
    )


class SyntheticAdapter(SourceAdapter):
    name = "demo"
    display_name = "Synthetic Demo Data"
    provides = ("sleep", "hrv", "rhr", "stress", "body_battery", "steps", "activities", "gps_routes")
    limitations = "Synthetic sample dataset for previewing reports and Ask Aura without connecting an account."

    def pull(
        self,
        raw_root: Path,
        since: dt.date | None = None,
        until: dt.date | None = None,
        days: int = DEFAULT_DEMO_DAYS,
        seed: int = DEFAULT_DEMO_SEED,
        **kwargs: Any,
    ) -> dict[str, Any]:
        res = generate_synthetic_data(days=days, end_date=until, seed=seed)
        out_dir = ensure_private_dir(raw_root / "demo")
        cache_file = out_dir / "synthetic.json.gz"
        payload = {
            "daily": res.daily.to_dict(orient="records"),
            "activities": res.activities,
            "nights_detail": res.nights_detail,
        }
        with gzip.open(cache_file, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh)
        try:
            os.chmod(cache_file, 0o600)
        except OSError:
            pass
        return {"source": self.name, "days": len(res.daily), "activities": len(res.activities)}

    def normalize(self, raw_root: Path, home_tz_offset: float | None = None) -> SourceResult:
        cache_file = raw_root / "demo" / "synthetic.json.gz"
        if not cache_file.exists():
            return generate_synthetic_data()
        with gzip.open(cache_file, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        return SourceResult(
            source=self.name,
            daily=pd.DataFrame(payload.get("daily") or []),
            activities=payload.get("activities") or [],
            nights_detail=payload.get("nights_detail") or {},
            notes=[self.limitations],
        )

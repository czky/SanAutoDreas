"""A* routing over the road graph. Cost is estimated travel time in seconds, corners included."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from .config import DriveSettings
from .gamemap import in_zones
from .paths import RoadGraph
from .racing import heights, race_line, spaced

# Average speeds on motorways, roads and minor roads, m/s, assumed when searching. Which fits
# depends on the corners of the route, so the planner tries them all and times each result.
RANKINGS = ((30.0, 17.0, 8.0), (30.0, 25.0, 10.0), (45.0, 20.0, 9.0), (55.0, 35.0, 10.0))
TIGHT_RADIUS = 6.0    # metres; corners tighter than this are avoided when possible


@dataclass
class Route:
    nodes: list[int]
    points: np.ndarray   # (len(nodes), 3) world coordinates
    length: float        # metres
    seconds: float       # estimated travel time


LINE_STEP = 2.0       # spacing of the driving line's points, metres
EDGE_ROOM = 0.3       # metres the racing line may move from the lane towards the edge of the road


def _resample(pts: np.ndarray, step: float = LINE_STEP) -> np.ndarray:
    return spaced(pts, step)


def _racing_line(pts: np.ndarray, width: float, rounds: int = 600) -> np.ndarray:
    """Straightens the line as far as `width` either side allows: wide in, close at the apex, wide out.

    Works like a flexible rod held inside a tube: bending is spread as evenly
    as the room permits, which is what makes each corner faster. The fifth
    column says how far it may move towards the edge of the road, where posts
    and kerbs are; the sign says which side that is (negative: right).
    """
    if width <= 0 or len(pts) < 8:
        return pts
    lane = _resample(pts, 2 * LINE_STEP)
    p = lane[:, :2].copy()
    d = np.gradient(p, axis=0)
    left = np.stack([-d[:, 1], d[:, 0]], axis=1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    edge = lane[:, 4]
    low = np.where(edge < 0, -np.minimum(-edge, width), -width)        # furthest right
    high = np.where(edge > 0, np.minimum(edge, width), width)          # furthest left
    for _ in range(rounds):
        bend = p[:-2] - 2 * p[1:-1] + p[2:]
        p[2:-2] -= (bend[:-2] - 2 * bend[1:-1] + bend[2:]) / 16
        move = ((p - lane[:, :2]) * left).sum(axis=1)
        p = lane[:, :2] + left * np.clip(move, low, high)[:, None]
    return _resample(np.column_stack([p, lane[:, 2:]]))


def _hilltops(pts: np.ndarray, cresting: float) -> np.ndarray:
    """Lowers the speed cap (third column) where the road (height in the fourth) drops away under the car."""
    k = 7                                            # smooths over about 15 m: road heights are coarse
    z = np.convolve(np.pad(pts[:, 3], k // 2, "edge"), np.ones(k) / k, "valid")
    w = 4
    bend = np.zeros(len(z))
    bend[w:-w] = -(z[2 * w:] - 2 * z[w:-w] + z[:-2 * w]) / (w * LINE_STEP) ** 2
    cap = np.sqrt(cresting / np.maximum(bend, 1e-5))
    spread = np.min([np.roll(cap, s) for s in range(-3, 4)], axis=0)
    pts = pts.copy()
    pts[:, 2] = np.minimum(pts[:, 2], np.maximum(spread, 8.0))
    return pts


def _go_around(pts: np.ndarray, blocks) -> np.ndarray:
    """Bends the line past each (x, y, side): `side` metres to the left of it, negative to the right."""
    pts = pts.copy()
    for x, y, side in blocks:
        dist = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
        i = int(dist.argmin())
        if dist[i] > 8.0:
            continue
        along = np.abs(np.arange(len(pts)) - i) * LINE_STEP
        d = np.gradient(pts[:, :2], axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        bump = side * np.where(along < 4.0, 1.0, 0.5 + 0.5 * np.cos(np.pi * np.clip((along - 4.0) / 14.0, 0, 1)))
        pts[:, 0] -= d[:, 1] * bump
        pts[:, 1] += d[:, 0] * bump
        pts[along < 25.0, 2] = np.minimum(pts[along < 25.0, 2], 7.0)
    return pts


def _ease_corners(pts: np.ndarray, radius: float, rounds: int = 60) -> np.ndarray:
    """Relaxes the line where it bends more tightly than `radius`. Ends stay put."""
    for _ in range(rounds):
        d = np.diff(pts[:, :2], axis=0)
        bend = np.abs(np.diff(np.unwrap(np.arctan2(-d[:, 0], d[:, 1]))))
        bend = np.convolve(bend, np.ones(3) / 3, "same") / LINE_STEP      # curvature at points 1..n-2
        tight = np.convolve(bend > 1.0 / radius, np.ones(5), "same") > 0
        if not tight.any():
            break
        middle = (pts[:-2] + pts[2:]) / 2
        pts = pts.copy()
        pts[1:-1][tight] += 0.5 * (middle[tight] - pts[1:-1][tight])
    return _resample(pts)


def drive_line(g: RoadGraph, nodes: list[int], cfg: DriveSettings = DriveSettings(),
               start: tuple[float, float] | None = None, min_radius: float = 5.0, blocks=()) -> np.ndarray:
    """The line to drive along a route: (M, 5) rows of x, y, speed cap, height
    and whether the air is thick there (gamemap.drag_zones), one every LINE_STEP metres, beginning at `start` (the car) if given.

    Road nodes sit on the centre line of two-way roads, so the line is moved
    into the driving lane there. Corners are rounded, to no less than the car's
    `min_radius` where there is room, and the line leads around `blocks`. The
    cap comes from the road type. With `edge_margin` set and the ground map
    built, the whole road is used instead of the lane.
    """
    pts = g.pos[nodes, :2].astype(np.float64)
    cap = np.where(g.minor[nodes], cfg.minor_speed,
                   np.where(g.highway[nodes], cfg.highway_speed, cfg.road_speed))
    edge = np.zeros(len(pts))          # no nearer edge: one-way roads are driven in the middle
    if len(pts) > 1:
        two_way = np.array([any(g.dst[e] == b and g.oncoming[e] > 0 for e in g.out_edges(a))
                            for a, b in zip(nodes, nodes[1:])])
        seg = np.diff(pts, axis=0)
        seg /= np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-6)
        right = np.stack([seg[:, 1], -seg[:, 0]], axis=1) * (two_way * cfg.lane_offset)[:, None]
        # each node takes the average offset of the segments it joins
        shift = np.zeros_like(pts)
        shift[:-1] += right
        shift[1:] += right
        shift[1:-1] /= 2
        pts = pts + shift
        beside = np.append(two_way, two_way[-1]) | np.insert(two_way, 0, two_way[0])
        edge = np.where(beside, -math.copysign(EDGE_ROOM, cfg.lane_offset), 0.0)
    pts = np.column_stack([pts, cap, g.pos[nodes, 2] if g.ground is None else g.ground.node_z[nodes], edge])
    if start is not None and np.hypot(*(pts[0, :2] - start)) > LINE_STEP:
        pts = np.vstack([[start[0], start[1], cap[0], pts[0, 3], pts[0, 4]], pts])
    for _ in range(2):   # Chaikin corner cutting
        q, r = 0.75 * pts[:-1] + 0.25 * pts[1:], 0.25 * pts[:-1] + 0.75 * pts[1:]
        pts = np.vstack([pts[:1], np.stack([q, r], axis=1).reshape(-1, 5), pts[-1:]])
    if g.ground is not None and cfg.edge_margin > 0:
        pts = race_line(g.ground, pts, cfg.edge_margin, LINE_STEP)
    else:
        pts = _racing_line(_resample(pts), cfg.line_width)
        if g.ground is not None:
            pts[:, 3] = heights(g.ground, pts, pts[:, 3])
        elif len(pts) > 20:
            pts = _hilltops(pts, cfg.cresting)
    pts = _ease_corners(_go_around(pts, blocks), 1.3 * min_radius)[:, :4]
    thick = np.zeros(len(pts)) if g.drag is None else in_zones(g.drag, pts[:, 0], pts[:, 1], pts[:, 3]).astype(float)
    pts = np.column_stack([pts, thick])
    if g.ground is None:
        pts[:, 3] = 0.0            # the road graph's own heights are too coarse for slopes
    return pts


def start_node(g: RoadGraph, x: float, y: float, facing: float | None, closed=()) -> int:
    """Where a route should begin: the end of the nearby road segment that
    points the way the car faces, so the route does not start with a U-turn.
    On a `closed` segment it is the end behind the car."""
    if facing is None:
        return g.nearest(x, y)
    mid = (g.pos[g.src, :2] + g.pos[g.dst, :2]) / 2
    dist = np.hypot(mid[:, 0] - x, mid[:, 1] - y)
    near = np.flatnonzero((dist < 40.0) & (g.flood[g.dst] == 1))
    if len(near) == 0:
        return g.nearest(x, y)
    d = g.pos[g.dst[near], :2] - g.pos[g.src[near], :2]
    align = (d @ np.array([-np.sin(facing), np.cos(facing)])) / np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    best = int(np.argmax(align - dist[near] / 40.0))
    if align[best] <= 0.3:
        return g.nearest(x, y)
    edge = int(near[best])
    return int(g.src[edge] if edge in closed else g.dst[edge])


def edge_seconds(g: RoadGraph, speeds: tuple[float, float, float] = RANKINGS[0]) -> np.ndarray:
    """Time for each road piece at the given (motorway, road, minor road) speeds."""
    speed = np.full(len(g.src), speeds[1], np.float32)
    speed[g.highway[g.src] & g.highway[g.dst]] = speeds[0]
    speed[g.minor[g.src] | g.minor[g.dst]] = speeds[2]
    return g.length / speed


def turn_seconds(angle: float, before: float, after: float) -> float:
    """Time charged for a change of direction, between road pieces of the given lengths.

    Ordinary corners cost the slowing down. A turn too tight for the space
    around it costs much more, so a detour is taken instead when there is one.
    """
    if angle < 0.35:
        return 0.0
    radius = min(before, after) / 2 / max(math.tan(min(angle, 3.1) / 2), 1e-6)
    return 2.0 * angle + (60.0 if angle > 2.2 else 0.0) + 4.0 * max(0.0, TIGHT_RADIUS - radius)


def _tables(g: RoadGraph) -> dict:
    """Plain lists for the search loop, which is much faster on them than on arrays."""
    if "_route_tables" not in g.__dict__:
        d = g.pos[g.dst, :2] - g.pos[g.src, :2]
        g.__dict__["_route_tables"] = {
            "indptr": g.indptr.tolist(), "src": g.src.tolist(), "dst": g.dst.tolist(),
            "length": g.length.tolist(), "bearing": np.arctan2(-d[:, 0], d[:, 1]).tolist(),
            "x": g.pos[:, 0].tolist(), "y": g.pos[:, 1].tolist(), "seconds": {}}
    return g.__dict__["_route_tables"]


def find_route(g: RoadGraph, start: int, goal: int, facing: float | None = None,
               extra: dict[int, float] | None = None, speeds: tuple[float, float, float] = RANKINGS[0]) -> Route | None:
    """Fastest route from node `start` to node `goal`, or None if unreachable.

    Searches over road pieces rather than nodes, because the cost of a corner
    depends on where the car comes from. `facing` is the car's heading at the
    start; without it the first piece is free to go any way. `extra` adds
    seconds to single road pieces, to steer clear of blocked ones.
    """
    if start == goal:
        return Route([start], g.pos[[start]].copy(), 0.0, 0.0)
    t = _tables(g)
    indptr, src, dst, length, bearing = t["indptr"], t["src"], t["dst"], t["length"], t["bearing"]
    xs, ys = t["x"], t["y"]
    if speeds not in t["seconds"]:
        t["seconds"][speeds] = edge_seconds(g, speeds).tolist()
    seconds = t["seconds"][speeds]
    if extra:
        seconds = seconds.copy()
        for e, more in extra.items():
            seconds[e] += more
    gx, gy = xs[goal], ys[goal]

    def left(n: int) -> float:
        return math.hypot(xs[n] - gx, ys[n] - gy) / max(speeds)

    best: dict[int, float] = {}
    came: dict[int, int] = {}
    heap = []
    for e in range(indptr[start], indptr[start + 1]):
        turn = 0.0 if facing is None else abs(math.remainder(bearing[e] - facing, math.tau))
        best[e] = seconds[e] + (turn_seconds(turn, 20.0, length[e]) if turn else 0.0)
        heap.append((best[e] + left(dst[e]), e))
    heapq.heapify(heap)
    done: set[int] = set()
    last = None
    while heap:
        _, e = heapq.heappop(heap)
        if e in done:
            continue
        done.add(e)
        n = dst[e]
        if n == goal:
            last = e
            break
        so_far, heading, before = best[e], bearing[e], length[e]
        for f in range(indptr[n], indptr[n + 1]):
            if f in done:
                continue
            turn = abs(math.remainder(bearing[f] - heading, math.tau))
            cand = so_far + seconds[f] + turn_seconds(turn, before, length[f])
            if cand < best.get(f, math.inf):
                best[f] = cand
                came[f] = e
                heapq.heappush(heap, (cand + left(dst[f]), f))
    if last is None:
        return None
    edges = [last]
    while edges[-1] in came:
        edges.append(came[edges[-1]])
    edges.reverse()
    nodes = [src[edges[0]]] + [dst[e] for e in edges]
    return Route(nodes, g.pos[nodes].copy(), sum(length[e] for e in edges), best[last])

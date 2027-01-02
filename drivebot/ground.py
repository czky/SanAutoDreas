"""What the roads are really like: ground height, surface and obstacles in cells of half a metre.

Built once from the game's collision files, for everything within REACH of a
road. Where roads cross above each other, each level has its own cells. This
is map knowledge like the road graph; while driving, the only thing that says
where the car is remains the radar.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import BUILD_DIR, GAME_DIR
from .gamemap import Archive, collision_models, parked_cars, placements
from .paths import RoadGraph, load_graph

CELL = 0.5                   # metres
TILE = 64                    # cells per tile side: 32 m
SIDE = 6144                  # metres covered, centred on the map: 192 tiles
TILES = int(SIDE / CELL / TILE)
REACH = 22.0                 # metres from the middle of a road
LEVELS, LEVEL_GAP = 3, 3.5   # roads above each other, at least this far apart in height
HEIGHT = 50.0                # stored height units per metre
WINDOW = 10.0                # metres the road graph's heights may be wrong: some ramps are off by 9
LOW, HIGH = 0.35, 1.5        # an obstacle is something solid between these heights above the ground
WIDE = 2.0                   # ...unless it is a road surface at least this wide: where two overlap, cars drive on the upper one
RAISED = ("traincross1", "traincross2")      # level crossing barriers: lying across the road in the files, up in the game unless a train comes
NOTHING, ROAD, PAVEMENT, SOFT, OBSTACLE, PARKED = range(6)
BLOCK = 6                    # tiles per side worked on at once

# Surface materials by number in data/surfinfo.dat.
_KIND = np.full(256, SOFT, np.uint8)
_KIND[[0, 1, 2, 3, 7, 8, 21, 25, 26]] = ROAD       # tarmac, concrete, hard ground, dirt tracks
_KIND[[4, 5]] = PAVEMENT
_KIND[34:] = PAVEMENT                              # walls, wood, metal...: hard, but not meant for driving


def _under(at: tuple[int, int]) -> dict[int, list[float]]:
    """Heights of all surfaces at the road nodes of one block, by node."""
    lo = np.array(at) * TILE * CELL - SIDE / 2
    hi = lo + BLOCK * TILE * CELL
    pos = _w["nodes"]
    mine = np.flatnonzero(((pos[:, :2] >= lo) & (pos[:, :2] < hi)).all(axis=1))
    if not len(mine):
        return {}
    tri = _triangles(lo, hi)[0]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(area) > 1e-3
    a, b, c, area = a[ok], b[ok], c[ok], area[ok]
    out = {}
    for n in mine:
        x, y, z = pos[n]
        u = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / area
        v = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / area
        hit = (u >= 0) & (v >= 0) & (u + v <= 1)
        h = (u * a[:, 2] + v * b[:, 2] + (1 - u - v) * c[:, 2])[hit]
        out[int(n)] = sorted({round(float(q), 1) for q in h if abs(q - z) < WINDOW})
    return out


def true_heights(g: RoadGraph, under: dict[int, list[float]]) -> np.ndarray:
    """Node heights moved onto the ground. Where several surfaces lie above each other and the
    graph's height fits none of them, the one that continues the road from its neighbours wins."""
    z = g.pos[:, 2].astype(np.float64)
    sure = np.zeros(len(z), bool)
    for n, found in under.items():
        if found:
            best = min(found, key=lambda h: abs(h - z[n]))
            sure[n] = abs(best - z[n]) < 1.0 or found[-1] - found[0] < 1.0
            if sure[n]:
                z[n] = best
    beside: dict[int, list[int]] = {}
    for a, b in zip(g.src.tolist(), g.dst.tolist()):
        beside.setdefault(a, []).append(b)
        beside.setdefault(b, []).append(a)
    left = [n for n, found in under.items() if found and not sure[n]]
    while left:
        later = []
        for n in left:
            known = [z[m] for m in beside.get(n, ()) if sure[m]]
            if known:
                z[n] = min(under[n], key=lambda h: min(abs(h - k) for k in known))
                sure[n] = True
            else:
                later.append(n)
        if len(later) == len(left):
            break
        left = later
    return z.astype(np.float32)


def road_points(g: RoadGraph, z: np.ndarray) -> np.ndarray:
    """(N, 4): a point for every metre of road, and how many other roads run underneath."""
    pos = np.column_stack([g.pos[:, :2], z])
    a, b = pos[g.src], pos[g.dst]
    n = np.maximum(1, np.ceil(g.length)).astype(int)
    edge = np.repeat(np.arange(len(n)), n)
    f = (np.arange(len(edge)) - np.repeat(np.cumsum(n) - n, n)) / n[edge]
    pts = a[edge] + (b[edge] - a[edge]) * f[:, None]
    # roads below: for each coarse cell, the distinct heights found around it
    size, k = 8.0, {}
    cells = np.floor(pts[:, :2] / size).astype(int)
    for (i, j), z in zip(map(tuple, cells), pts[:, 2].tolist()):
        k.setdefault((i, j), set()).add(round(z))
    level, known = np.zeros(len(pts), int), {}
    for row, ((i, j), z) in enumerate(zip(map(tuple, cells), pts[:, 2].tolist())):
        key = (i, j, round(z))
        if key not in known:
            around = sorted({h for di in (-1, 0, 1) for dj in (-1, 0, 1) for h in k.get((i + di, j + dj), ())})
            count, last = 0, None
            for h in around:
                if h <= z - LEVEL_GAP and (last is None or h - last >= LEVEL_GAP):
                    count, last = count + 1, h
            known[key] = min(count, LEVELS - 1)
        level[row] = known[key]
    return np.column_stack([pts, level])


_w: dict = {}


def _init(road: np.ndarray | None = None) -> None:
    archive = Archive(GAME_DIR / "models" / "gta3.img")
    models = collision_models(archive)
    placed = [p for p in placements(GAME_DIR, archive) if p.model in models and p.model not in RAISED and len(models[p.model].triangles)]
    _w.update(models=models, placed=placed, at=np.array([p.pos for p in placed]), cars=parked_cars(archive),
              reach=np.array([models[p.model].radius for p in placed]), road=road,
              nodes=load_graph(GAME_DIR / "data" / "Paths", with_ground=False).pos)


def _triangles(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World triangles that touch the rectangle lo..hi, and their kinds."""
    near = np.flatnonzero((np.abs(_w["at"][:, :2] - (lo + hi) / 2) < (hi - lo) / 2 + _w["reach"][:, None]).all(axis=1))
    tris, kinds = [np.zeros((0, 3, 3))], [np.zeros(0, np.uint8)]
    for i in near:
        p = _w["placed"][i]
        m = _w["models"][p.model]
        t = m.triangles @ p.rotation.T + p.pos
        ok = ((t[:, :, :2].max(axis=1) >= lo) & (t[:, :, :2].min(axis=1) <= hi)).all(axis=1)
        tris.append(t[ok]); kinds.append(_KIND[m.material[ok]])
    return np.concatenate(tris), np.concatenate(kinds)


def _samples(tri: np.ndarray, kind: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """Points all over the triangles, at most 0.35 m apart along their edges, inside the rectangle lo..hi."""
    # start from the corner opposite the longest edge, so that slivers take few points
    across = np.linalg.norm(np.roll(tri, -1, axis=1) - np.roll(tri, -2, axis=1), axis=2)
    first = across.argmax(axis=1)
    rows = np.arange(len(tri))
    tri = np.stack([tri[rows, (first + k) % 3] for k in range(3)], axis=1)
    steps = np.ceil(np.linalg.norm(tri[:, 1:] - tri[:, :1], axis=2) / 0.35).astype(int).clip(1, None)
    steps = np.ceil(2 ** (np.ceil(np.log2(steps) * 2) / 2)).astype(int)       # few different values, so few rounds
    for n, m in np.unique(steps, axis=0):
        i, j = np.meshgrid(np.arange(n + 1) / n, np.arange(m + 1) / m, indexing="ij")
        keep = i + j <= 1.0 + 1e-9
        u, v = i[keep][:, None], j[keep][:, None]
        which = np.flatnonzero((steps == (n, m)).all(axis=1))
        for part in np.array_split(which, max(1, len(which) * len(u) // 4_000_000)):
            t = tri[part]
            p = (t[:, None, 0] + u * (t[:, None, 1] - t[:, None, 0]) + v * (t[:, None, 2] - t[:, None, 0])).reshape(-1, 3)
            k = np.repeat(kind[part], len(u))
            inside = ((p[:, :2] >= lo) & (p[:, :2] < hi)).all(axis=1)
            yield p[inside], k[inside]


def _block(at: tuple[int, int]):
    """Tiles of one block: a list of (level, row, column, heights, kinds)."""
    bx, by = at
    lo = np.array([bx, by]) * TILE * CELL - SIDE / 2
    n = BLOCK * TILE
    hi = lo + n * CELL
    road = _w["road"]
    road = road[((road[:, :2] > lo - REACH) & (road[:, :2] < hi + REACH)).all(axis=1)]
    if not len(road):
        return []
    tri, kind = _triangles(lo, hi)
    # only what is near a road, at about its height
    rough = np.zeros((n // 8 + 1,) * 2, np.uint8) + 1
    c = np.floor((road[:, :2] - lo) / CELL / 8).astype(int).clip(0, n // 8)
    rough[c[:, 1], c[:, 0]] = 0
    away = cv2.distanceTransform(rough, cv2.DIST_L2, 5) * CELL * 8
    low, high = tri.min(axis=1), tri.max(axis=1)
    c = np.floor(((low + high)[:, :2] / 2 - lo) / CELL / 8).astype(int).clip(0, n // 8)
    spread = np.linalg.norm((high - low)[:, :2], axis=1) / 2
    outside = np.linalg.norm(((low + high)[:, :2] / 2 - (lo + hi) / 2).clip(-1e9, 1e9), axis=1) > (hi - lo)[0] / 2
    ok = (outside | (away[c[:, 1], c[:, 0]] < REACH + spread + 12.0)) & (low[:, 2] < road[:, 2].max() + 12) & (high[:, 2] > road[:, 2].min() - 12)
    tri, kind = tri[ok], kind[ok]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.maximum(np.linalg.norm(normal, axis=1), 1e-9)
    flat = np.abs(normal[:, 2]) > 0.6 * size
    wide = flat & (kind == ROAD) & (size > WIDE * np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(axis=1))
    points = list(_samples(tri, kind + 16 * flat.astype(np.uint8) + 32 * wide.astype(np.uint8), lo, hi))
    out, pad = [], int(REACH / CELL)
    for level in range(LEVELS):
        mine = road[road[:, 3] == level]
        if not len(mine):
            continue
        # height of the nearest road, for every cell within reach of one
        mask, high = np.ones((n + 2 * pad,) * 2, np.uint8), np.zeros((n + 2 * pad,) * 2, np.float32)
        c = np.floor((mine[:, :2] - lo) / CELL).astype(int) + pad
        ok = ((c >= 0) & (c < n + 2 * pad)).all(axis=1)
        mask[c[ok, 1], c[ok, 0]], high[c[ok, 1], c[ok, 0]] = 0, mine[ok, 2]
        if mask.all():
            continue
        dist, label = cv2.distanceTransformWithLabels(mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        by_label = np.zeros(label.max() + 1, np.float32)
        by_label[label[mask == 0]] = high[mask == 0]
        ref = by_label[label][pad:-pad, pad:-pad].ravel()
        within = (dist[pad:-pad, pad:-pad] <= REACH / CELL).ravel()
        best = np.full(n * n, np.iinfo(np.int64).max)
        cells = []
        for p, k in points:
            c = np.floor((p[:, :2] - lo) / CELL).astype(np.int64).clip(0, n - 1)
            c = c[:, 1] * n + c[:, 0]
            cells.append(c)
            z = np.round(p[:, 2] * HEIGHT).astype(np.int64)
            gap = np.abs(z - np.round(ref[c] * HEIGHT).astype(np.int64))
            use = (k >= 16) & within[c] & (gap < WINDOW * HEIGHT)
            np.minimum.at(best, c[use], (gap[use] << 32) | ((z[use] + 30000) << 8) | (k[use] & 15))
        ground = best < np.iinfo(np.int64).max
        z = np.where(ground, ((best >> 8) & 0xFFFFFF) - 30000, np.round(ref * HEIGHT)).astype(np.int64)
        kind_of = np.where(ground, best & 15, NOTHING).astype(np.uint8)
        for _ in range(3):                         # up to three road surfaces on top of each other
            top = z.copy()
            for (p, k), c in zip(points, cells):
                h = np.round(p[:, 2] * HEIGHT).astype(np.int64)
                use = (k >= 32) & ground[c] & (h - z[c] > LOW * HEIGHT) & (h - z[c] < HIGH * HEIGHT)
                np.maximum.at(top, c[use], h[use])
            if (top == z).all():
                break
            kind_of[top > z] = ROAD
            z = top
        for (p, k), c in zip(points, cells):
            above = p[:, 2] - z[c] / HEIGHT
            kind_of[c[within[c] & (above > LOW) & (above < HIGH)]] = OBSTACLE
        kind_of[~within] = NOTHING
        cars = _w["cars"]
        for x, y, cz, heading in cars[((cars[:, :2] > lo) & (cars[:, :2] < hi)).all(axis=1)]:
            a, b = np.meshgrid(np.arange(-1.1, 1.2, 0.3), np.arange(-2.5, 2.6, 0.3))
            px, py = x + a * np.cos(heading) - b * np.sin(heading), y + a * np.sin(heading) + b * np.cos(heading)
            c = (np.floor((py - lo[1]) / CELL).astype(int).clip(0, n - 1) * n + np.floor((px - lo[0]) / CELL).astype(int).clip(0, n - 1)).ravel()
            kind_of[c[within[c] & (np.abs(z[c] / HEIGHT - cz) < 2.5) & (kind_of[c] != NOTHING)]] = PARKED
        z, kind_of = z.reshape(n, n), kind_of.reshape(n, n)
        for r in range(BLOCK):
            for q in range(BLOCK):
                part = np.s_[r * TILE:(r + 1) * TILE, q * TILE:(q + 1) * TILE]
                if kind_of[part].any():
                    out.append((level, by + r, bx + q, z[part].astype(np.int16), kind_of[part]))
    return out


def build(folder: Path = BUILD_DIR) -> None:
    began = time.perf_counter()
    jobs = [(x, y) for x in range(0, TILES, BLOCK) for y in range(0, TILES, BLOCK)]
    index, high, kind = np.full((LEVELS, TILES, TILES), -1, np.int32), [], []
    graph, under = load_graph(GAME_DIR / "data" / "Paths", with_ground=False), {}
    with ProcessPoolExecutor(initializer=_init) as pool:
        for part in pool.map(_under, jobs):
            under |= part
    z = true_heights(graph, under)
    np.save(folder / "ground_nodes.npy", z)
    with ProcessPoolExecutor(initializer=_init, initargs=(road_points(graph, z),)) as pool:
        for tiles in pool.map(_block, jobs):
            for level, r, c, z, k in tiles:
                index[level, r, c] = len(high)
                high.append(z); kind.append(k)
    np.save(folder / "ground_index.npy", index)
    np.save(folder / "ground_height.npy", np.stack(high))
    np.save(folder / "ground_kind.npy", np.stack(kind))
    print(f"ground map: {len(high)} tiles in {time.perf_counter() - began:.0f} s")


class Ground:
    """Looks up the ground map. Cells are found by position and the height of the road meant."""

    def __init__(self, folder: Path = BUILD_DIR):
        self._index = np.load(folder / "ground_index.npy")
        self._high = np.load(folder / "ground_height.npy", mmap_mode="r")
        self._kind = np.load(folder / "ground_kind.npy", mmap_mode="r")
        self.node_z = np.load(folder / "ground_nodes.npy")          # height of every road node, corrected

    def at(self, x, y, z) -> tuple[np.ndarray, np.ndarray]:
        """(height, kind) at each point; z picks the level. Unknown places have kind NOTHING and height z."""
        x, y, z = np.broadcast_arrays(*(np.asarray(v, np.float64) for v in (x, y, z)))
        cx, cy = np.floor((x + SIDE / 2) / CELL).astype(int), np.floor((y + SIDE / 2) / CELL).astype(int)
        ok = (cx >= 0) & (cy >= 0) & (cx < TILES * TILE) & (cy < TILES * TILE)
        cx, cy = np.where(ok, cx, 0), np.where(ok, cy, 0)
        height, kind = z.copy(), np.zeros(x.shape, np.uint8)
        gap = np.full(x.shape, WINDOW + 1.0)
        for level in range(LEVELS):
            tile = np.where(ok, self._index[level, cy // TILE, cx // TILE], -1)
            have = tile >= 0
            if not have.any():
                continue
            t, r, c = tile[have], cy[have] % TILE, cx[have] % TILE
            h, k = self._high[t, r, c] / HEIGHT, self._kind[t, r, c]
            better = (k != NOTHING) & (np.abs(h - z[have]) < gap[have])
            where = np.flatnonzero(have)[better]
            height.flat[where], kind.flat[where], gap.flat[where] = h[better], k[better], np.abs(h - z[have])[better]
        return height, kind


def load_ground() -> Ground | None:
    return Ground() if (BUILD_DIR / "ground_index.npy").exists() else None


if __name__ == "__main__":
    build()

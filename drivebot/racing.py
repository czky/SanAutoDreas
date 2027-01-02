"""The racing line inside the real road: wide in, close at the apex, wide out.

The line behaves like a flexible rod in a tube. The tube is what the ground
map says can be driven on: no kerbs, posts, railings or parked cars, with
`margin` to spare on both sides. The rod is relaxed a little, the tube is
measured again around its new place, and so on until it has settled.
"""
from __future__ import annotations

import numpy as np

from .ground import CELL, NOTHING, OBSTACLE, PARKED, ROAD, Ground

LOOK = 0.5           # metres between samples to the side
MOVE = 2.0           # metres the line may move sideways per round
STEP_UP = 0.13       # metres of height between two side samples that count as a kerb, on top of a slope
SLOPE = 0.25
SOLID = 0.9          # metres more to spare from walls, posts and parked cars than from a kerb


def spaced(pts: np.ndarray, step: float) -> np.ndarray:
    """The same path with a point every `step` metres; extra columns are interpolated."""
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts[:, :2], axis=0).T))])
    s = np.linspace(0.0, dist[-1], max(3, int(dist[-1] / step) + 1))
    return np.stack([np.interp(s, dist, pts[:, k]) for k in range(pts.shape[1])], axis=1)


def _normals(p: np.ndarray) -> np.ndarray:
    d = np.gradient(p[:, :2], axis=0)
    return np.stack([-d[:, 1], d[:, 0]], axis=1) / np.maximum(np.hypot(d[:, 0], d[:, 1])[:, None], 1e-9)


def smooth(v: np.ndarray, half: int) -> np.ndarray:
    return np.convolve(np.pad(v, half, "edge"), np.ones(2 * half + 1) / (2 * half + 1), "valid")


def least(v: np.ndarray, half: int) -> np.ndarray:
    """Running minimum over `half` neighbours each way."""
    w = np.pad(v, half, "edge")
    return np.min([w[i:i + len(v)] for i in range(2 * half + 1)], axis=0)


def room(ground: Ground, p: np.ndarray, z: np.ndarray, left: np.ndarray, far: float) -> tuple[np.ndarray, np.ndarray]:
    """Free metres to the left and right of every point, up to `far`. Negative: off the road, by that much at least."""
    reach = int(np.ceil((far + SOLID) / LOOK))
    k = np.arange(-reach, reach + 1)
    at = p[:, None, :2] + left[:, None] * (k * LOOK)[None, :, None]
    high, kind = ground.at(at[..., 0], at[..., 1], z[:, None])
    good = kind == ROAD
    # Bridges and ramps may be made of something else: then whatever the line itself runs on is the road.
    mid = len(k) // 2
    own = kind[:, mid]
    odd = ~np.isin(own, (ROAD, NOTHING, OBSTACLE, PARKED))
    flat = np.abs(np.diff(high, axis=1)) < STEP_UP + SLOPE * LOOK
    out = []
    for sign in (1, -1):
        side = good[:, mid::sign]
        step = (flat[:, mid:] if sign > 0 else flat[:, :mid][:, ::-1])
        ok = side.copy()
        ok[:, 1:] &= step
        run = np.cumprod(ok, axis=1).sum(axis=1)
        clear = np.cumprod(~np.isin(kind[:, mid::sign], (OBSTACLE, PARKED)), axis=1).sum(axis=1)
        out.append(np.minimum(np.minimum(run - 0.5, np.where(clear > reach, np.inf, clear - 0.5 - SOLID / LOOK)) * LOOK, far))
    lost = own != ROAD
    if lost.any():
        # Not on the road here: point to the nearest road on either side.
        for i in np.flatnonzero(lost & ~odd):
            there = np.flatnonzero(good[i])
            if len(there):
                to = k[there[np.abs(k[there]).argmin()]] * LOOK
                out[0][i], out[1][i] = (far, -abs(to)) if to > 0 else (-abs(to), far)
        out[0][odd] = out[1][odd] = 0.0
    return out[0], out[1]


def heights(ground: Ground, p: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Height of the ground along a path, smoothed over about a car's length."""
    high, kind = ground.at(p[:, 0], p[:, 1], z)
    known = np.flatnonzero((kind != NOTHING) & (kind != OBSTACLE))
    if len(known) < 2:
        return z
    return smooth(np.interp(np.arange(len(p)), known, high[known]), 1)


def _relax(p: np.ndarray, left: np.ndarray, low: np.ndarray, high: np.ndarray, weight: np.ndarray, rounds: int) -> np.ndarray:
    """Spreads the bending of p + left * a as evenly as low <= a <= high allows. Returns a."""
    a = np.clip(np.zeros(len(p)), low, high)
    a[:1] = 0.0                       # the far end is free to move sideways: pinned, it could be next to a post
    for _ in range(rounds):
        q = p + left * a[:, None]
        bend = np.zeros_like(q)
        bend[1:-1] = (q[:-2] - 2 * q[1:-1] + q[2:]) * weight[1:-1, None]
        force = np.zeros_like(q)
        force[1:-1] = bend[:-2] - 2 * bend[1:-1] + bend[2:]
        force[0], force[-1] = 0.0, bend[-2]
        a = np.clip(a - (force * left).sum(axis=1) / 12, low, high)
        a[:1] = 0.0
    return a


def race_line(ground: Ground, lane: np.ndarray, margin: float, step: float) -> np.ndarray:
    """`lane` is (M, 4+): x, y, speed cap, height, spaced anyhow. Returns rows of the same kind, `step` apart."""
    pts = spaced(lane[:, :4], step)
    pts[:, 3] = heights(ground, pts, pts[:, 3])
    for spacing, turns, rounds in ((12.0, 6, 120), (6.0, 6, 150), (4.0, 4, 150), (step, 3, 150)):
        pts = spaced(pts, spacing)
        if len(pts) < 8:
            return spaced(pts, step)
        near = int(np.ceil(2.5 / spacing))
        for _ in range(turns):
            left = _normals(pts)
            # a post is no wider than a cell of the map: miss none, and keep the worst nearby
            fine = spaced(np.column_stack([pts, np.arange(len(pts))]), CELL)
            to_left, to_right = room(ground, fine, fine[:, 3], _normals(fine), MOVE + margin)
            who = np.round(fine[:, 4]).astype(int)
            lo_l, lo_r = np.full(len(pts), 99.0), np.full(len(pts), 99.0)
            np.minimum.at(lo_l, who, to_left); np.minimum.at(lo_r, who, to_right)
            high, low = smooth(least(lo_l, near), near) - margin, margin - smooth(least(lo_r, near), near)
            tight = low > high                       # narrower than the car needs: keep to the middle
            low[tight] = high[tight] = ((low + high) / 2)[tight]
            low, high = np.clip(low, -MOVE, MOVE), np.clip(high, -MOVE, MOVE)
            a = _relax(pts[:, :2], left, low, high, np.ones(len(pts)), rounds)
            pts[:, :2] += left * a[:, None]
            pts = spaced(pts, spacing)
            pts[:, 3] = heights(ground, pts, pts[:, 3])
    return pts

"""Finds the player on the map from the on-screen radar. Pixels in, position out.

The HUD draws the radar in a 640 x 448 layout stretched to the window, so the
disc is an ellipse on screen. Inside it the game draws the same radar tiles
that `radar.build_map` stitches, centred on the player, rotated so the camera
looks up, and scaled so the disc edge is `range` metres away (180 on foot, up
to 350 at speed in a vehicle). A white "N" on the rim marks north.

Steps: crop the radar, read the rotation from the N marker, warp the disc to a
north-up patch at map scale, and match it against the map.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .radar import MAP_PX, WORLD_MAX, WORLD_MIN

# Radar rectangle in the HUD's 640 x 448 layout.
HUD_W, HUD_H = 640.0, 448.0
RADAR_LEFT, RADAR_WIDTH = 40.0, 94.0
RADAR_BOTTOM_GAP, RADAR_HEIGHT = 28.0, 76.0
CROP_EXTENT = 1.3            # crop half-size in radar radii, to include the rim and the N marker

METRES_PER_PX = (WORLD_MAX - WORLD_MIN) / MAP_PX
RANGE_ON_FOOT, RANGE_MAX = 180.0, 350.0
USABLE_RADIUS = 0.90         # the black rim covers the disc beyond about 0.95
CENTRE_HOLE = 0.20           # player arrow, and any icon drawn on the player
PAD = 100                    # map border in px so matches near the coast stay inside the image
NORTH_SIZE = 14.5            # the N sprite's drawn size in HUD units (measured: best match over 40 frames)
ARROW_SIZE = 9.5             # the player arrow's drawn size in HUD units (best fit over 50 frames)
ARROW_BIAS = math.radians(-1.1)   # constant offset of the arrow reading in those frames
ARROW_MIN_SCORE = 0.5
NORTH_MIN_SCORE = 0.5        # real markers score 0.67 and up
GOOD_SCORE = 0.75            # below this the rotation is suspect: an icon may be covering the N marker
COARSE = 3                   # map shrink factor for the search without a known rotation
MIN_STD = 0.03               # least brightness spread (0..1 scale) a map area needs to be matchable


@dataclass
class Geometry:
    """Radar ellipse in crop pixels: centre and semi-axes."""
    cx: float
    cy: float
    ax: float
    ay: float


@dataclass
class Fix:
    x: float            # world metres
    y: float
    heading: float      # camera heading, radians, 0 = north, counter-clockwise
    range: float        # radar range that matched, metres
    score: float        # match quality, -1..1
    facing: float | None = None   # where the player or their car points, same convention


def geometry_for(frame_w: int, frame_h: int) -> tuple[tuple[int, int, int, int], Geometry]:
    """Crop rectangle (left, top, right, bottom) in the frame, and the ellipse inside it."""
    sx, sy = frame_w / HUD_W, frame_h / HUD_H
    ax, ay = RADAR_WIDTH * sx / 2, RADAR_HEIGHT * sy / 2
    cx = RADAR_LEFT * sx + ax
    cy = frame_h - RADAR_BOTTOM_GAP * sy - ay
    left = max(0, int(cx - ax * CROP_EXTENT))
    top = max(0, int(cy - ay * CROP_EXTENT))
    right = min(frame_w, int(math.ceil(cx + ax * CROP_EXTENT)))
    bottom = min(frame_h, int(math.ceil(cy + ay * CROP_EXTENT)))
    return (left, top, right, bottom), Geometry(cx - left, cy - top, ax, ay)


def radar_crop(frame: np.ndarray) -> tuple[np.ndarray, Geometry]:
    (left, top, right, bottom), geom = geometry_for(frame.shape[1], frame.shape[0])
    return frame[top:bottom, left:right], geom


def _unit_disc(crop: np.ndarray, geom: Geometry, px_per_unit: float, extent: float) -> np.ndarray:
    """The radar resampled so that it is a circle: `px_per_unit` pixels per radar radius."""
    size = int(round(2 * extent * px_per_unit))
    m = np.float32([[geom.ax / px_per_unit, 0, geom.cx - geom.ax * extent],
                    [0, geom.ay / px_per_unit, geom.cy - geom.ay * extent]])
    return cv2.warpAffine(crop, m, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def north_angle(crop: np.ndarray, geom: Geometry, sprite: np.ndarray) -> float | None:
    """Camera heading in radians (0 = north, counter-clockwise), from the N marker.

    The game draws its "N" sprite upright on the rim, at the direction of north.
    Its angle clockwise from the top of the radar equals the camera heading.
    Matching the sprite itself tells it apart from other icons that sit on the
    rim when their target is off the radar.
    """
    w = int(round(NORTH_SIZE * geom.ax / (RADAR_WIDTH / 2)))
    h = int(round(NORTH_SIZE * geom.ay / (RADAR_HEIGHT / 2)))
    templ = cv2.cvtColor(cv2.resize(sprite, (w, h), interpolation=cv2.INTER_AREA)[..., :3],
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
    score = cv2.matchTemplate(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32),
                              templ, cv2.TM_CCOEFF_NORMED)
    yy, xx = np.mgrid[0:score.shape[0], 0:score.shape[1]]
    radius = np.hypot((xx + w / 2 - geom.cx) / geom.ax, (yy + h / 2 - geom.cy) / geom.ay)
    score[(radius < 0.9) | (radius > 1.1)] = -1.0
    x, y, best = _peak(score)
    if best < NORTH_MIN_SCORE:
        return None
    return math.atan2((x + w / 2 - geom.cx) / geom.ax, -(y + h / 2 - geom.cy) / geom.ay)


_ARROW_STEP = 5      # degrees between arrow templates


def arrow_templates(sprite: np.ndarray, geom: Geometry, size: float = ARROW_SIZE):
    """The player arrow as the game draws it at every rotation, for one radar geometry.

    Returns (list of (grey template, mask), left, top): the templates are
    rendered at the radar centre's exact sub-pixel position, and (left, top)
    is where they sit in the crop.
    """
    sx, sy = geom.ax / (RADAR_WIDTH / 2), geom.ay / (RADAR_HEIGHT / 2)   # screen px per HUD unit
    half = int(math.ceil(size * max(sx, sy) / 2)) + 1
    side = 2 * half + 1
    left, top = int(round(geom.cx)) - half, int(round(geom.cy)) - half
    up = 3
    big = cv2.GaussianBlur(cv2.resize(sprite, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
                           .astype(np.float32), (0, 0), 1.0)
    per_unit = big.shape[0] / size                  # sprite px per HUD unit
    c = (big.shape[0] - 1) / 2
    out = []
    for deg in range(0, 360, _ARROW_STEP):
        t = math.radians(deg)
        # The game stretches the sprite to the screen first and then turns it
        # rigidly (measured: the other order leaves a 2.4 degree wobble).
        # crop pixel -> undo the rotation -> undo the stretch -> sprite pixel
        rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        a = np.diag([per_unit / sx, per_unit / sy]) @ rot
        b = np.array([c, c]) - a @ np.array([geom.cx - left, geom.cy - top])
        img = cv2.warpAffine(big, np.hstack([a, b[:, None]]).astype(np.float32), (side, side),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        grey = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY) / 255.0
        out.append((grey.astype(np.float32), (img[..., 3] > 100).astype(np.float32)))
    return out, left, top


def arrow_angle(crop: np.ndarray, templates, near: float | None = None) -> float | None:
    """Player heading relative to the camera, radians, counter-clockwise positive.

    The arrow at the radar centre is the game's own sprite, turned by the
    difference between where the player faces and where the camera looks. Given
    the angle it had a moment ago (`near`), only similar ones are tried.
    """
    bank, left, top = templates
    side, pad = bank[0][0].shape[0], 1
    area = crop[top - pad:top + side + pad, left - pad:left + side + pad]
    if area.shape[:2] != (side + 2 * pad, side + 2 * pad):
        return None
    grey = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    n = len(bank)
    tried = range(n)
    if near is not None:
        middle = round(math.degrees(near + ARROW_BIAS) / _ARROW_STEP)
        tried = [(middle + k) % n for k in range(-5, 6)]
    scores = np.full(n, -1.0)
    for k in tried:
        scores[k] = masked_zncc(grey, *bank[k]).max()
    i = int(scores.argmax())
    if near is not None and (scores[i] < 0.8 or i in (tried[0], tried[-1])):
        return arrow_angle(crop, templates)           # it moved further than expected
    if scores[i] < ARROW_MIN_SCORE:
        return None
    lo, hi = scores[i - 1], scores[(i + 1) % len(scores)]
    d = lo - 2 * scores[i] + hi
    frac = 0.0 if d >= 0 else float(np.clip(0.5 * (lo - hi) / d, -0.5, 0.5))
    return math.remainder(math.radians((i + frac) * _ARROW_STEP) - ARROW_BIAS, math.tau)


def north_up_patch(crop: np.ndarray, geom: Geometry, heading: float, radar_range: float,
                   metres_per_px: float = METRES_PER_PX) -> np.ndarray:
    """The radar disc as a square patch with north up, at the given map scale."""
    half = int(math.ceil(radar_range / metres_per_px))
    size = 2 * half + 1
    k = metres_per_px / radar_range          # radar radii per patch pixel
    cos_h, sin_h = math.cos(heading), math.sin(heading)
    # patch (u, v) from its centre -> crop pixel; see the module docstring for the rotation.
    a = np.float32([[geom.ax * k * cos_h, -geom.ax * k * sin_h],
                    [geom.ay * k * sin_h, geom.ay * k * cos_h]])
    t = np.float32([geom.cx, geom.cy]) - a @ np.float32([half, half])
    blur = max(0.0, 0.5 * (geom.ax * k) - 0.3)   # mild anti-alias when shrinking
    src = cv2.GaussianBlur(crop, (0, 0), blur) if blur > 0.3 else crop
    return cv2.warpAffine(src, np.hstack([a, t[:, None]]), (size, size),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def _disc_mask(size: int) -> np.ndarray:
    c = (size - 1) / 2
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(xx - c, yy - c) / c
    return ((r < USABLE_RADIUS) & (r > CENTRE_HOLE)).astype(np.float32)


def masked_zncc(image: np.ndarray, templ: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero-mean normalised cross-correlation of the masked template at every offset.

    Invariant to brightness and contrast changes, so the green tint the game
    lays over gang territory does not matter.
    """
    n = float(mask.sum())
    t0 = (templ - float((templ * mask).sum()) / n) * mask
    num = cv2.matchTemplate(image, t0, cv2.TM_CCORR)
    s1 = cv2.matchTemplate(image, mask, cv2.TM_CCORR)
    s2 = cv2.matchTemplate(image * image, mask, cv2.TM_CCORR)
    var = s2 - s1 * s1 / n
    # Featureless places (open sea) have no variance to normalise by; they
    # cannot be matched, so score them as the worst case instead of dividing.
    flat = var < n * MIN_STD ** 2
    score = num / np.sqrt(np.where(flat, 1.0, var) * max(float((t0 * t0).sum()), 1e-6))
    score[flat] = -1.0
    return score


def _peak(score: np.ndarray) -> tuple[float, float, float]:
    """Best offset (x, y) with sub-pixel refinement, and its score."""
    y, x = np.unravel_index(int(np.argmax(score)), score.shape)
    best = float(score[y, x])

    def refine(lo, mid, hi):
        d = lo - 2 * mid + hi
        return 0.0 if d >= 0 else float(np.clip(0.5 * (lo - hi) / d, -0.5, 0.5))

    dx = refine(score[y, x - 1], best, score[y, x + 1]) if 0 < x < score.shape[1] - 1 else 0.0
    dy = refine(score[y - 1, x], best, score[y + 1, x]) if 0 < y < score.shape[0] - 1 else 0.0
    return x + dx, y + dy, best


class Localizer:
    def __init__(self, map_bgr: np.ndarray, north_sprite: np.ndarray, centre_sprite: np.ndarray):
        """The arguments are build/map.png, build/north.png and build/centre.png (sprites as BGRA)."""
        self._north = north_sprite
        self._centre = centre_sprite
        self._arrows: dict[tuple, tuple] = {}
        gray = cv2.cvtColor(map_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        sea = float(np.median(gray[:8, :8]))     # the map corners are open sea
        self._map = cv2.copyMakeBorder(gray, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=sea)
        self._masks: dict[int, np.ndarray] = {}
        self._small = cv2.resize(self._map, None, fx=1 / COARSE, fy=1 / COARSE, interpolation=cv2.INTER_AREA)

    def _score_map(self, image: np.ndarray, patch: np.ndarray) -> np.ndarray:
        mask = self._masks.setdefault(patch.shape[0], _disc_mask(patch.shape[0]))
        return masked_zncc(image, cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0, mask)

    def _window(self, x: float, y: float, half: int) -> tuple[int, int, int, int]:
        """Part of the padded map within `half` pixels of a world position."""
        col = int((x - WORLD_MIN) / METRES_PER_PX) + PAD
        row = int((WORLD_MAX - y) / METRES_PER_PX) + PAD
        size = self._map.shape[0]
        return max(0, col - half), max(0, row - half), min(size, col + half + 1), min(size, row + half + 1)

    def _search(self, crop, geom, headings, ranges, near=None, search_m: float = 150.0) -> Fix | None:
        """Best match over the given rotations and ranges, around `near` (x, y) or on the whole map."""
        best: Fix | None = None
        for heading in headings:
            for rng in ranges:
                patch = north_up_patch(crop, geom, heading, rng)
                size, (x0, y0), image = patch.shape[0], (0, 0), self._map
                if near is not None:
                    x0, y0, x1, y1 = self._window(*near, size // 2 + int(search_m / METRES_PER_PX))
                    if min(x1 - x0, y1 - y0) < size:
                        continue
                    image = self._map[y0:y1, x0:x1]
                px, py, score = _peak(self._score_map(image, patch))
                if best is None or score > best.score:
                    col, row = x0 + px + (size - 1) / 2 - PAD, y0 + py + (size - 1) / 2 - PAD
                    best = Fix(float(WORLD_MIN + (col + 0.5) * METRES_PER_PX),
                               float(WORLD_MAX - (row + 0.5) * METRES_PER_PX), heading, rng, score)
        return best

    def _zoom(self, crop, geom, fix: Fix, step: float = 4.0) -> Fix:
        """Sharpens the range between the steps tried, and the position with it."""
        sides = [self._search(crop, geom, [fix.heading], (fix.range + d,), (fix.x, fix.y), 15.0) for d in (-step, step)]
        if None in sides or max(s.score for s in sides) >= fix.score:
            better = max((s for s in sides if s is not None), key=lambda s: s.score, default=fix)
            return better if better.score > fix.score else fix
        lo, hi = sides
        t = 0.5 * (lo.score - hi.score) / (lo.score - 2 * fix.score + hi.score)        # peak of a parabola, -0.5..0.5
        end = hi if t > 0 else lo
        fix.x += abs(t) * (end.x - fix.x)
        fix.y += abs(t) * (end.y - fix.y)
        fix.range += t * step
        return fix

    def _find_rotation(self, crop, geom) -> Fix | None:
        """Position and rotation with no help from the N marker or an earlier fix, for a slow or parked car."""
        found = []
        for deg in range(0, 360, 6):
            patch = north_up_patch(crop, geom, math.radians(deg), RANGE_ON_FOOT, METRES_PER_PX * COARSE)
            px, py, score = _peak(self._score_map(self._small, patch))
            col, row = ((v + (patch.shape[0] - 1) / 2 + 0.5) * COARSE - PAD for v in (px, py))
            found.append((score, deg, WORLD_MIN + col * METRES_PER_PX, WORLD_MAX - row * METRES_PER_PX))
        best = None
        for _, deg, x, y in sorted(found, reverse=True)[:8]:
            fix = self._search(crop, geom, [math.radians(deg + d) for d in (-4, -2, 0, 2, 4)], (RANGE_ON_FOOT,), (x, y), 25.0)
            if fix is not None and (best is None or fix.score > best.score):
                best = fix
        return best and self._refine(crop, geom, best)

    def _refine(self, crop, geom, fix: Fix) -> Fix:
        for step in (1.0, 0.5):
            better = self._search(crop, geom, [fix.heading + math.radians(d * step) for d in (-1, 0, 1)],
                                  (fix.range,), (fix.x, fix.y), 12.0)
            fix = better if better is not None and better.score >= fix.score else fix
        return fix

    def locate(self, crop: np.ndarray, geom: Geometry, prior: Fix | None = None,
               search_m: float = 150.0) -> Fix | None:
        """Position from one radar crop. With a prior only its neighbourhood is searched.

        The N marker gives the rotation. If it is hidden, or the match it leads
        to is poor, the rotation is found by matching the picture itself.
        """
        heading = north_angle(crop, geom, self._north)
        best = None
        if prior is None:
            if heading is not None:
                best = self._search(crop, geom, [heading], (RANGE_ON_FOOT, 222.0, 265.0, 307.0, RANGE_MAX))
            if best is None or best.score < GOOD_SCORE:
                other = self._find_rotation(crop, geom)
                if other is not None and (best is None or other.score > best.score):
                    best = other
        else:
            # Coarse and fine steps, so a rough range from a whole-map search
            # converges over the next few frames.
            ranges = sorted({min(RANGE_MAX, max(RANGE_ON_FOOT, prior.range + d)) for d in (-20.0, -6.0, 0.0, 6.0, 20.0)})
            near = (prior.x, prior.y)
            if heading is not None:
                best = self._search(crop, geom, [heading], ranges, near, search_m)
            if heading is not None and (best is None or best.score < GOOD_SCORE):
                # after a crash the radar zooms in at once, far outside the usual steps
                other = self._search(crop, geom, [heading], (180.0, 200.0, 222.0, 245.0, 270.0, 300.0, 330.0), near, 40.0)
                if other is not None and (best is None or other.score > best.score):
                    best = other
            if best is None or best.score < GOOD_SCORE:
                turns = [prior.heading + math.radians(d) for d in (0, -4, 4, -8, 8, -13, 13, -19, 19)]
                other = self._search(crop, geom, turns, (prior.range,), near, 40.0)
                if other is not None and (best is None or other.score > best.score):
                    best = self._refine(crop, geom, other)
        if best is None or best.score < 0.3:
            return None
        if prior is not None and RANGE_ON_FOOT < best.range < RANGE_MAX:
            best = self._zoom(crop, geom, best)
        key = (round(geom.cx, 2), round(geom.cy, 2), round(geom.ax, 2), round(geom.ay, 2))
        if key not in self._arrows:
            self._arrows[key] = arrow_templates(self._centre, geom)
        near = None
        if prior is not None and prior.facing is not None:
            near = math.remainder(prior.facing - prior.heading, math.tau)
        turn = arrow_angle(crop, self._arrows[key], near)
        best.heading = math.remainder(best.heading, math.tau)
        if turn is not None:
            best.facing = math.remainder(best.heading + turn, math.tau)
        return best

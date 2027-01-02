"""Offline testbench: the real driving code with a simulated car, no game running.

Routes come from benchmarks/routes.toml or are drawn at random on the real
road graph. Each run uses the same Pilot, route planner and replanning as the
live loop, in virtual time, so a minute of driving takes well under a second.
With vision on, the radar is drawn for every tick and read back by the real
localizer.

Normally there is nothing to hit, and leaving the line by more than LIMIT
counts as a failure, since in the game that is where the walls are. With
trouble on, there are walls beside the road, blocks on it and moments without
radar, and what counts is getting there anyway. Slopes, kerbs and other cars
are not simulated.
"""
from __future__ import annotations

import math
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import cv2
import numpy as np

from .. import BUILD_DIR, GAME_DIR
from ..config import CarProfile, Settings
from ..tyres import GRAVITY, HEAVY, Ride, advance, steer, wheel_angle
from ..gamemap import in_zones
from ..ground import NOTHING, OBSTACLE, PARKED, ROAD
from ..minimap import (ARROW_BIAS, ARROW_SIZE, NORTH_SIZE, RADAR_HEIGHT, RADAR_WIDTH, RANGE_MAX, RANGE_ON_FOOT,
                       Fix, geometry_for)
from ..paths import load_graph
from ..pilot import Pilot
from ..radar import world_to_px
from ..planner import plan_drive
from ..server import AppState
from ..tracker import Tracker, load_localizer
from .scoring import ROUTES_FILE, score

DT = 0.05
RAIN = 0.8           # grip on a wet road, as a share of a dry one
LIMIT = 4.5          # metres off the line that count as leaving the road
FRAME = (1024, 768)


class SimCar:
    """Answers the keys as the game does: see tyres.py."""
    def __init__(self, x: float, y: float, heading: float, car: CarProfile = CarProfile()):
        self.x, self.y, self.heading, self.camera = x, y, heading, heading
        self.speed, self.side, self.wheel, self.turn, self.car, self.crashes = 0.0, 0.0, 0.0, 0.0, car, 0
        self.hits: list[tuple[int, int, int]] = []       # x, y, speed
        self._queue = [(0, set())] * round(car.steer_delay / DT * 5)       # keys on their way, one entry per fifth of a tick

    def step(self, sent: set[str], names, free=lambda x, y: True, slope: float = 0.0, load: float = 1.0,
             thick: bool = False) -> None:
        car, h = self.car, DT / 5
        for _ in range(5):
            self._queue.append(((names.left in sent) - (names.right in sent), sent))
            key, keys = self._queue.pop(0)
            self.wheel = float(steer(car, self.wheel, key, h))
            v, brakes = self.speed, names.handbrake in keys
            if names.brake in keys and not brakes:
                brakes, push = v > 0.2, -4.0 if v > -8.0 else 0.0
            elif names.accelerate in keys:
                push = car.pull(v) if v >= 0 else 8.0
            else:
                push = -math.copysign(min(car.coast, abs(v) / h), v)
            self.side, self.speed, self.turn = map(float, advance(car, self.side, v, self.turn, wheel_angle(car, self.wheel, abs(v)),
                                                                  push, brakes, load, h))
            if abs(self.speed) > 0.5:
                self.speed -= (GRAVITY * slope + (car.thick_air * v * abs(v) if thick else 0.0)) * h
            self.heading += self.turn * h
        x = self.x - (math.sin(self.heading) * self.speed + math.cos(self.heading) * self.side) * DT
        y = self.y + (math.cos(self.heading) * self.speed - math.sin(self.heading) * self.side) * DT
        end = 2.2 * math.copysign(1, self.speed)          # the bumper that leads
        if free(x, y) and free(x - math.sin(self.heading) * end, y + math.cos(self.heading) * end):
            self.x, self.y = x, y
        else:
            if abs(self.speed) > 2.0:
                self.crashes += 1
                self.hits.append((round(self.x), round(self.y), round(self.speed)))
            self.speed = self.side = 0.0
        self.camera += math.remainder(self.heading - self.camera, math.tau) * 0.15    # the view swings behind

    @property
    def radar_range(self) -> float:
        """The game zooms the radar out above about 15 m/s."""
        return min(RANGE_MAX, max(RANGE_ON_FOOT, RANGE_ON_FOOT + (self.speed - 14.8) * 5.6))


def _paste(crop: np.ndarray, sprite: np.ndarray, matrix: np.ndarray) -> None:
    """Draws a BGRA sprite; `matrix` maps crop pixels to sprite pixels."""
    img = cv2.warpAffine(sprite.astype(np.float32), np.float32(matrix), crop.shape[1::-1],
                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    alpha = img[..., 3:] / 255.0
    crop[:] = (alpha * img[..., :3] + (1 - alpha) * crop).astype(np.uint8)


def draw_radar(map_bgr, north, centre, x, y, camera, facing, radar_range):
    """The radar as the game draws it: map under the disc, black rim, N marker, player arrow."""
    (left, top, right, bottom), g = geometry_for(*FRAME)
    yy, xx = np.mgrid[0:bottom - top, 0:right - left].astype(np.float32)
    rx, ry = (xx - g.cx) / g.ax, -(yy - g.cy) / g.ay
    east = radar_range * (rx * math.cos(camera) - ry * math.sin(camera))
    up = radar_range * (rx * math.sin(camera) + ry * math.cos(camera))
    px = world_to_px(np.stack([x + east, y + up], axis=-1)).astype(np.float32) - 0.5
    crop = cv2.remap(map_bgr, px[..., 0], px[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    r = np.hypot(rx, ry)
    crop[r > 1.06] = (90, 90, 90)
    crop[(r >= 0.95) & (r <= 1.06)] = 0
    sx, sy = g.ax / (RADAR_WIDTH / 2), g.ay / (RADAR_HEIGHT / 2)
    for sprite, size, turn, cx, cy in (
            (north, NORTH_SIZE, 0.0, g.cx + g.ax * math.sin(camera), g.cy - g.ay * math.cos(camera)),
            (centre, ARROW_SIZE, facing - camera + ARROW_BIAS, g.cx, g.cy)):
        per, c = sprite.shape[0] / size, (sprite.shape[0] - 1) / 2
        a = np.diag([per / sx, per / sy]) @ np.array([[math.cos(turn), -math.sin(turn)],
                                                      [math.sin(turn), math.cos(turn)]])
        _paste(crop, sprite, np.column_stack([a, np.array([c, c]) - a @ np.array([cx, cy])]))
    return crop, g


class RadarEye:
    """Sees the simulated car only through a drawn radar."""

    def __init__(self):
        self._map = cv2.imread(str(BUILD_DIR / "map.png"))
        self._north = cv2.imread(str(BUILD_DIR / "north.png"), cv2.IMREAD_UNCHANGED)
        self._centre = cv2.imread(str(BUILD_DIR / "centre.png"), cv2.IMREAD_UNCHANGED)
        self._localizer = load_localizer()
        self.restart()

    def restart(self) -> None:
        self._tracker = Tracker(self._localizer)

    def look(self, car: SimCar, now: float) -> Fix | None:
        crop, geom = draw_radar(self._map, self._north, self._centre, car.x, car.y, car.camera,
                                car.heading, car.radar_range)
        return self._tracker.update_crop(crop, geom, now)


class NoisyEye:
    """Stands in for the radar: the true position half a tick ago, with errors like those seen in the game.

    Mostly a few decimetres, but now and then a reading sits metres to one
    side for some ticks, where the map has little detail.
    """

    def __init__(self, seed: int = 0):
        self._rng = np.random.default_rng(seed)
        self._jump, self._ticks, self._last = (0.0, 0.0), 0, None

    def look(self, car: SimCar, now: float) -> Fix:
        if self._ticks:
            self._ticks -= 1
        else:
            self._jump = (0.0, 0.0)
            if self._rng.random() < 0.01:
                self._jump, self._ticks = tuple(self._rng.normal(0.0, 2.5, 2)), int(self._rng.integers(1, 7))
        dx, dy, da = self._rng.normal(0.0, (0.35, 0.35, 0.012))
        fix = Fix(car.x + dx + self._jump[0], car.y + dy + self._jump[1], car.camera, car.radar_range, 0.95, car.heading + da)
        late, self._last = self._last or fix, fix
        # the picture is about half a tick old
        return replace(fix, x=(fix.x + late.x) / 2, y=(fix.y + late.y) / 2, facing=(fix.facing + late.facing) / 2)


class World:
    """What the car can hit: round blocks, and walls along both sides of the roads on the route."""
    WALL = 9.0       # metres from the line

    def __init__(self, ground=None, z: float = 0.0, drag=None):
        self.blocks: list[tuple[float, float, float]] = []     # x, y, radius
        self.ground, self.z, self.off_road = ground, z, 0         # off_road: ticks spent on pavements and grass
        self._cells: set[tuple[int, int]] | None = None
        self._drag = np.zeros((0, 8)) if drag is None else drag
        self._ride: Ride | None = None
        self.wet = 1.0                   # grip of the road, as a share of what it is when dry

    def wall_in(self, line: np.ndarray) -> None:
        """Puts walls everywhere except near this line; call again to open more roads."""
        cells = self._cells or set()
        r = int(self.WALL)
        disc = [(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1) if i * i + j * j <= r * r]
        for x, y in np.round(line[:, :2]).astype(int).tolist():
            cells.update((x + i, y + j) for i, j in disc)
        self._cells = cells

    def slope(self, car: "SimCar") -> float:
        """How steeply the ground rises under the car, and keeps track of its height."""
        if self.ground is None:
            return 0.0
        d = 2.0
        xs = [car.x, car.x - math.sin(car.heading) * d, car.x + math.sin(car.heading) * d]
        ys = [car.y, car.y + math.cos(car.heading) * d, car.y - math.cos(car.heading) * d]
        high, kind = self.ground.at(xs, ys, self.z)
        if kind[0] not in (NOTHING, OBSTACLE):
            self.z = float(high[0])
            self.off_road += kind[0] != ROAD
        rise = (high[1] - high[2]) / (2 * d)
        return float(np.clip(rise, -0.5, 0.5)) if (kind != NOTHING).all() and (kind != OBSTACLE).all() else 0.0

    def load(self, car: "SimCar") -> float:
        """Share of the car's weight on its wheels; less over a hilltop, and counted as less in the rain."""
        if self.ground is None:
            return self.wet
        sin, cos = math.sin(car.heading) * Ride.AXLE, math.cos(car.heading) * Ride.AXLE
        high, kind = self.ground.at([car.x - sin, car.x + sin], [car.y + cos, car.y - cos], self.z)
        if np.isin(kind, (NOTHING, OBSTACLE)).any():
            self._ride = None
            return self.wet
        self._ride = self._ride or Ride(*map(float, high))
        (f0, b0), (f1, b1) = self._ride._ground, map(float, high)
        loads = [self._ride.step(f0 + (f1 - f0) * k / 5, b0 + (b1 - b0) * k / 5, DT / 5) for k in range(1, 6)]
        return min(sum(loads) / 5, HEAVY) * self.wet

    def thick_air(self, car: "SimCar") -> bool:
        return bool(in_zones(self._drag, car.x, car.y, self.z)[0])

    def free(self, x: float, y: float) -> bool:
        if any(math.hypot(x - bx, y - by) < r for bx, by, r in self.blocks):
            return False
        if self.ground is not None and int(self.ground.at(x, y, self.z)[1]) in (OBSTACLE, PARKED):
            return False
        return self._cells is None or (round(x), round(y)) in self._cells


class SimRun:
    """One drive in virtual time, advanced tick by tick. Batch runs and the browser use the same one."""

    def __init__(self, state: AppState, settings: Settings, car: SimCar, eye, world: World | None = None):
        self.state, self.settings, self.car, self.eye = state, settings, car, eye
        self.world, self.pilot = world or World(), Pilot(state, settings)
        self.now, self.blind_until, self.keys, self.log = 0.0, -1.0, set(), []
        self.late, self._busy, self._rng = 0.0, 0, np.random.default_rng(0)     # late: how often the computer is busy elsewhere

    def step(self) -> None:
        car = self.car
        if self._busy:
            self._busy -= 1             # the keys stay as they were
        else:
            fix = None if self.now < self.blind_until else self.eye.look(car, self.now)
            self.keys = self.pilot.tick(self.now, fix)
            if self._rng.random() < self.late:
                self._busy = int(self._rng.integers(1, 5))
        self.log.append((self.now, car.x, car.y, car.heading, car.speed))
        car.step(self.keys, self.settings.keys, self.world.free, self.world.slope(car), self.world.load(car),
                 self.world.thick_air(car))
        self.now += DT


def start_pose(graph, settings: Settings, start, goal) -> tuple[float, float, float] | None:
    """A car in its lane at the start of the route from `start` to `goal`, facing along it."""
    found = plan_drive(graph, graph.nearest(*start), graph.nearest(*goal), settings.drive, settings.car)
    if found is None or len(found[0].nodes) < 3:
        return None
    route = found[0]
    d = (route.points[1] - route.points[0])[:2]
    d /= np.linalg.norm(d)
    x, y = route.points[0, :2] + settings.drive.lane_offset * np.array([d[1], -d[0]])
    return float(x), float(y), math.atan2(-d[0], d[1])


def drive(graph, settings: Settings, start, goal, true_car: CarProfile, eye, trouble=None, late: float = 0.0,
          wet: float = 1.0) -> dict:
    """Drives one route in virtual time. Returns scores plus the path and line for drawing.

    `trouble` is a random generator: it adds walls, a few blocks on the road
    and moments without radar. `late` is the chance per tick that the next few do not happen,
    `wet` the grip there is as a share of the usual.
    """
    pose = start_pose(graph, settings, start, goal)
    if pose is None:
        return {"result": "no route"}
    state = AppState(graph, settings.drive, settings.car)
    state.report(*pose, 0.0)
    state.set_point("goal", *goal)
    state.set_driving(True)
    if not state.driving:
        return {"result": "no route"}
    line, first_id, length, planned = state.line, state.route_id, state.route["length"], state.plan.seconds
    world = World(graph.ground, float(graph.ground.node_z[graph.nearest(*start)]) if graph.ground else 0.0, graph.drag)
    run, lost = SimRun(state, settings, SimCar(*pose, true_car), eye, world), []
    world.wet = wet
    run.late = late if trouble is None else max(late, 0.01)
    if trouble is not None:
        run.world.wall_in(line)
        for i in trouble.choice(np.arange(40, len(line) - 25), max(1, int(length / 1200)), replace=False):
            run.world.blocks.append((*map(float, line[i]), 1.6))
        lost = sorted((float(t), float(trouble.uniform(0.5, 3.0))) for t in trouble.uniform(5, planned, 3))
    budget, seen_id, stops = 60.0 + length / 4.0 + 60.0 * len(run.world.blocks), first_id, 0
    while state.driving and run.now < budget:
        if lost and run.now >= lost[0][0]:
            run.blind_until = run.now + lost.pop(0)[1]
        run.step()
        if state.route_id != seen_id and state.line is not None:
            seen_id, stops = state.route_id, stops + 1
            if trouble is not None:
                run.world.wall_in(state.line)
    log = np.array(run.log)
    left = math.hypot(run.car.x - goal[0], run.car.y - goal[1])
    end = math.hypot(line[-1, 0] - goal[0], line[-1, 1] - goal[1])
    out = {"length_m": round(length), "seconds": round(run.now, 1), "planned_s": round(planned, 1), "crashes": run.car.crashes, "off_road_s": round(world.off_road * DT, 1),
           "replans": stops} | score(log[:, 0], log[:, 1:3], log[:, 3], log[:, 4], line)
    out["result"] = ("timeout" if state.driving else "gave up" if left > end + 20 else
                     "crashed" if trouble is None and run.car.crashes else
                     "ran wide" if trouble is None and out["off_line_max_m"] > LIMIT else "ok")
    return out | {"_path": log[:, 1:3], "_line": line, "_crash": run.car.hits[:3]}


def draw_run(name: str, run: dict) -> str:
    """Saves a picture of where the car was furthest from its line. Green: line, red: car."""
    path, line = run["_path"], run["_line"]
    off = np.array([np.hypot(line[:, 0] - x, line[:, 1] - y).min() for x, y in path])
    worst, metres, size = path[int(off.argmax())], 160.0, 800
    scale = size / metres
    base = cv2.imread(str(BUILD_DIR / "map.png"))
    c = world_to_px(worst)
    k = base.shape[0] / 6000.0 / scale            # map pixels per picture pixel
    img = cv2.warpAffine(base, np.float32([[k, 0, c[0] - size / 2 * k], [0, k, c[1] - size / 2 * k]]), (size, size),
                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) // 2
    for pts, colour in ((line[:, :2], (80, 220, 80)), (path, (60, 60, 255))):
        q = np.stack([(pts[:, 0] - worst[0]) * scale + size / 2, (worst[1] - pts[:, 1]) * scale + size / 2], axis=1)
        cv2.polylines(img, [(q * 16).astype(np.int32)], False, colour, 2, cv2.LINE_AA, 4)
    folder = BUILD_DIR / "sim"
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{name}.png"
    cv2.imwrite(str(file), img)
    return str(file)


def random_routes(graph, count: int, seed: int) -> dict[str, dict]:
    """Start and goal pairs 0.5 to 3 km apart on proper roads, anywhere on the map."""
    rng = np.random.default_rng(seed)
    nodes = np.flatnonzero((graph.flood == 1) & ~graph.minor & graph.drivable)
    routes = {}
    while len(routes) < count:
        a, b = graph.pos[rng.choice(nodes, 2), :2]
        if 500 < np.hypot(*(a - b)) < 3000:
            routes[f"random-{seed}-{len(routes):03d}"] = {"start": a.tolist(), "goal": b.tolist()}
    return routes


def vary(car: CarProfile, spread: float, rng) -> CarProfile:
    """A car that differs from its profile by up to `spread`, as a real one would."""
    f = dict(zip(("steer_lag", "steer_power", "steer_delay", "spin", "stiffness", "grip", "brake", "accel"),
                 rng.uniform(1 - spread, 1 + spread, 8)))
    # how the grip is shared between front and back decides whether it spins: cars differ little in that
    return replace(car, balance=car.balance * rng.uniform(1 - spread / 5, 1 + spread / 5),
                   pulls=tuple(p * f["accel"] for p in car.pulls), **{k: getattr(car, k) * v for k, v in f.items()})


_worker: dict = {}


def _init(settings: Settings, vision: bool) -> None:
    cv2.setNumThreads(1)
    _worker.update(graph=load_graph(GAME_DIR / "data" / "Paths"), settings=settings,
                   eye=RadarEye() if vision else None)


def _job(args) -> tuple[str, dict]:
    name, spec, spread, seed, trouble, rain = args
    rng, settings, eye = np.random.default_rng(seed), _worker["settings"], _worker["eye"]
    if eye is None:
        eye = NoisyEye(seed)
    else:
        eye.restart()
    run = drive(_worker["graph"], settings, spec["start"], spec["goal"], vary(settings.car, spread, rng), eye,
                rng if trouble else None, wet=RAIN if rain else 1.0)
    if run["result"] in ("crashed", "ran wide", "gave up", "timeout"):
        run["picture"] = draw_run(name, run)
    return name, {k: v for k, v in run.items() if not k.startswith("_")}


def main(settings: Settings, names: list[str], random: int = 0, seed: int = 0, spread: float = 0.15,
         vision: bool = False, trouble: bool = False, rain: bool = False) -> bool:
    """Runs the routes, prints a table and returns whether all were fine."""
    routes = tomllib.loads(ROUTES_FILE.read_text(encoding="utf-8"))
    unknown = set(names) - set(routes)
    if unknown:
        raise SystemExit(f"unknown route(s) {', '.join(sorted(unknown))}. Known: {', '.join(routes)}")
    if names:
        routes = {n: routes[n] for n in names}
    elif random:
        routes = {}
    if random:
        routes |= random_routes(load_graph(GAME_DIR / "data" / "Paths"), random, seed)
    jobs = [(name, spec, spread, seed * 100_000 + i, trouble, rain) for i, (name, spec) in enumerate(routes.items())]
    began = time.perf_counter()
    with ProcessPoolExecutor(initializer=_init, initargs=(settings, vision)) as pool:
        results = dict(pool.map(_job, jobs, chunksize=max(1, len(jobs) // 64)))
    took = time.perf_counter() - began
    shown = results if len(results) <= 12 else {n: r for n, r in results.items() if r["result"] != "ok"}
    if shown:
        print(f"{'route':18s} {'result':13s} {'length':>7s} {'time':>8s} {'mean':>8s} {'off line p95 / max':>19s} {'swerves/km':>11s} {'crashes':>8s}")
    for name, r in sorted(shown.items(), key=lambda kv: -kv[1].get("off_line_max_m", 99))[:25]:
        if r["result"] == "no route":
            print(f"{name:18s} no route")
            continue
        print(f"{name:18s} {r['result']:13s} {r['length_m']:5d} m {r['seconds']:6.1f} s {r['mean_kmh']:3d} km/h "
              f"{r['off_line_p95_m']:8.1f} / {r['off_line_max_m']:5.1f} m {r['swerves_per_km']:11.1f} {r['crashes']:8d}")
    done = [r for r in results.values() if r["result"] != "no route"]
    good = [r for r in done if r["result"] == "ok"]
    hours = sum(r["seconds"] for r in done) / 3600
    print(f"{len(good)} of {len(done)} ok, style {settings.style}, car {settings.car.name}. "
          f"Mean {np.mean([r['mean_kmh'] for r in done]):.0f} km/h, {np.mean([r['swerves_per_km'] for r in done]):.1f} "
          f"swerves/km, {np.mean([r['seconds'] / r['planned_s'] for r in done]):.2f} x planned time, "
          f"{sum(r['crashes'] for r in done)} crashes. {hours:.1f} h of driving in {took:.0f} s.")
    if len(good) < len(done):
        print(f"pictures of the failures: {BUILD_DIR / 'sim'}")
    return len(good) == len(done)

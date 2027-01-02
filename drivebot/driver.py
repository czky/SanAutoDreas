"""The driving plan and the controller that follows it.

The plan works like a racing driver's. Each bend has a speed the tyres allow.
Going backwards from it, braking is planned as late as the car's brakes
permit; going forwards, acceleration is limited the same way. Braking and
turning share one grip budget, so braking is hardest in a straight line,
eases off towards the apex, and the throttle comes back as the bend opens.

Inputs are what the radar gives: position, facing, and the speed and turn rate
derived from them. There is no obstacle awareness here; see pilot.py for what
happens when the car hits something.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .config import CarProfile, DriveSettings, KeySettings
from .foresight import FAR, H, Foresight
from .racing import least, smooth
from .tyres import GRAVITY, Ride

CURVE_WINDOW = 6.0       # metres either side over which a bend's curvature is measured
GRIP_RESERVE = 0.85      # share of the car's measured grip the plan uses
PEDAL_RESERVE = 0.85     # share of the car's measured braking the plan uses
CREST_REACH = 6.0        # metres either side of a hilltop that are taken as slowly as the top
RIDE_STEP = 0.02         # seconds per step when working out how the car rides over hills
SEARCH_AHEAD = 80.0      # metres of line searched for the nearest point
CAUTION = 0.8            # how much of the doubt about the grip to take off it
HOLD_STEP = 0.04         # plan the speeds again when the grip has changed by this share
CORNER_RADIUS = 70.0     # bends wider than this are not listed as corners
CORNER_ANGLE = math.radians(20)


@dataclass
class Command:
    throttle: float   # 1 full throttle .. -1 full brake
    steer: float      # -1 full right .. 1 full left
    status: str       # "driving", "arrived" or "off-route"


@dataclass
class Corner:
    apex: int         # index on the line
    brake: int        # index where braking for it begins; equal to apex if none is needed
    angle: float      # radians, left positive
    radius: float     # metres, at the tightest point
    speed: float      # m/s at the apex


def lock_curvature(car: CarProfile, speed: float) -> float:
    """Curvature (1/m) the car reaches with full steering. It falls off quickly with speed."""
    v = max(speed, 1.0)
    return min(1.0 / car.min_radius, car.cornering / (v * v))


class Plan:
    """Speed and acceleration for every point of a line, and its corners."""

    def __init__(self, line: np.ndarray, cfg: DriveSettings = DriveSettings(), car: CarProfile = CarProfile(),
                 speed: float = 0.0):
        """`line` has 3 to 5 columns: x, y, speed cap and, if known, height and whether the air is
        thick there. Its points are evenly spaced.
        `speed` is the car's speed at its start."""
        self.cfg, self.car, self.line, self.rows = cfg, car, line[:, :2], line
        n = len(line)
        d = np.diff(self.line, axis=0)
        self.step = float(np.linalg.norm(d, axis=1).mean())
        heading = np.unwrap(np.arctan2(-d[:, 0], d[:, 1]))
        w = max(1, int(round(CURVE_WINDOW / self.step)))
        idx = np.arange(n - 1)
        ahead, behind = np.minimum(idx + w, n - 2), np.maximum(idx - w, 0)
        self.heading = np.append(heading, heading[-1])
        self.curvature = np.append((heading[ahead] - heading[behind]) / (2 * w * self.step), 0.0)

        bend = np.maximum(np.abs(self.curvature), 1e-5)
        self.cornering = min(cfg.cornering, cfg.steering * car.cornering)
        slope = self.slope = np.zeros(n)
        crest = np.zeros(n)
        self.crest = np.zeros(n)           # times speed^2 / GRAVITY: share of its weight the car loses; negative: gains
        self.drag = car.thick_air * line[:, 4] if line.shape[1] > 4 else np.zeros(n)     # times speed^2: m/s^2 lost
        if line.shape[1] > 3 and n > 20:
            z = smooth(line[:, 3], 2)
            slope = self.slope = np.clip(np.gradient(z, self.step), -0.5, 0.5)
            # over a hilltop the car gets light, and then it cannot turn either
            crest = np.maximum(-smooth(np.gradient(slope, self.step), 2), 0.0)
            crest = -least(-crest, max(1, int(round(CREST_REACH / self.step))))
        limit = np.minimum(np.minimum(line[:, 2], 0.97 * car.top_speed),
                           1.0 / np.sqrt(bend / self.cornering + crest / cfg.cresting))
        limit = np.maximum(limit, cfg.corner_speed)
        limit[-1] = 0.0
        self.braking = min(cfg.braking, PEDAL_RESERVE * car.brake)
        self._speeds(limit, bend, speed)
        if crest.any():
            self.crest = self._lightness(line[:, 3])    # depends on the speed, and the speed on it: once is enough
            self._speeds(limit, bend, speed)
        self.accel = np.append(np.diff(self.speed ** 2) / (2 * self.step), -self.braking)
        self.seconds = float((self.step / np.maximum(self.speed[:-1], 1.0)).sum())
        self.corners = self._find_corners()

    def _speeds(self, limit: np.ndarray, bend: np.ndarray, speed: float) -> None:
        """Works out `ceiling` and `speed`: backwards for braking, forwards for the engine."""
        car, n = self.car, len(limit)
        v, b, ds = limit.tolist(), bend.tolist(), 2 * self.step
        pull = (GRAVITY * self.slope).tolist()          # what the hill takes, m/s^2; negative downhill
        for i in range(n - 2, -1, -1):
            load = min(max(0.0, 1.0 - float(self.crest[i]) * v[i + 1] ** 2 / GRAVITY), 1.0)       # light cars brake less
            slow = max(1.0, self._slowing(v[i + 1], b[i] / max(load, 0.1)) * load + pull[i])
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + ds * slow))
        self.ceiling = np.array(v)                      # as fast as the road allows, whatever the engine can do
        v[0] = min(v[0], max(speed, 3.0))
        grip = GRIP_RESERVE * car.cornering
        for i in range(1, n):
            push = min(car.pull(v[i - 1]), grip * self._spare(v[i - 1], b[i])) - pull[i] - float(self.drag[i]) * v[i - 1] ** 2
            v[i] = min(v[i], math.sqrt(max(9.0, v[i - 1] ** 2 + ds * push)))
        self.speed = np.array(v)

    def _lightness(self, height: np.ndarray) -> np.ndarray:
        """How light or heavy the car gets at every point when driven at the planned speed; see `crest`."""
        s = np.arange(len(height)) * self.step
        v = np.maximum(self.speed, 3.0)
        t = np.append(0.0, np.cumsum(self.step / v[:-1]))
        now = np.arange(0.0, t[-1], RIDE_STEP)
        at = np.interp(now, t, s)
        front, back = (np.interp(at + d, s, height) for d in (Ride.AXLE, -Ride.AXLE))
        ride = Ride(front[0], back[0])
        load = np.interp(t, now, [ride.step(f, b, RIDE_STEP) for f, b in zip(front.tolist(), back.tolist())])
        return (1.0 - load) * GRAVITY / v ** 2

    def _slowing(self, speed: float, bend: float) -> float:
        """Deceleration that leaves enough steering for this bend: the two take turns."""
        car = self.car
        busy = min(1.0, speed * speed * bend / (GRIP_RESERVE * car.cornering))
        share = (1.0 - busy) ** (2 if car.locks else 1)     # locked wheels do not steer: get it done before the bend
        return min(car.coast, self.braking) * (1.0 - share) + self.braking * share

    def _spare(self, speed: float, bend: float) -> float:
        """Share of the grip left for the pedals while cornering (the friction circle)."""
        used = min(1.0, speed * speed * bend / (GRIP_RESERVE * self.car.cornering))
        return max(0.15, math.sqrt(1.0 - used * used))

    def _find_corners(self) -> list[Corner]:
        corners, i, n = [], 0, len(self.line)
        while i < n - 1:
            side = math.copysign(1.0, self.curvature[i])
            j = i
            while j < n - 1 and side * self.curvature[j] > 1.0 / CORNER_RADIUS:
                j += 1
            if j > i:
                angle = float(self.heading[min(j, n - 1)] - self.heading[i])
                if abs(angle) > CORNER_ANGLE:
                    apex = i + int(np.argmax(np.abs(self.curvature[i:j])))
                    slowest = i + int(np.argmin(self.speed[i:j]))
                    k = slowest
                    while k > i and self.accel[k - 1] >= -0.5:     # the steady part of the bend
                        k -= 1
                    while k > 0 and self.accel[k - 1] < -0.5:
                        k -= 1
                    corners.append(Corner(apex, min(k, apex) if k > 0 and self.accel[k] < -0.5 else apex, angle,
                                          1.0 / float(abs(self.curvature[apex])), float(self.speed[slowest])))
            i = max(j, i + 1)
        return corners


class RouteFollower:
    def __init__(self, plan: Plan):
        self.plan, self.line, self.step = plan, plan.line, plan.step
        self._given, self._planned_for = plan, 1.0     # the plan as made for the profile's grip, and the grip it is for now
        self.target = 0.0     # planned speed here, for display
        self.off = 0.0        # metres from the line
        self.index = 0
        self.foresight = Foresight(plan)

    def adapt(self, hold: float, doubt: float = 0.0) -> None:
        """The tyres hold this share of what the profile says, give or take `doubt`: plan the speeds again if
        that has changed much. Until the grip is known, which takes a bend or two, play it safe."""
        self.foresight.hold = hold
        hold = min(hold - CAUTION * doubt, 1.0)
        if abs(hold - self._planned_for) > HOLD_STEP:
            p, self._planned_for = self._given, hold
            car = replace(p.car, grip=p.car.grip * hold, brake=p.car.brake * hold)
            self.plan = self.foresight.plan = Plan(p.rows, p.cfg, car, float(p.speed[0]))

    @property
    def remaining(self) -> float:
        return (len(self.line) - 1 - self.index) * self.step

    def next_corner(self) -> tuple[Corner, float, float] | None:
        """The corner ahead, with metres to its brake point (negative: braking) and to its apex."""
        for c in self.plan.corners:
            if c.apex >= self.index:
                return c, (c.brake - self.index) * self.step, (c.apex - self.index) * self.step
        return None

    def heading_error(self, x: float, y: float, facing: float, reach: float) -> float:
        """How far the car must turn to point at the line `reach` metres further on."""
        tx, ty = self.line[min(len(self.line) - 1, self.index + int(reach / self.step))]
        return math.remainder(math.atan2(-(tx - x), ty - y) - facing, math.tau)

    def _on_line(self, x: float, y: float, facing: float) -> tuple[float, float, float]:
        """Place on the line as a fraction of its points, metres to the left of it, angle to it."""
        n, i = len(self.line), self.index
        a, b = self.line[max(0, i - 1)], self.line[min(n - 1, i + 1)]
        dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
        size = max(math.hypot(dx, dy), 1e-6)
        dx, dy = dx / size, dy / size
        px, py = x - float(self.line[i, 0]), y - float(self.line[i, 1])
        along = float(np.clip((px * dx + py * dy) / self.step, -1.0, 1.0))
        return max(0.0, i + along), py * dx - px * dy, math.remainder(facing - math.atan2(-dx, dy), math.tau)

    def update(self, x: float, y: float, facing: float, speed: float, turn_rate: float = 0.0,
               limit: float = math.inf, dt: float = H, side: float = 0.0) -> Command:
        """`side` is how fast the car slides to its left, m/s; see estimate.py."""
        n, cfg, car = len(self.line), self.plan.cfg, self.plan.car
        self.foresight.held(dt)
        # nearest line point, searched only around the last one so the car
        # cannot jump to a later part of a route that doubles back
        lo, hi = max(0, self.index - 5), min(n, self.index + int(SEARCH_AHEAD / self.step))
        d = np.hypot(self.line[lo:hi, 0] - x, self.line[lo:hi, 1] - y)
        self.index, self.off = lo + int(d.argmin()), float(d.min())
        if self.off > cfg.off_route:
            return Command(0.0, 0.0, "off-route")
        if self.remaining < cfg.arrive_within:
            return Command(-1.0 if speed > 1.0 else 0.0, 0.0, "arrived")

        here = self._on_line(x, y, facing)
        if abs(here[1]) < FAR and abs(here[2]) < 0.8 and speed > 2.0:
            self.target = min(float(self.plan.speed[self.index]), limit)
            steer, pedal = self.foresight.choose(*here, speed, limit, side, turn_rate)
            return Command(pedal, steer, "driving")

        # Steer from where the car will be when the keys take effect.
        t = car.steer_delay
        mid, later = facing + turn_rate * t / 2, facing + turn_rate * t
        px, py = x - math.sin(mid) * speed * t, y + math.cos(mid) * speed * t
        pace = max(speed, 4.0)
        j = min(n - 1, self.index + int(round(speed * t / self.step)))
        along = float(self.plan.heading[j])
        beside = -(px - self.line[j, 0]) * math.cos(along) - (py - self.line[j, 1]) * math.sin(along)   # left positive
        angle = math.remainder(later - along, math.tau)
        if abs(beside) < 4.0 and abs(angle) < 0.7:
            # Follow the line's own bend where the turn will have built up, and
            # remove the offset and angle to it like a damped spring.
            k = min(n - 1, self.index + int(round(speed * (t + 0.1) / self.step)))
            w = cfg.tracking
            wanted = float(self.plan.curvature[k]) - w * w * beside / pace ** 2 - 1.8 * w * angle / pace
        else:
            # Far off: the arc that reaches a point further along the line.
            reach = cfg.lookahead_min + cfg.lookahead_time * speed
            tx, ty = self.line[min(n - 1, self.index + int((reach + speed * t) / self.step))]
            dist = max(math.hypot(tx - px, ty - py), 1.0)
            error = math.remainder(math.atan2(-(tx - px), ty - py) - later, math.tau)
            wanted = 2.0 * math.sin(error) / dist if abs(error) < math.pi / 2 else math.copysign(1.0, error)
        tightest = lock_curvature(car, speed)
        steer = self.foresight.key_for(side, speed, turn_rate, max(speed, 1.0) * min(max(wanted, -tightest), tightest))

        # Pedals: the planned acceleration, corrected for being faster or slower than planned.
        i = max(0, min(n - 1, self.index + int(round(speed * 0.15 / self.step))))
        if self.off > 3.0:                          # well off the line: come back gently
            limit = min(limit, max(5.0, float(self.plan.speed[i]) * (1.0 - 0.12 * (self.off - 3.0))))
        planned = float(self.plan.speed[i])
        self.target = min(planned, limit)
        want = (float(self.plan.accel[i]) if planned <= limit else 0.0) + 2.0 * (self.target - speed)
        if want > 0 or (speed < planned and planned < limit):
            # Full throttle wherever the engine, not the road, is what limits the speed.
            top = min(float(self.plan.ceiling[i:i + 1 + int(max(speed, 0.0) * 0.3 / self.step)].min()), limit)
            pedal = 1.0 if speed < top - 1.0 and self.off < 3.0 else max(want, 0.0) / max(car.pull(speed), 1.0)
        else:
            pedal = want / car.brake
        if pedal < 0 and speed < 0.5:
            pedal = 0.0                             # the brake key would drive backwards
        steer, pedal = float(np.clip(steer, -1.0, 1.0)), 0.0 if abs(pedal) < 0.08 else float(np.clip(pedal, -1, 1))
        self.foresight.keys = (steer, float(np.sign(pedal)))
        return Command(pedal, steer, "driving")


class KeyMixer:
    """Turns a Command into the set of keys to hold this tick.

    Keys are all or nothing, so partial steering and braking are sent as
    pulses: a running total decides on each tick whether the key is down, and
    over time it is down for the commanded share of ticks.
    """

    def __init__(self, names: KeySettings = KeySettings()):
        self._names = names
        self._steer = self._pedal = 0.0

    @staticmethod
    def _pulse(total: float, value: float) -> tuple[float, int]:
        total += value
        press = 1 if total >= 0.5 else -1 if total <= -0.5 else 0
        return total - press, press

    def keys(self, cmd: Command) -> set[str]:
        if cmd.throttle * self._pedal < 0 or cmd.throttle == 0:
            self._pedal = 0.0                       # never finish a brake pulse after moving to the throttle
        self._steer, turn = self._pulse(self._steer, cmd.steer)
        self._pedal, push = self._pulse(self._pedal, cmd.throttle)
        held = set()
        if turn:
            held.add(self._names.left if turn > 0 else self._names.right)
        if push:
            held.add(self._names.accelerate if push > 0 else self._names.brake)
        return held

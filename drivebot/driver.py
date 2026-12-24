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
from dataclasses import dataclass

import numpy as np

from .config import CarProfile, DriveSettings, KeySettings

CURVE_WINDOW = 6.0       # metres either side over which a bend's curvature is measured
GRIP_RESERVE = 0.85      # share of the car's measured grip the plan uses
PEDAL_RESERVE = 0.85     # share of the car's measured braking and acceleration the plan uses
SEARCH_AHEAD = 80.0      # metres of line searched for the nearest point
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
    return min(1.0 / car.min_radius, car.turn_rate / v, car.fast_turn / (v * v))


class Plan:
    """Speed and acceleration for every point of a line, and its corners."""

    def __init__(self, line: np.ndarray, cfg: DriveSettings = DriveSettings(), car: CarProfile = CarProfile(),
                 speed: float = 0.0):
        """`line` is (M, 3): x, y and speed cap, evenly spaced. `speed` is the car's speed at its start."""
        self.cfg, self.car, self.line = cfg, car, line[:, :2]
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
        self.cornering = min(cfg.cornering, GRIP_RESERVE * car.grip, cfg.steering * car.fast_turn)
        limit = np.minimum(np.minimum(line[:, 2], 0.97 * car.top_speed),
                           np.minimum(np.sqrt(self.cornering / bend), cfg.steering * car.turn_rate / bend))
        limit = np.maximum(limit, cfg.corner_speed)
        limit[-1] = 0.0
        self.braking = min(cfg.braking, PEDAL_RESERVE * car.brake)
        v, b, ds = limit.tolist(), bend.tolist(), 2 * self.step
        for i in range(n - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + ds * self.braking * self._spare(v[i + 1], b[i])))
        v[0] = min(v[0], max(speed, 3.0))
        for i in range(1, n):
            push = PEDAL_RESERVE * car.accel * max(0.03, 1 - v[i - 1] / car.top_speed) * self._spare(v[i - 1], b[i])
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + ds * push))
        self.speed = np.array(v)
        self.accel = np.append(np.diff(self.speed ** 2) / ds, -self.braking)
        self.seconds = float((self.step / np.maximum(self.speed[:-1], 1.0)).sum())
        self.corners = self._find_corners()

    def _spare(self, speed: float, bend: float) -> float:
        """Share of the grip left for the pedals while cornering (the friction circle)."""
        used = min(1.0, speed * speed * bend / self.cornering)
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
        self.target = 0.0     # planned speed here, for display
        self.off = 0.0        # metres from the line
        self.index = 0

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

    def update(self, x: float, y: float, facing: float, speed: float, turn_rate: float = 0.0,
               limit: float = math.inf) -> Command:
        n, cfg, car = len(self.line), self.plan.cfg, self.plan.car
        # nearest line point, searched only around the last one so the car
        # cannot jump to a later part of a route that doubles back
        lo, hi = max(0, self.index - 5), min(n, self.index + int(SEARCH_AHEAD / self.step))
        d = np.hypot(self.line[lo:hi, 0] - x, self.line[lo:hi, 1] - y)
        self.index, self.off = lo + int(d.argmin()), float(d.min())
        if self.off > cfg.off_route:
            return Command(0.0, 0.0, "off-route")
        if self.remaining < cfg.arrive_within:
            return Command(-1.0 if speed > 1.0 else 0.0, 0.0, "arrived")

        # Steer from where the car will be when the keys take effect.
        t = car.steer_delay
        # In a fast bend the nose points further in than the car travels. What counts is where it goes.
        bend = float(self.plan.curvature[min(n - 1, self.index + int(speed * t / self.step))])
        course = facing - car.slip * bend * speed * speed
        mid, later = course + turn_rate * t / 2, course + turn_rate * t
        px, py = x - math.sin(mid) * speed * t, y + math.cos(mid) * speed * t
        pace = max(speed, 4.0)
        j = min(n - 1, self.index + int(round(speed * t / self.step)))
        along = float(self.plan.heading[j])
        side = -(px - self.line[j, 0]) * math.cos(along) - (py - self.line[j, 1]) * math.sin(along)   # left positive
        angle = math.remainder(later - along, math.tau)
        if abs(side) < 4.0 and abs(angle) < 0.7:
            # Follow the line's own bend where the turn will have built up, and
            # remove the offset and angle to it like a damped spring.
            k = min(n - 1, self.index + int(round(speed * (t + car.steer_lag) / self.step)))
            w = cfg.tracking
            wanted = float(self.plan.curvature[k]) - w * w * side / pace ** 2 - 1.8 * w * angle / pace
        else:
            # Far off: the arc that reaches a point further along the line.
            reach = cfg.lookahead_min + cfg.lookahead_time * speed
            tx, ty = self.line[min(n - 1, self.index + int((reach + speed * t) / self.step))]
            dist = max(math.hypot(tx - px, ty - py), 1.0)
            error = math.remainder(math.atan2(-(tx - px), ty - py) - later, math.tau)
            wanted = 2.0 * math.sin(error) / dist if abs(error) < math.pi / 2 else math.copysign(1.0, error)
        # The turn builds up slowly, so push harder while the car is not yet
        # turning as asked, and ease off early when it turns too much.
        lead = car.steer_lag / (car.steer_lag + 0.35)
        steer = (wanted + lead * (wanted - turn_rate / max(speed, 2.0))) / lock_curvature(car, speed)

        # Pedals: the planned acceleration, corrected for being faster or slower than planned.
        i = min(n - 1, self.index + int(round(speed * 0.15 / self.step)))
        if self.off > 3.0:                          # well off the line: come back gently
            limit = min(limit, max(5.0, float(self.plan.speed[i]) * (1.0 - 0.12 * (self.off - 3.0))))
        planned = float(self.plan.speed[i])
        self.target = min(planned, limit)
        want = (float(self.plan.accel[i]) if planned <= limit else 0.0) + 2.0 * (self.target - speed)
        pedal = want / (0.5 * car.accel) if want > 0 else want / car.brake
        if pedal < 0 and speed < 0.5:
            pedal = 0.0                             # the brake key would drive backwards
        return Command(0.0 if abs(pedal) < 0.08 else float(np.clip(pedal, -1, 1)),
                       float(np.clip(steer, -1.0, 1.0)), "driving")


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


class MotionEstimator:
    """Speed (negative backwards) and turn rate from successive fixes.

    A line fitted over a short window gives both, a little late and noisy. The
    speed is then blended with what the pedals should be doing to it, which
    removes most of the noise without adding delay.
    """
    WINDOW, TRUST = 0.35, 0.3        # seconds of fixes; time constant towards the measured speed

    def __init__(self):
        self._samples: list[tuple[float, float, float, float]] = []
        self._speed: float | None = None

    def reset(self) -> None:
        self._samples.clear()
        self._speed = None

    def update(self, t: float, x: float, y: float, facing: float, push: float = 0.0) -> tuple[float, float]:
        """`push` is the acceleration the pedals are asking for, m/s^2."""
        dt = 0.0
        if self._samples:
            last = self._samples[-1]
            dt = t - last[0]
            if dt > 1.5 or math.hypot(x - last[1], y - last[2]) > 8.0 + 50.0 * dt:
                self.reset()                  # paused, or moved by something other than driving
            else:
                facing = last[3] + math.remainder(facing - last[3], math.tau)
        self._samples.append((t, x, y, facing))
        while len(self._samples) > 3 and t - self._samples[0][0] > self.WINDOW:
            self._samples.pop(0)
        if len(self._samples) < 3:
            return self._speed or 0.0, 0.0
        s = np.array(self._samples)
        at = s[:, 0] - s[:, 0].mean()
        slope = at @ (s[:, 1:] - s[:, 1:].mean(axis=0)) / max(float(at @ at), 1e-9)
        # along the way the car points, so that reversing counts as negative
        measured = float(slope[1] * math.cos(facing) - slope[0] * math.sin(facing))
        if self._speed is None:
            self._speed = measured
        else:
            now = measured + push * (s[-1, 0] - s[0, 0]) / 2      # the fit is half a window old
            self._speed += push * dt
            self._speed += (now - self._speed) * min(1.0, dt / self.TRUST)
        return self._speed, float(slope[2])

"""Chooses keys by looking ahead: tries many, and presses what works out best.

Every tick the car's next second is simulated for a set of key sequences. The
first few ticks of each are spelled out key by key; after that the car is
steered back to the line by a simple rule. The sequence that stays closest to
the line at the planned speed wins, and its first keys are pressed. Since keys
are all or nothing and the car answers them in its own way (see tyres.py),
this beats computing one steering value and pulsing it.
"""
from __future__ import annotations

import math
from itertools import product

import numpy as np

from .tyres import GRAVITY, HEAVY, advance, angle_for, steer, wheel_angle

H = 0.05             # seconds per step
PARTS = 2            # the car is moved on this many times per step
STEPS = 18
SPELLED = 3          # steps whose steering key is tried out
FOLLOW = 0.06        # seconds the wheels take to get where they are wanted, once keys are no longer spelled out
SLOW = 0.6           # below this share of the planned speed brakes are no help: the car can turn as it is
ALOFT = 12.0         # how bad it is to be turning while the wheels are light: it cannot be stopped in the air
SLIDE, SLIDES = 0.3, 3.0     # how bad it is to slide sideways, and the m/s of it that are normal in a bend
FAR = 8.0            # metres; further off than this the line is out of reach for this method
_KEYS = np.array([(*s, p) for s in product((-1.0, 0.0, 1.0), repeat=SPELLED) for p in (1.0, 0.0, -1.0, -2.0)])   # -2: brakes on for all of them


def grip_left(plan, index, speed):
    """Share of its weight the car has on its wheels: over hilltops it gets light, landing it gets heavy."""
    return np.clip(1.0 - plan.crest[index] * speed * speed / GRAVITY, 0.0, HEAVY)


class Foresight:
    """Predicts with the car profile, in coordinates along and across the plan's line."""

    def __init__(self, plan):
        self.plan, self.car, self.step = plan, plan.car, plan.step
        self.wheel, self.keys = 0.0, (0.0, 0.0)        # steering input now, and the (steer, pedal) keys held
        self._sent: list[list[float]] = []             # [seconds ago it ended, steer, pedal] of keys not felt by the car yet
        cfg = plan.cfg
        self._w, self._side, self._over, self._gain = cfg.tracking, cfg.keep_line, cfg.keep_speed, cfg.hurry
        self._calm = cfg.calm
        self.hold = 1.0                                # grip there is now, as a share of what the profile says

    def held(self, dt: float) -> list[tuple[float, float, float]]:
        """Time passed with the last chosen keys held. The car feels keys `steer_delay` late.
        Returns what it did feel meanwhile: pieces of (seconds, steering input, pedal)."""
        felt = []
        self._sent.append([dt, *self.keys])
        total = sum(part[0] for part in self._sent)
        while self._sent and total > self.car.steer_delay + 1e-6:
            part = self._sent[0]
            used = min(part[0], total - self.car.steer_delay)
            for _ in range(pieces := max(1, math.ceil(used / 0.026))):
                before, self.wheel = self.wheel, float(steer(self.car, self.wheel, part[1], used / pieces))
                felt.append((used / pieces, (before + self.wheel) / 2, part[2]))
            part[0] -= used
            total -= used
            if part[0] <= 1e-6:
                self._sent.pop(0)
        return felt

    def _push(self, pedal: float, speed: float) -> float:
        return self.car.pull(speed) if pedal > 0 else -self.car.coast

    def key_for(self, side: float, speed: float, turn: float, wanted: float) -> float:
        """The steering key that brings the wheels closest to where the turn rate `wanted` needs them."""
        car, soon = self.car, self.wheel
        for t, key, _ in self._sent:
            soon = float(steer(car, soon, key, t))
        aim = float(angle_for(car, side, speed, turn, wanted, 1.0))
        return min((0.0, 1.0, -1.0), key=lambda key: abs(float(wheel_angle(car, steer(car, soon, key, 0.6 * H), speed)) - aim))

    def choose(self, index: float, off: float, angle: float, speed: float, limit: float, side: float = 0.0,
               turn: float = 0.0) -> tuple[float, float]:
        """(steer, pedal) keys for now. `index` is the place on the line (fractions count), `off` metres
        to its left, `angle` how far the car points to the left of it, `limit` a speed not to exceed,
        `side` how fast it slides to its left and `turn` how fast it turns."""
        car, plan = self.car, self.plan
        last = len(plan.curvature) - 1
        # what is already on its way: the keys pressed last still act during the delay
        wheel = self.wheel
        for t, key, pedal in self._sent:
            i = min(last, int(index))
            before, wheel = wheel, float(steer(car, wheel, key, t))
            bend = float(plan.curvature[i])
            index += speed * t / self.step
            off += (speed * math.sin(angle) + side) * t
            angle += (turn - bend * speed) * t
            lost = float(plan.drag[i]) * speed * speed + GRAVITY * float(plan.slope[i])
            side, speed, turn = map(float, advance(car, side, speed, turn, wheel_angle(car, (before + wheel) / 2, speed),
                                                   self._push(pedal, speed), pedal < 0, self.hold * grip_left(plan, i, speed), t))
            speed = max(1.0, speed - lost * t)
        n, h = len(_KEYS), H / PARTS
        pull, pedals = car.pull(speed), _KEYS[:, SPELLED]
        s, e, a = np.full(n, index), np.full(n, off), np.full(n, angle)
        v, u, r, w = np.full(n, max(speed, 1.0)), np.full(n, side), np.full(n, turn), np.full(n, wheel)
        front = wheel_angle(car, w, v)
        cost = 0.02 * (np.maximum(pedals, -1.0) != self.keys[1]) + self._calm * np.abs(_KEYS[:, 0])
        curvature, ceiling = plan.curvature, np.minimum(plan.ceiling, limit)
        lead, near = 0.12 / self.step, 1.0 - math.exp(-h / FOLLOW)
        for k in range(STEPS):
            i = np.minimum(s.astype(np.int64), last)
            bend, load = curvature[i], self.hold * grip_left(plan, i, v)
            lost = plan.drag[i] * v * v + GRAVITY * plan.slope[i]
            # pedals: as the speed plan asks
            want = (ceiling[np.minimum((s + v * H / self.step).astype(np.int64), last)] - v) / H + lost
            used = np.minimum(np.abs(bend) * v * v / np.maximum(car.grip * load, 1.0), 1.0)    # share of the grip the bend takes
            spare = np.sqrt(1.0 - used * used)
            slow = 1.0 - used if car.locks else spare        # locked wheels do not steer: braking and turning take turns
            push, brakes = np.clip(want, -car.brake * self.hold * slow - car.coast * (1.0 - slow), np.minimum(pull, 0.8 * car.grip * load * spare)), False
            if k < 1:
                push, brakes = np.where(pedals > 0, pull, -car.coast), pedals < 0
            elif k < SPELLED:
                brakes = pedals < -1
            there = curvature[np.minimum((s + v * lead).astype(np.int64), last)]
            for _ in range(PARTS):
                if k < SPELLED:
                    w = steer(car, w, _KEYS[:, k], h)
                    front = wheel_angle(car, w, v)
                else:
                    wanted = there * v - self._w * self._w * e / v - 1.8 * self._w * (a + u / v)
                    front = front + (angle_for(car, u, v, r, wanted, load) - front) * near
                s = s + v * np.cos(a) / np.maximum(1.0 - bend * e, 0.3) * h / self.step
                e = e + (v * np.sin(a) + u) * h
                a = a + (r - bend * v) * h
                u, v, r = advance(car, u, v, r, front, push, brakes, load, h)
                v = np.maximum(v - lost * h, 1.0)
            over = np.maximum(v - ceiling[np.minimum(s.astype(np.int64), last)] - 0.3, 0.0)
            cost = cost + H * (self._side * (e * e + 0.15 * e ** 4) + (v * a + u) ** 2 * 0.06 + self._over * over * over
                               + np.maximum(self.hold - load, 0.0) * ALOFT * (r - bend * v) ** 2
                               + SLIDE * np.maximum(np.abs(u) - SLIDES, 0.0) ** 2)
        cost = cost - self._gain * (s - index) * self.step
        if speed < SLOW * ceiling[min(last, int(index))]:
            cost = np.where(pedals < 0, np.inf, cost)
        self.cost = cost
        best = _KEYS[int(cost.argmin())]
        self.keys = (float(best[0]), max(float(best[SPELLED]), -1.0))
        return self.keys

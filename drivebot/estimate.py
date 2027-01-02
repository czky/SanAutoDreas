"""Where the car is and how it moves: a Kalman filter that knows the keys and the car.

Between pictures the car is predicted from the keys it is obeying and its
measured physics, then corrected with the radar reading. Readings that do not
fit the prediction count for less, the more they are off. If they keep
disagreeing, the prediction is wrong (the car hit something) and is dropped.

It also learns how much the tyres hold. In the rain that is about a fifth less,
which shows as soon as the car brakes hard or turns at its limit.
"""
from __future__ import annotations

import math

import numpy as np

from .config import CarProfile
from .tyres import advance, wheel_angle

AGE = 0.025               # seconds between what the radar picture shows and the moment it has been read
SPOT, TURN = 0.45, 0.015  # usual error of a reading: metres each way, radians
ODD = 3.3                 # readings further off than this many standard deviations lose weight
ODD_TIMES = 6             # ...and at least this many of them, however slowly they come
ODD_FOR = 0.5             # seconds of odd readings in a row before starting afresh; bad spells last up to 0.35
DRIFT = 2.3               # m/s^2 the predicted acceleration can be wrong by
SLIP, SWING = 1.2, 0.17   # m/s and rad/s the slide and the turn may change by per 0.05 s unforeseen
PUZZLED = 2.6             # times as much while readings do not fit
FREE = (20.0, 1.0, 0.5)   # all three when someone else presses the keys
_NUDGE = np.array([0.0, 0.0, 1e-4, 0.01, 0.01, 0.001, 0.0, 0.002])
HOLD = (0.6, 1.1)         # least and most grip believed, as a share of what the car profile says
UNSURE, CHANGES = 0.30, 0.02     # how far off it is at the start, and how much it changes in a second


class Estimate:
    """State: x, y, heading, speed (negative backwards), speed of sliding to the left, turn rate,
    by how much the acceleration differs from the model, and the grip as a share of the profile's."""

    def __init__(self, car: CarProfile):
        self.car = car
        self.hold, self._doubt = 1.0, UNSURE ** 2           # the grip, and the variance of its error
        self.reset()

    def reset(self) -> None:
        self.s: np.ndarray | None = None
        self._p = np.zeros((8, 8))
        self._odd, self._times = 0.0, 0
        self._recent: list[tuple[float, float, float, float]] = []      # age, x, y, facing

    @property
    def doubt(self) -> float:
        """How far off `hold` may well be."""
        return math.sqrt(self._doubt)

    def _ahead(self, s: np.ndarray, dt: float, wheel: float, pedal: float, lost: float, ours: bool, load: float) -> np.ndarray:
        """States `dt` later; one per column."""
        x, y, h, v, u, r, da, hold = s
        car, mid = self.car, h + r * dt / 2
        sin, cos = np.sin(mid), np.cos(mid)
        x, y, h = x - (sin * v + cos * u) * dt, y + (cos * v - sin * u) * dt, h + r * dt
        if ours and v[0] > 0.5:
            push = car.pull(float(v[0])) if pedal > 0 else -car.coast
            u, v, r = advance(car, u, v, r, wheel_angle(car, wheel, v), push, pedal < 0, load * hold, dt)
            v = np.maximum(v + (da - lost) * dt, 0.0)
        else:
            push = car.accel if ours and pedal > 0 else 0.0          # pulling away, whatever it was thought to do
            u, r, v = u * math.exp(-dt / 0.2), r * math.exp(-dt / 0.5), v + (push + da) * dt
        return np.array([x, y, h, v, u, r, da * math.exp(-dt / 0.6), hold])

    def predict(self, dt: float, wheel: float = 0.0, pedal: float = 0.0, lost: float = 0.0, ours: bool = True,
                load: float = 1.0) -> None:
        """Moves the state on by `dt` with this steering input and pedal. `lost`: m/s^2 lost to hills and air,
        `load`: share of the weight on the wheels, `ours`: false if the keys are not known."""
        if self.s is None or dt <= 0:
            return
        states = self._ahead(self.s[:, None] + np.column_stack([np.zeros(8), np.diag(_NUDGE)]), dt, wheel, pedal, lost, ours, load)
        f = np.eye(8)
        for k in np.flatnonzero(_NUDGE):
            f[:, k] = (states[:, k + 1] - states[:, 0]) / _NUDGE[k]
        f[:6, 6], f[6, 6] = 0.0, math.exp(-dt / 0.6)
        f[3, 6] = dt
        self.s, going = states[:, 0], abs(self.s[3]) > 0.5
        drift, slip, swing = (DRIFT, SLIP, SWING) if ours else FREE
        more = (PUZZLED if self._odd else 1.0) ** 2 * dt / 0.05
        self._p = f @ self._p @ f.T + np.diag([1e-4, 1e-4, 1e-6, (0.6 * dt) ** 2, slip ** 2 * more if going else 1e-4,
                                               swing ** 2 * more, drift ** 2 * (1 - math.exp(-dt / 0.3)), CHANGES ** 2 * dt])

    def correct(self, dt: float, x: float, y: float, facing: float) -> None:
        """Takes in a reading. `dt`: seconds since the last one."""
        if self._recent:
            facing = self._recent[-1][3] + math.remainder(facing - self._recent[-1][3], math.tau)
        self._recent = [(a + dt, *rest) for a, *rest in self._recent if a + dt < 0.4] + [(0.0, x, y, facing)]
        if self.s is None:
            return self._start()
        sx, sy, h, v, u = self.s[:5]
        sin, cos = math.sin(h), math.cos(h)
        gap = np.array([x - (sx + (sin * v + cos * u) * AGE), y - (sy - (cos * v - sin * u) * AGE), math.remainder(facing - h, math.tau)])
        m = np.zeros((3, 8))
        m[0, 0] = m[1, 1] = m[2, 2] = 1.0
        m[0, 3], m[1, 3] = sin * AGE, -cos * AGE
        m[0, 2], m[1, 2] = cos * v * AGE, sin * v * AGE
        noise = np.array([SPOT ** 2, SPOT ** 2, TURN ** 2])
        spread = m @ self._p @ m.T
        off_spot = math.sqrt(float(gap[:2] @ np.linalg.solve(spread[:2, :2] + np.diag(noise[:2]), gap[:2])))
        off_turn = abs(gap[2]) / math.sqrt(spread[2, 2] + noise[2])
        if off_spot > ODD or off_turn > 2 * ODD:
            self._odd, self._times = self._odd + dt, self._times + 1
            if self._odd > ODD_FOR and self._times >= ODD_TIMES or math.hypot(gap[0], gap[1]) > 30.0:
                return self._start()
        else:
            self._odd, self._times = 0.0, 0
        noise[:2] *= max(1.0, off_spot / ODD * 2.0) ** 4 if off_spot > ODD else 1.0
        noise[2] *= max(1.0, off_turn / ODD) ** 4
        gain = self._p @ m.T @ np.linalg.inv(spread + np.diag(noise))
        self.s = self.s + gain @ gap
        self._p = (np.eye(8) - gain @ m) @ self._p
        self.s[7] = min(max(self.s[7], HOLD[0]), HOLD[1])
        self.hold, self._doubt = float(self.s[7]), float(self._p[7, 7])

    def _start(self) -> None:
        """Afresh from the last readings alone."""
        s = np.array(self._recent)
        x, y, facing = s[-1, 1:]
        speed = 0.0 if self.s is None else float(self.s[3])
        if len(s) >= 3 and np.ptp(s[:, 0]) > 0.08 and math.hypot(*(s[-1, 1:3] - s[0, 1:3])) < 8.0 + 50.0 * np.ptp(s[:, 0]):
            at = s[:, 0].mean() - s[:, 0]
            vx, vy = (at @ (s[:, 1:3] - s[:, 1:3].mean(axis=0))) / float(at @ at)
            speed = float(vy * math.cos(facing) - vx * math.sin(facing))
        self.s = np.array([x, y, facing, speed, 0.0, 0.0, 0.0, self.hold])
        self._p = np.diag([SPOT ** 2, SPOT ** 2, TURN ** 2, 16.0, 4.0, 0.1, 4.0, self._doubt])
        self._odd, self._times = 0.0, 0

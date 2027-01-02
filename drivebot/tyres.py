"""How the car moves: two axles whose tyres hold up to a limit and give less once they slide.

The game itself works this way. The steering follows the key with a short lag
and is then raised to a power, so short taps do little and it springs back
faster than it builds up. Each axle pushes against its own sideways speed.
Past its grip it slides with only part of it: the front running wide, the
back stepping out. Locked wheels push straight against the way they move,
which is why braking and turning do not mix. All functions take plain numbers
or arrays. Left and counter-clockwise are positive.
"""
from __future__ import annotations

import numpy as np

from .config import CarProfile


def steer(car: CarProfile, held, key, dt: float):
    """The steering input `dt` later with this key (1 left, 0 none, -1 right)."""
    return held + (key - held) * (1.0 - np.exp(-dt / car.steer_lag))


def wheel_angle(car: CarProfile, held, speed):
    """Angle of the front wheels for a steering input, radians."""
    return np.sign(held) * np.abs(held) ** car.steer_power * car.steer_lock / (1.0 + car.steer_fade * np.maximum(speed, 0.0))


def angle_for(car: CarProfile, side, speed, turn, wanted, load):
    """Wheel angle that brings the car to the turn rate `wanted`, but never past what the front tyres hold.
    It follows the slide (`side`, `turn`), so with the tail out it steers against it."""
    v, hold = np.maximum(speed, 1.0), car.grip * car.balance * load / car.stiffness
    push = np.clip(wanted * v * car.rear / (car.front + car.rear) / car.stiffness + car.front * (wanted - turn), -hold, hold)
    return np.clip((side + car.front * turn + push) / v, -car.steer_lock, car.steer_lock)


def advance(car: CarProfile, side, speed, turn, angle, push, braking, load, dt: float):
    """(speed to the left, speed forward, turn rate) `dt` later. `push`: m/s^2 from the engine,
    `braking`: brakes on, `load`: share of the weight on the wheels."""
    sin, cos = np.sin(angle), np.cos(angle)
    out, rolls = side + car.front * turn, speed
    near, far = out * cos - speed * sin, side - car.rear * turn              # sideways speed of the front and back tyres
    ahead = speed * cos + out * sin
    locks = car.brake > 0.95 * car.grip        # strong brakes stop the wheels: wherever those point, they push against the way they slide
    total = []
    for slip, roll, share in ((near, ahead, car.balance), (far, rolls, 1.0 - car.balance)):
        across = -slip * car.stiffness
        drag = np.where(locks, -roll * car.stiffness, -np.clip(roll / max(dt, 1e-3), -car.brake, car.brake) * 0.5)
        along = np.where(braking, drag, push * 0.5)
        limit = np.where(braking, np.maximum(car.brake, car.grip), car.grip) * share * load
        size = np.hypot(along, across)
        keep = np.where(size > limit, np.where(braking, 1.0, car.sliding) * limit / np.maximum(size, 1e-6), 1.0)
        total.append((along * keep, across * keep))
    (fx, fy), (bx, by) = total
    left = fx * sin + fy * cos
    return (side + (left + by - turn * speed) * dt, speed + (fx * cos - fy * sin + bx + turn * side) * dt,
            turn + (left * car.front - by * car.rear) / car.spin * dt)


GRAVITY = 20.0       # m/s^2 in this game
HEAVY = 1.4          # the tyres hold more when a landing presses them down, up to this many times the weight


class Ride:
    """The body on its springs, which follows hills late and smoothly. Fitted to the vertical motion of 12 laps.

    The springs can push but not pull: past a hilltop the car is light for a moment, or flies.
    """
    STIFF, DAMPING, MOST = 5.0, 1.0, 2.5     # natural frequency in rad/s, 1 = no bouncing, largest push in weights
    AXLE = 1.4                               # metres from the middle to each axle

    def __init__(self, front: float, back: float):
        self._ground = (front, back)
        self._body, self._rise = (front + back) / 2, 0.0

    def step(self, front: float, back: float, dt: float) -> float:
        """Ground heights under the axles now, `dt` after the last ones. Returns the weight on the wheels, 1 at rest."""
        push = 0.0
        for now, before in zip((front, back), self._ground):
            squeezed = now - self._body + GRAVITY / self.STIFF ** 2
            if squeezed > 0.0:
                climbing = min(max((now - before) / dt, -12.0), 12.0)
                force = self.STIFF ** 2 * squeezed + 2 * self.DAMPING * self.STIFF * (climbing - self._rise)
                push += min(max(force, 0.0), self.MOST * GRAVITY) / 2
        self._ground = (front, back)
        self._rise += (push - GRAVITY) * dt
        self._body += self._rise * dt
        return push / GRAVITY

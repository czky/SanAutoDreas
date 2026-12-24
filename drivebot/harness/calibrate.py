"""Measures how a car answers the steering keys and saves it as a profile.

The car weaves down an airport runway with the same pulsed key presses the
driver uses, and a turn model (strength, lag, delay) is fitted to how its
heading responded. Acceleration and braking are timed with the key held.
Steering is not, because the game answers short pulses much less than a
held key.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .. import SETTINGS, keys
from ..config import car_path
from ..drive import KeyState
from ..driver import Command, KeyMixer
from .bench import Bench

RUNWAY = (1450.0, -2493.0, 13.6, -math.pi / 2)     # Los Santos International, facing east
DT = 0.05
SLOW, TOWN, FAST = 6.5, 12.0, 28.0      # m/s: steering is measured at each
WEAVE = [(0.5, 0.9), (-0.5, 1.8), (0.5, 0.9), (1.0, 0.6), (-1.0, 1.2), (1.0, 0.6),
         (0.3, 0.9), (-0.3, 1.8), (0.3, 0.9), (0.7, 0.7), (-0.7, 1.4), (0.7, 0.7)]      # (steer, seconds)
SMOOTH = 3                     # samples either side for the turn-rate estimate


def fit(t: np.ndarray, heading: np.ndarray, key: np.ndarray) -> tuple[float, float, float, float]:
    """(turn rate per key, lag, delay, correlation) that best explain the heading. `key` is 1 left, -1 right."""
    grid = np.arange(t[0], t[-1], DT)
    h = np.interp(grid, t, np.unwrap(heading))
    k = key[np.searchsorted(t, grid, side="right") - 1]
    n = SMOOTH
    yaw = (h[2 * n:] - h[:-2 * n]) / (2 * n * DT)
    best = (0.0, 0.0, 0.0, -1.0)
    for lag in np.arange(0.05, 1.01, 0.05):
        wheel = np.zeros(len(k))
        for i in range(1, len(k)):
            wheel[i] = wheel[i - 1] + (k[i - 1] - wheel[i - 1]) * min(1.0, DT / lag)
        for steps in range(8):
            moved = np.concatenate([np.zeros(steps), wheel[:len(wheel) - steps]])
            smooth = np.convolve(moved, np.ones(2 * n + 1) / (2 * n + 1), "same")[n:-n]
            r = float(np.corrcoef(smooth, yaw)[0, 1])
            if r > best[3]:
                best = (float(smooth @ yaw / (smooth @ smooth)), float(lag), steps * DT, r)
    return best


def weave(bench: Bench, speed: float, pattern=WEAVE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drives the pattern; returns times, headings and the steering key at each tick."""
    names, held, mixer, log = SETTINGS.keys, KeyState(), KeyMixer(SETTINGS.keys), []
    try:
        bench.place_car(*RUNWAY)
        deadline = time.monotonic() + 15
        while bench.game.truth().speed < speed and time.monotonic() < deadline:
            bench.need_focus()
            held.hold({names.accelerate})
            time.sleep(0.02)
        for steer, seconds in pattern:
            for _ in range(round(seconds / DT)):
                began = time.monotonic()
                bench.need_focus()
                truth = bench.game.truth()
                down = mixer.keys(Command(1.0 if truth.speed < speed else 0.0, steer, "driving"))
                held.hold(down)
                log.append((began, truth.heading, (names.left in down) - (names.right in down)))
                time.sleep(max(0.0, DT - (time.monotonic() - began)))
        held.hold({names.brake})
        time.sleep(1.5)
    finally:
        held.release()
    return tuple(np.array(log).T)


def straight(bench: Bench) -> tuple[float, float, float]:
    """(acceleration from standstill, top speed, full braking), flat out down the runway and then hard on the brakes."""
    names, held = SETTINGS.keys, KeyState()
    runs = []
    try:
        bench.place_car(*RUNWAY)
        for key, done in ((names.accelerate, lambda q: q.x > RUNWAY[0] + 480 or not q.in_vehicle), (names.brake, lambda q: q.speed < 2.0)):
            log, began = [], time.monotonic()
            held.hold({key})
            while time.monotonic() - began < 20.0:
                bench.need_focus()
                truth = bench.game.truth()
                log.append((time.monotonic() - began, truth.speed))
                if done(truth):
                    break
                time.sleep(0.01)
            runs.append(np.array(log).T)
    finally:
        held.release()
    t, v = runs[0]
    grid = np.arange(0.3, t[-1], 0.1)
    speed = np.interp(grid, t, v)
    push = np.gradient(np.convolve(speed, np.ones(5) / 5, "same"), grid)[4:-4]
    fade, start = np.polyfit(speed[4:-4], push, 1)           # acceleration falls about evenly with speed
    top = max(float(v.max()), float(-start / min(fade, -1e-3)))
    t, v = runs[1]
    keep = (v > 3.0) & (v < 0.9 * v.max())
    return float(start), min(top, 90.0), abs(float(np.polyfit(t[keep], v[keep], 1)[0]))


def grip(bench: Bench) -> float:
    """Sideways acceleration the car holds with the steering key down, by how its path (not its nose) bends."""
    names, held, found = SETTINGS.keys, KeyState(), []
    try:
        for speed in (18.0, 26.0, 34.0):
            bench.place_car(*RUNWAY)
            held.hold({names.accelerate})
            deadline = time.monotonic() + 12
            while bench.game.truth().speed < speed and time.monotonic() < deadline:
                bench.need_focus()
                time.sleep(0.01)
            held.hold({names.left})
            log, began = [], time.monotonic()
            while time.monotonic() - began < 1.1:
                truth = bench.game.truth()
                log.append((time.monotonic() - began, truth.x, truth.y))
                time.sleep(0.01)
            held.hold({names.brake})
            time.sleep(1.2)
            held.release()
            t, x, y = np.array(log).T
            grid = np.arange(0.0, t[-1], 0.05)
            vx, vy = np.gradient(np.interp(grid, t, x), grid), np.gradient(np.interp(grid, t, y), grid)
            course = np.unwrap(np.arctan2(-vx, vy))
            late = grid > 0.45
            bend = float(np.polyfit(grid[late], course[late], 1)[0])
            found.append(bend * float(np.hypot(vx, vy)[late].mean()))
            print(f"at {speed:.0f} m/s: {found[-1]:.1f} m/s2 sideways")
    finally:
        held.release()
    return float(np.median(found))


def main(name: str) -> None:
    bench = Bench()
    print(bench.get_in_car())
    rate, lag, delay, r = fit(*weave(bench, TOWN))
    print(f"at {TOWN:.0f} m/s: turns {rate:.2f} rad/s, lag {lag:.2f} s, delay {delay:.2f} s (fit {r:.2f})")
    slow, _, _, r_slow = fit(*weave(bench, SLOW))
    fast, _, _, r_fast = fit(*weave(bench, FAST, WEAVE[:6]))
    print(f"at {SLOW:.0f} m/s: {slow:.2f} rad/s (fit {r_slow:.2f}); at {FAST:.0f} m/s: {fast:.2f} rad/s (fit {r_fast:.2f})")
    r = min(r, r_slow, r_fast)
    radius, fast_turn = float(np.clip(SLOW / max(slow, 0.1), 3.5, 12.0)), fast * FAST
    accel, top, brake = straight(bench)
    print(f"accelerates {accel:.1f} m/s2, top speed {top * 3.6:.0f} km/h, brakes {brake:.1f} m/s2")
    side = grip(bench)
    if r < 0.7 or not 0.2 < rate < 3.0 or not 1.0 < accel < 30.0 or not 2.0 < brake < 40.0 or not 3.0 < side < 40.0:
        raise SystemExit("the car's movement does not match its steering well enough; nothing saved")
    path = car_path(name)
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"turn_rate = {rate:.2f}\nmin_radius = {radius:.1f}\nfast_turn = {fast_turn:.1f}\n"
                    f"steer_lag = {lag:.2f}\nsteer_delay = {delay:.2f}\n"
                    f"accel = {accel:.1f}\nbrake = {brake:.1f}\n"
                    f"grip = {side:.1f}\ntop_speed = {top:.0f}\n", encoding="utf-8")
    print(f'saved {path}. Use it with  car = "{name}"  in config.toml')

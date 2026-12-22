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
from ..config import CarProfile, car_path
from ..drive import KeyState
from ..driver import Command, KeyMixer
from .bench import Bench

RUNWAY = (1450.0, -2493.0, 13.6, -math.pi / 2)     # Los Santos International, facing east
DT = 0.05
SPEED = 12.0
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


def weave(bench: Bench) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drives the pattern; returns times, headings and the steering key at each tick."""
    names, held, mixer, log = SETTINGS.keys, KeyState(), KeyMixer(SETTINGS.keys), []
    try:
        bench.place_car(*RUNWAY)
        deadline = time.monotonic() + 15
        while bench.game.truth().speed < SPEED and time.monotonic() < deadline:
            bench.need_focus()
            held.hold({names.accelerate})
            time.sleep(0.02)
        for steer, seconds in WEAVE:
            for _ in range(round(seconds / DT)):
                began = time.monotonic()
                bench.need_focus()
                truth = bench.game.truth()
                down = mixer.keys(Command(1.0 if truth.speed < SPEED else 0.0, steer, "driving"))
                held.hold(down)
                log.append((began, truth.heading, (names.left in down) - (names.right in down)))
                time.sleep(max(0.0, DT - (time.monotonic() - began)))
        held.hold({names.brake})
        time.sleep(1.5)
    finally:
        held.release()
    return tuple(np.array(log).T)


def pedals(bench: Bench) -> tuple[float, float]:
    """(acceleration from low speed, full braking) in m/s^2, each over a stretch with the key held."""
    names, held, out = SETTINGS.keys, KeyState(), []
    try:
        bench.place_car(*RUNWAY)
        for key, done in ((names.accelerate, lambda v: v > 20.0), (names.brake, lambda v: v < 2.0)):
            log, began = [], time.monotonic()
            held.hold({key})
            while time.monotonic() - began < 8.0:
                bench.need_focus()
                log.append((time.monotonic(), bench.game.truth().speed))
                if done(log[-1][1]):
                    break
                time.sleep(0.01)
            t, v = np.array(log).T
            keep = (v > 3.0) & (v < 18.0)
            out.append(abs(float(np.polyfit(t[keep] - t[0], v[keep], 1)[0])))
    finally:
        held.release()
    return out[0], out[1]


def main(name: str) -> None:
    bench = Bench()
    print(bench.get_in_car())
    rate, lag, delay, r = fit(*weave(bench))
    print(f"turns {rate:.2f} rad/s, lag {lag:.2f} s, delay {delay:.2f} s (fit {r:.2f})")
    accel, brake = pedals(bench)
    print(f"accelerates {accel:.1f} m/s2, brakes {brake:.1f} m/s2")
    if r < 0.7 or not 0.2 < rate < 3.0 or not 1.0 < accel < 30.0 or not 2.0 < brake < 40.0:
        raise SystemExit("the car's movement does not match its steering well enough; nothing saved")
    path = car_path(name)
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"turn_rate = {rate:.2f}\nmin_radius = {CarProfile().min_radius}\n"
                    f"steer_lag = {lag:.2f}\nsteer_delay = {delay:.2f}\n"
                    f"accel = {accel:.1f}\nbrake = {brake:.1f}\n", encoding="utf-8")
    print(f'saved {path}. Use it with  car = "{name}"  in config.toml')

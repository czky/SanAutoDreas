"""Measures how a car drives and saves it as a profile.

On an airport runway the car is timed in a straight line, then thrown about:
taps, held steering with and without throttle, and braking in a bend. The
numbers of the tyre model (tyres.py) are then searched for until it predicts
what the car did over the next half second, from every moment of those tests.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, fields, replace
from types import SimpleNamespace

import numpy as np

from .. import SETTINGS, keys
from ..config import CarProfile, car_path
from ..drive import KeyState
from ..tyres import advance, steer, wheel_angle
from .bench import Bench

RUNWAY = (1450.0, -2493.0, 13.6, -math.pi / 2)     # Los Santos International, facing east
THICK_AIR = 0.0011             # not measured: as found for the Infernus, and most cars are as slippery
TAPS = [(1, 1, 0.1), (0, 1, 0.3), (-1, 1, 0.15), (0, 1, 0.3), (1, 1, 0.2), (-1, 1, 0.2), (0, 1, 0.3)]
# (speed to reach first, [(steering: 1 left, -1 right; pedal: 1 gas, -1 brake; seconds), ...])
MANOEUVRES = [
    (10.0, TAPS + [(1, 1, 0.9), (0, 1, 0.5)]),
    (11.0, [(1, 0, 1.2), (0, 0, 0.3)]),
    (14.0, [(-1, 0, 1.0), (1, 0, 0.8)]),
    (18.0, TAPS + [(-1, 1, 0.8), (0, 1, 0.5)]),
    (24.0, [(1, 0, 0.9), (0, 0, 0.4), (-1, 0, 0.9), (0, 0, 0.4)]),
    (24.0, [(-1, 0, 0.4), (-1, -1, 0.5), (-1, 0, 0.4), (0, 0, 0.3)]),
    (30.0, TAPS + [(1, 1, 0.5), (-1, 1, 0.4), (0, 1, 0.4)]),
    (36.0, [(1, 0, 0.7), (0, 0, 0.5), (-1, 0, 0.3), (-1, -1, 0.4), (0, 0, 0.3)]),
]
LEAD = 0.7                                 # seconds of going straight before each, with its first pedal
H, AHEAD, BEFORE = 0.02, 25, 30            # seconds per step; steps predicted, and steps of keys looked back on
# What is searched for: (least, most, first guess)
SEARCH = {"steer_lag": (0.02, 0.3, 0.06), "steer_power": (1.0, 6.0, 3.0), "steer_lock": (0.3, 0.8, 0.5),
          "steer_fade": (0.0, 0.05, 0.005), "steer_delay": (0.0, 0.1, 0.03), "front": (1.0, 2.8, 1.8), "rear": (1.0, 2.8, 1.6),
          "spin": (0.8, 12.0, 4.5), "stiffness": (4.0, 30.0, 11.0), "grip": (9.0, 35.0, 20.0), "sliding": (0.6, 1.0, 0.92),
          "balance": (0.35, 0.6, 0.45)}


@dataclass
class Run:
    """One recorded manoeuvre: times, place, velocity and the keys held, a value per moment."""
    t: np.ndarray
    heading: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    steering: np.ndarray
    pedal: np.ndarray


def _windows(runs: list[Run], every: int = 3) -> tuple[np.ndarray, ...]:
    """Every moment of the runs as a question: keys from shortly before it, and what the car did after it."""
    steering, pedals, truth = [], [], []
    for q in runs:
        fresh = np.r_[True, np.diff(q.vx) != 0]                 # the game may not have moved between two looks
        grid = np.arange(q.t[0], q.t[-1], H)
        head, vx, vy = (np.interp(grid, q.t[fresh], v[fresh]) for v in (np.unwrap(q.heading), q.vx, q.vy))
        turn = np.convolve(np.gradient(head, H), np.ones(3) / 3, "same")
        side, ahead = -vx * np.cos(head) - vy * np.sin(head), -vx * np.sin(head) + vy * np.cos(head)
        held = np.clip(np.searchsorted(q.t, grid, side="right") - 1, 0, len(q.t) - 1)
        for i in range(BEFORE, len(grid) - AHEAD - 1, every):
            if ahead[i:i + AHEAD].min() > 3.0:
                j = np.arange(i, i + AHEAD + 1)
                steering.append(q.steering[held[i - BEFORE:i + AHEAD]])
                pedals.append(q.pedal[held[i - BEFORE:i + AHEAD]])
                truth.append((side[j], ahead[j], turn[j], head[j] - head[i]))
    return np.array(steering, float), np.array(pedals, float), np.array(truth)


def _errors(windows, tried: np.ndarray, car: CarProfile) -> np.ndarray:
    """How badly each candidate predicts the windows. Rows of `tried` hold the values of SEARCH."""
    steering, pedals, truth = windows
    p = SimpleNamespace(**{name: tried[:, i, None] for i, name in enumerate(SEARCH)}, brake=car.brake)
    count, late = (len(tried), len(truth)), tried[:, list(SEARCH).index("steer_delay")] / H
    whole = np.floor(late + 1e-9).astype(int)
    part = (late - whole)[:, None]

    def felt(held, j):
        return (np.stack([held[:, max(0, j - k)] for k in whole]) * (1 - part)
                + np.stack([held[:, max(0, j - k - 1)] for k in whole]) * part)

    wheel = np.zeros(count)
    for j in range(BEFORE):
        wheel = steer(p, wheel, felt(steering, j), H)
    side, speed, turn = (np.broadcast_to(truth[:, k, 0], count).copy() for k in range(3))
    turned, wrong = np.zeros(count), np.zeros(count)
    for j in range(AHEAD):
        pedal = np.round(felt(pedals, BEFORE + j))
        wheel = steer(p, wheel, felt(steering, BEFORE + j), H)
        push = np.where(pedal > 0, np.interp(speed, np.arange(len(car.pulls)) * 5.0, car.pulls), -car.coast)
        side, speed, turn = advance(p, side, speed, turn, wheel_angle(p, wheel, speed), push, pedal < 0, 1.0, H)
        turned = turned + turn * H
        real = truth[:, :, j + 1]
        wrong += np.minimum(100 * (turned - real[:, 3]) ** 2 + ((side - real[:, 0]) / 2) ** 2
                            + ((turn - real[:, 2]) / 0.56) ** 2 + ((speed - real[:, 1]) / 3) ** 2, 30.0)
    return wrong.mean(axis=1) / AHEAD


def fit(runs: list[Run], car: CarProfile, rounds: int = 250, seed: int = 0) -> tuple[CarProfile, float]:
    """The car whose tyres explain the runs best, and how far off it still is (below 1 is good).
    `car` must have the straight-line numbers already. Narrows a random search down, from several starts."""
    windows, rng = _windows(runs), np.random.default_rng(seed)
    low, high, guess = (np.array(v) for v in zip(*SEARCH.values()))
    found = []
    for _ in range(3):
        middle, width = np.clip(guess * np.exp(rng.normal(0, 0.1, len(guess))), low, high), (high - low) * 0.2
        best, least = middle, math.inf
        for _ in range(rounds):
            tried = np.clip(middle + width * rng.normal(size=(24, len(low))), low, high)
            tried[0] = best
            wrong = _errors(windows, tried, car)
            order = np.argsort(wrong)[:7]
            if wrong[order[0]] < least:
                best, least = tried[order[0]].copy(), float(wrong[order[0]])
            middle = 0.3 * middle + 0.7 * tried[order].mean(axis=0)
            width = np.maximum(0.6 * width + 0.48 * tried[order].std(axis=0), (high - low) * 0.002)
        found.append((least, best))
    least, best = min(found, key=lambda q: q[0])
    return replace(car, **{name: round(float(v), 4) for name, v in zip(SEARCH, best)}), least


def throw_about(bench: Bench, speed: float, script) -> Run:
    """Drives one manoeuvre on the runway."""
    names, held, log = SETTINGS.keys, KeyState(), []
    try:
        bench.place_car(*RUNWAY)
        held.hold({names.accelerate})
        deadline = time.monotonic() + 15
        while bench.game.truth().speed < speed and time.monotonic() < deadline:
            bench.need_focus()
            time.sleep(0.005)
        for steering, pedal, seconds in [(0, script[0][1], LEAD), *script]:
            held.hold({k for k, on in ((names.left, steering > 0), (names.right, steering < 0),
                                       (names.accelerate, pedal > 0), (names.brake, pedal < 0)) if on})
            until = time.monotonic() + seconds
            while time.monotonic() < until:
                bench.need_focus()
                truth = bench.game.truth()
                log.append((time.monotonic(), truth.heading, *truth.velocity[:2], steering, pedal))
                time.sleep(0.005)
        held.hold({names.brake})
        time.sleep(1.5)
    finally:
        held.release()
    return Run(*np.array(log).T)


def straight(bench: Bench) -> dict:
    """Acceleration at 0, 5, 10... m/s, top speed, coasting and full braking: flat out down the runway,
    then nothing, then hard on the brakes."""
    names, held = SETTINGS.keys, KeyState()
    runs = []
    try:
        bench.place_car(*RUNWAY)
        coasting = []
        for key, done in ((names.accelerate, lambda q: q.x > RUNWAY[0] + 480 or not q.in_vehicle),
                          (None, lambda q: coasting.append(0) or len(coasting) > 90), (names.brake, lambda q: q.speed < 2.0)):
            log, began = [], time.monotonic()
            held.hold({key} if key else set())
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
    grid = np.arange(0.15, t[-1], 0.1)
    speed = np.interp(grid, t, v)
    push = np.gradient(speed, grid)
    pulls = []
    for at in np.arange(0.0, float(v.max()) + 2.5, 5.0):
        near = np.abs(speed - at) < 2.5
        if near.any():
            pulls.append(round(float(np.median(push[near])), 1))
    fade, start = np.polyfit(speed[-30:], push[-30:], 1)     # near the top the rest of the way is about a straight line
    top = min(90.0, max(float(v.max()), float(-start / min(fade, -1e-3))))
    while 5.0 * len(pulls) < top:
        pulls.append(round(max(0.1, float(start + fade * 5.0 * len(pulls))), 1))
    coast = abs(float(np.polyfit(*runs[1][:, runs[1][0] > 0.3], 1)[0]))
    t, v = runs[2]
    keep = (v > 3.0) & (v < 0.9 * v.max())
    return dict(accel=pulls[0], pulls=tuple(pulls), top_speed=round(top), coast=round(coast, 1),
                brake=round(abs(float(np.polyfit(t[keep], v[keep], 1)[0])), 1), thick_air=THICK_AIR)


def main(name: str) -> None:
    bench = Bench()
    print(bench.get_in_car())
    car = CarProfile(name, **straight(bench))
    print(f"accelerates {car.accel:.1f} m/s2, top speed {car.top_speed * 3.6:.0f} km/h, coasts {car.coast:.1f} m/s2, "
          f"brakes {car.brake:.1f} m/s2")
    runs = [throw_about(bench, min(speed, 0.6 * car.top_speed), script) for speed, script in MANOEUVRES]
    print("working out the tyres, about a minute...", flush=True)
    car, wrong = fit(runs, car)
    print(f"corners at up to {car.cornering:.1f} m/s2, turns within {car.min_radius:.1f} m, steering lag {car.steer_lag:.2f} s "
          f"(prediction error {wrong:.2f})")
    if wrong > 3.0 or not 1.0 < car.accel < 30.0 or not 2.0 < car.brake < 40.0:
        raise SystemExit("the car's movement does not match the model well enough; nothing saved")
    path = car_path(name)
    path.parent.mkdir(exist_ok=True)
    values = {f.name: getattr(car, f.name) for f in fields(CarProfile) if f.name != "name"}
    path.write_text("".join(f"{k} = {list(v) if isinstance(v, tuple) else v}\n" for k, v in values.items()), encoding="utf-8")
    print(f'saved {path}. Use it with  car = "{name}"  in config.toml')

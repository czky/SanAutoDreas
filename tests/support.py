"""Test helpers: one simulated drive, a made-up road graph, and a skip for tests that need the game's files."""
import math
import unittest

import numpy as np

from drivebot import GAME_DIR
from drivebot.config import CarProfile, KeySettings
from drivebot.driver import KeyMixer, Plan, RouteFollower
from drivebot.estimate import AGE, Estimate
from drivebot.harness.sim import DT, SimCar
from drivebot.paths import RoadGraph

needs_game = unittest.skipUnless((GAME_DIR / "data" / "Paths" / "NODES0.DAT").exists(), "needs the game's files")


def car_on(line, profile=CarProfile()) -> SimCar:
    """A simulated car at the start of a line, facing along it."""
    d = line[2, :2] - line[0, :2]
    return SimCar(float(line[0, 0]), float(line[0, 1]), math.atan2(-d[0], d[1]), profile)


def simulate(line, cfg, profile, car, seconds=900.0):
    """Drives `car` along `line`. Returns (status, seconds taken, furthest from the line, top speed)."""
    follower, mixer, motion, names = RouteFollower(Plan(line, cfg, profile)), KeyMixer(), Estimate(profile), KeySettings()
    t = worst = top = 0.0
    while t < seconds:
        for seconds_held, wheel, pedal in follower.foresight.held(DT):
            motion.predict(seconds_held, wheel, pedal)
        ahead, aside = car.speed * AGE, car.side * AGE            # the radar shows where it was a moment ago
        motion.correct(DT, car.x + math.sin(car.heading) * ahead + math.cos(car.heading) * aside,
                       car.y - math.cos(car.heading) * ahead + math.sin(car.heading) * aside, car.heading)
        x, y, facing, speed, side, turn = map(float, motion.s[:6])
        cmd = follower.update(x, y, facing, speed, turn, side=side)
        if cmd.status != "driving":
            return cmd.status, t, worst, top
        down = mixer.keys(cmd)
        follower.foresight.keys = ((names.left in down) - (names.right in down) + 0.0,
                                   (names.accelerate in down) - (names.brake in down) + 0.0)
        car.step(down, names)
        worst = max(worst, follower.off)
        top, t = max(top, car.speed), t + DT
    return "timeout", t, worst, top


def grid_town(size=6, block=100.0) -> RoadGraph:
    """A square grid of two-way streets, nodes numbered row by row."""
    pos = np.array([(c * block, r * block, 0.0) for r in range(size) for c in range(size)], np.float32)
    pairs = []
    for r in range(size):
        for c in range(size):
            n = r * size + c
            pairs += [(n, n + 1), (n + 1, n)] if c < size - 1 else []
            pairs += [(n, n + size), (n + size, n)] if r < size - 1 else []
    src, dst = np.array(sorted(pairs), np.int32).T
    ones = np.ones(len(src), np.uint8)
    return RoadGraph(pos, np.zeros(len(pos), np.uint32), np.ones(len(pos), np.uint8), src, dst,
                     np.linalg.norm(pos[dst] - pos[src], axis=1), ones, ones,
                     np.searchsorted(src, np.arange(len(pos) + 1)).astype(np.int32))

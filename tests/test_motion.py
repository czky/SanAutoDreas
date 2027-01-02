"""Sliding, looking ahead, estimating motion, the racing line and the map's drag zones. Runs without the game."""
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from drivebot.config import STYLES, DriveSettings, KeySettings, load_car
from drivebot.driver import Plan, RouteFollower
from drivebot.estimate import AGE, Estimate
from drivebot.foresight import Foresight
from drivebot.gamemap import drag_zones, in_zones
from drivebot.ground import NOTHING, OBSTACLE, ROAD
from drivebot.harness.sim import DT, SimCar
from drivebot.racing import race_line
from drivebot.tyres import Ride, advance, steer, wheel_angle

CAR = load_car("infernus")


def straight_line(length=400.0, step=2.0) -> np.ndarray:
    y = np.arange(0.0, length, step)
    return np.column_stack([np.zeros(len(y)), y, np.full(len(y), 60.0)])


def go(speed: float, keys, load=1.0, car=CAR, side=0.0) -> list[tuple[float, float, float]]:
    """(side, speed, turn) after every 0.01 s of these (steering key, braking, seconds)."""
    state, wheel, out = (side, speed, 0.0), 0.0, []
    for key, braking, seconds in keys:
        for _ in range(round(seconds * 100)):
            wheel = float(steer(car, wheel, key, 0.01))
            state = tuple(map(float, advance(car, *state, wheel_angle(car, wheel, state[1]), 0.0, braking, load, 0.01)))
            out.append(state)
    return out


class TyreTest(unittest.TestCase):
    def test_a_held_key_corners_at_the_limit_but_not_beyond(self):
        side, speed, turn = go(28.0, [(1, False, 0.8)])[-1]
        self.assertGreater(turn * speed, 0.6 * CAR.cornering)
        self.assertLess(turn * speed, 1.05 * CAR.cornering)

    def test_locked_wheels_do_not_steer(self):
        turning, braking = (go(28.0, [(1, b, 0.5)])[-1] for b in (False, True))
        self.assertLess(braking[1], turning[1] - 8.0)
        self.assertLess(braking[2], 0.35 * turning[2])
        gentle = replace(CAR, brake=12.0)                       # these do not lock, so they do
        self.assertGreater(go(28.0, [(1, True, 0.5)], car=gentle)[-1][2], 2 * braking[2])

    def test_a_light_car_slides_on(self):
        heavy, light = (abs(go(30.0, [(0, False, 0.3)], load, side=5.0)[-1][0]) for load in (1.0, 0.2))
        self.assertGreater(light, 2 * heavy)

    def test_taps_do_little(self):
        tap, held = (max(q[2] for q in go(20.0, [(1, False, s), (0, False, 0.3)])) for s in (0.05, 0.2))
        self.assertGreater(held, 3 * tap)          # four times as long


class RideTest(unittest.TestCase):
    """A hump 1 m high and 40 m long."""

    def loads(self, speed):
        height = lambda s: 0.5 - 0.5 * math.cos(math.tau * min(max(s, 0.0), 40.0) / 40.0)
        ride, out = Ride(0.0, 0.0), []
        for k in range(round(80.0 / speed / 0.01)):
            s = -10.0 + k * 0.01 * speed
            out.append((s, ride.step(height(s + Ride.AXLE), height(s - Ride.AXLE), 0.01)))
        return np.array(out)

    def test_light_only_past_the_top_and_only_when_fast(self):
        slow, fast = self.loads(5.0), self.loads(40.0)
        self.assertGreater(slow[:, 1].min(), 0.8)
        self.assertLess(fast[:, 1].min(), 0.2)
        self.assertGreater(fast[fast[:, 1].argmin(), 0], 15.0)          # the top is at 20
        self.assertGreater(fast[fast[:, 0] < 5.0, 1].min(), 0.95)

    def test_heavy_when_it_lands(self):
        fast = self.loads(40.0)
        self.assertGreater(fast[fast[:, 1].argmin():, 1].max(), 1.2)

    def test_rests_at_its_weight(self):
        self.assertAlmostEqual(self.loads(5.0)[0, 1], 1.0, delta=0.01)


class ForesightTest(unittest.TestCase):
    def setUp(self):
        self.look = Foresight(Plan(straight_line(), DriveSettings(**STYLES["max"]), CAR, 25.0))

    def test_steers_back_to_the_line(self):
        for off in (1.5, -1.5):
            steer, _ = self.look.choose(30.0, off, 0.0, 25.0, math.inf)
            self.assertEqual(steer, -math.copysign(1.0, off))

    def test_goes_flat_out_on_a_straight_and_brakes_for_its_end(self):
        self.assertEqual(self.look.choose(30.0, 0.0, 0.0, 25.0, math.inf), (0.0, 1.0))
        self.assertEqual(self.look.choose(194.0, 0.0, 0.0, 40.0, math.inf)[1], -1.0)

    def test_never_brakes_to_a_stop_when_knocked_off_course(self):
        self.assertGreaterEqual(self.look.choose(30.0, 2.5, 0.7, 12.0, math.inf)[1], 0.0)


class GripTest(unittest.TestCase):
    """On a wet road the same keys do less: the estimate has to find that out."""

    def learnt(self, wet):
        car, names = SimCar(0.0, 0.0, 0.0, CAR), KeySettings()
        car.speed, guess, follower = 30.0, Estimate(CAR), Foresight(Plan(straight_line(), DriveSettings(), CAR))
        for k in range(50):
            down = {names.accelerate} if k < 20 else {names.brake} if k < 28 else {names.left, names.accelerate}
            for part in follower.held(DT):
                guess.predict(*part)
            guess.correct(DT, car.x + math.sin(car.heading) * car.speed * AGE, car.y - math.cos(car.heading) * car.speed * AGE, car.heading)
            follower.keys = ((names.left in down) + 0.0, (names.accelerate in down) - (names.brake in down) + 0.0)
            car.step(down, names, load=wet)
        return guess

    def test_learns_wet_from_dry(self):
        dry, wet = self.learnt(1.0), self.learnt(0.75)
        self.assertAlmostEqual(dry.hold, 1.0, delta=0.08)
        self.assertAlmostEqual(wet.hold, 0.75, delta=0.08)
        self.assertLess(wet.doubt, 0.15)

    def test_plans_slower_bends_when_it_is_slippery_or_unknown(self):
        a = np.linspace(0.0, math.pi / 2, 40)
        bend = np.column_stack([60 * np.cos(a) - 60, 60 * np.sin(a) + 200, np.full(40, 60.0)])
        follower = RouteFollower(Plan(np.vstack([straight_line(200.0), bend]), DriveSettings(**STYLES["max"]), CAR, 25.0))
        slowest = []
        for hold, doubt in ((1.0, 0.0), (0.75, 0.0), (1.0, 0.3)):
            follower.adapt(hold, doubt)
            slowest.append(float(follower.plan.ceiling[110:130].min()))
        self.assertLess(slowest[1], 0.92 * slowest[0])
        self.assertLess(slowest[2], 0.92 * slowest[0])


class EstimateTest(unittest.TestCase):
    def drive(self, keys, load=lambda k: 1.0, bad=()) -> tuple[Estimate, SimCar]:
        """A car at 30 m/s with these steering keys, a list with one per tick, and readings `bad` ticks sees 8 m off."""
        car, est, rng, names = SimCar(0.0, 0.0, 0.0, replace(CAR, steer_delay=0.0)), Estimate(CAR), np.random.default_rng(1), KeySettings()
        car.speed, wheel = 30.0, 0.0
        for k, key in enumerate(keys):
            x, y, h = car.x, car.y, car.heading
            car.step({names.left} if key > 0 else {names.right} if key < 0 else set(), names, load=load(k))
            before, wheel = wheel, float(steer(CAR, wheel, key, 0.05))
            est.predict(0.05, (before + wheel) / 2, 0.0, 0.0, load=load(k))
            off = 8.0 if k in bad else 0.0
            est.correct(0.05, (x + car.x) / 2 + off + rng.normal(0, 0.3), (y + car.y) / 2 + rng.normal(0, 0.3),
                        (h + car.heading) / 2 + rng.normal(0, 0.01))
        self.assertAlmostEqual(est.s[3], car.speed, delta=2.0)
        self.assertAlmostEqual(est.s[0], car.x, delta=1.0)
        self.assertAlmostEqual(est.s[1], car.y, delta=1.5)
        return est, car

    def test_steady_driving(self):
        self.assertAlmostEqual(self.drive([0] * 30)[0].s[4], 0.0, delta=1.0)

    def test_notices_a_slide(self):
        est, car = self.drive([0] * 20 + [1] * 10 + [0] * 6, lambda k: 0.2 if k > 25 else 1.0)
        self.assertGreater(abs(car.side), 3.0)
        self.assertAlmostEqual(est.s[4], car.side, delta=2.0)

    def test_a_spell_of_bad_readings_is_ignored(self):
        self.drive([0] * 30, bad=range(23, 30))

    def test_pulls_away_even_if_it_was_thought_to_roll_back(self):
        est = Estimate(CAR)
        est.correct(0.05, 0.0, 0.0, 0.0)
        est.s[3] = -4.0
        for _ in range(10):
            est.predict(0.05, pedal=1.0)
        self.assertGreater(est.s[3], 0.0)

    def test_starts_afresh_after_being_moved(self):
        est = self.drive([0] * 30)[0]
        for k in range(12):
            est.predict(0.05)
            est.correct(0.05, 500.0, 500.0, 0.0)
        self.assertAlmostEqual(est.s[0], 500.0, delta=2.0)


class Corridor:
    """A 12 m wide road going north with one post in it."""
    post, size = (1.0, 100.0), 0.5

    def at(self, x, y, z):
        x, y, z = np.broadcast_arrays(*(np.asarray(v, np.float64) for v in (x, y, z)))
        kind = np.where(np.abs(x) < 6.0, ROAD, NOTHING)
        return np.zeros(x.shape), np.where(np.maximum(np.abs(x - self.post[0]), np.abs(y - self.post[1])) <= self.size, OBSTACLE, kind)


class RacingLineTest(unittest.TestCase):
    def test_keeps_its_distance_from_a_post(self):
        for end in (200.0, 104.0):          # also when the route ends right behind it
            lane = np.array([[0.0, 0.0, 30.0, 0.0], [0.0, end / 2, 30.0, 0.0], [0.0, end, 30.0, 0.0]])
            line = race_line(Corridor(), lane, 2.2, 2.0)
            away = np.hypot(line[:, 0] - Corridor.post[0], line[:, 1] - Corridor.post[1]).min()
            self.assertGreater(away, 2.8, f"route ending at {end}")       # more than from a kerb
            self.assertLess(np.abs(line[:, 0]).max(), 6.0 - 1.7)

    def test_sees_a_thin_post_wherever_it_stands(self):
        for y in np.arange(100.0, 102.1, 0.5):
            street = Corridor()
            street.post, street.size = (1.25, y), 0.25
            lane = np.array([[0.0, 0.0, 30.0, 0.0], [0.0, 100.0, 30.0, 0.0], [0.0, 200.0, 30.0, 0.0]])
            line = race_line(street, lane, 2.2, 2.0)
            self.assertGreater(np.hypot(line[:, 0] - 1.25, line[:, 1] - y).min(), 2.6, f"post at {y}")


class DragZoneTest(unittest.TestCase):
    def test_reads_only_zones_of_thicker_air(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "maps").mkdir()
            (Path(folder) / "maps" / "cull.ipl").write_text(
                "# made up\ncull\n100, 200, 5, 0, 50, 5, 10, 0, 30, 16384, 0\n900, 900, 5, 0, 50, 5, 10, 0, 30, 8, 0\nend\n")
            zones = drag_zones(Path(folder))
            self.assertEqual(len(drag_zones(Path(folder) / "nowhere")), 0)
        self.assertEqual(in_zones(zones, [100, 100, 111, 900], [200, 249, 200, 900], 5.0).tolist(), [True, True, False, False])

    def test_thick_air_slows_the_plan(self):
        line = np.column_stack([straight_line(1600.0), np.zeros(800)])
        cfg = DriveSettings(**STYLES["max"])
        clear, thick = (Plan(np.column_stack([line, np.full(800, v)]), cfg, CAR).speed.max() for v in (0.0, 1.0))
        self.assertGreater(clear, thick + 3.0)


if __name__ == "__main__":
    unittest.main()

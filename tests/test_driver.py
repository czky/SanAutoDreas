"""Route follower against simulated cars. Runs without the game."""
import math
import unittest

import numpy as np

from drivebot.config import STYLES, CarProfile, DriveSettings
from drivebot.driver import Command, KeyMixer, MotionEstimator, Plan, RouteFollower
from drivebot.route import drive_line, find_route, start_node
from tests.support import car_on, grid_town, simulate


def style(name):
    return DriveSettings(**STYLES[name])


class DriverTest(unittest.TestCase):
    def setUp(self):
        self.town = grid_town()
        self.route = find_route(self.town, 0, 35)
        # a staircase across town: every block ends in a right-angle corner
        self.stairs = [0, 1, 7, 8, 14, 15, 21, 22, 28, 29, 35]

    def test_city_corners_in_every_style(self):
        times = {}
        for name in STYLES:
            line = drive_line(self.town, self.stairs, style(name))
            status, times[name], worst, _ = simulate(line, style(name), CarProfile(), car_on(line))
            self.assertEqual(status, "arrived", name)
            self.assertLess(worst, 4.0, name)
        self.assertGreater(times["calm"], times["normal"])
        self.assertGreater(times["normal"], times["fast"])

    def test_copes_with_a_car_unlike_its_profile(self):
        line = drive_line(self.town, self.stairs)
        for car in (CarProfile("sharp", 1.3, 4.0, 0.3, 0.1), CarProfile("dull", 0.75, 6.0, 0.6, 0.2)):
            status, _, worst, _ = simulate(line, DriveSettings(), CarProfile(), car_on(line, car))
            self.assertEqual(status, "arrived")
            self.assertLess(worst, 7.0)

    def test_a_matching_profile_keeps_a_sluggish_car_on_the_road(self):
        cfg, truck = style("fast"), CarProfile("truck", 0.6, 8.0, 0.7, 0.25)
        line = drive_line(self.town, self.stairs, cfg)
        status, _, matched, _ = simulate(line, cfg, truck, car_on(line, truck))
        _, _, default, _ = simulate(line, cfg, CarProfile(), car_on(line, truck))
        self.assertEqual(status, "arrived")
        self.assertLess(matched, 5.0)
        self.assertLess(matched, default)

    def test_holds_a_fast_winding_road(self):
        s = np.arange(0.0, 3000.0, 2.0)
        line = np.column_stack([120.0 * np.sin(s / 260.0), s, np.full(len(s), 36.0)])
        status, _, worst, top = simulate(line, style("fast"), CarProfile(), car_on(line))
        self.assertEqual(status, "arrived")
        self.assertLess(worst, 3.0)
        self.assertGreater(top, 30.0)

    def right_angle(self, radius=12.0):
        """400 m straight, a 90 degree right-hander, 400 m straight."""
        s1 = [(0.0, y) for y in np.arange(0, 400, 2.0)]
        arc = [(radius - radius * math.cos(a), 400 + radius * math.sin(a)) for a in np.arange(0, math.pi / 2, 2.0 / radius)]
        s2 = [(x, 400 + radius) for x in np.arange(radius, 400, 2.0)]
        return np.column_stack([np.array(s1 + arc + s2), np.full(len(s1 + arc + s2), 40.0)])

    def test_braking_follows_from_speed_and_distance(self):
        cfg, car = DriveSettings(cornering=6.0, braking=5.0), CarProfile()
        plan = Plan(self.right_angle(), cfg, car)
        (corner,) = plan.corners
        self.assertAlmostEqual(math.degrees(corner.angle), -90, delta=12)
        self.assertLess(corner.speed, math.sqrt(6.0 * 14.0))                # what the grip allows
        v, distance = plan.speed[corner.brake], (corner.apex - corner.brake) * plan.step
        shortest = (v ** 2 - corner.speed ** 2) / (2 * plan.braking)          # v^2 = u^2 + 2as
        self.assertGreater(distance, 0.9 * shortest)
        self.assertLess(distance, 1.5 * shortest + 10)

    def test_trail_braking_and_throttle_after_the_apex(self):
        plan = Plan(self.right_angle(20.0), DriveSettings(cornering=6.0, braking=5.0))
        corner = plan.corners[0]
        hard = -plan.accel[corner.brake:corner.apex].min()
        self.assertGreater(hard, 4.0)
        used = np.hypot(plan.accel / 5.0, plan.speed ** 2 * np.abs(plan.curvature) / 6.0)
        self.assertLess(np.percentile(used[:-10], 99), 1.35)                  # braking and turning share the grip
        self.assertGreater(plan.accel[corner.apex + 12:corner.apex + 30].max(), 2.0)

    def test_better_brakes_brake_later(self):
        line, cfg = self.right_angle(), DriveSettings(braking=9.0)
        weak, strong = (Plan(line, cfg, CarProfile(brake=b)).corners[0] for b in (5.0, 10.0))
        self.assertGreater(strong.brake, weak.brake)

    def test_racing_line_is_faster_and_stays_in_the_lane(self):
        centred, racing = (drive_line(self.town, self.stairs, DriveSettings(line_width=w)) for w in (0.0, 1.3))
        self.assertLess(Plan(racing).seconds, Plan(centred).seconds)
        gap = [np.hypot(centred[:, 0] - x, centred[:, 1] - y).min() for x, y in racing[:, :2]]
        self.assertLess(max(gap), 1.9)

    def test_racing_line_keeps_off_the_edge_of_the_road(self):
        """A post at the kerb once stopped the car: outside the lane there is no room."""
        for offset in (2.5, -2.5):
            cfg = DriveSettings(line_width=1.8, lane_offset=offset)
            line = drive_line(self.town, self.stairs, cfg)
            for x, y in line[10:-10, :2]:
                # distance from the nearest street's centre line, away from the junctions
                dx, dy = abs(x - 100 * round(x / 100)), abs(y - 100 * round(y / 100))
                if max(dx, dy) > 35:
                    self.assertLess(min(dx, dy), 2.5 + 0.5)

    def test_lane_offset_picks_the_side_of_the_road(self):
        for offset in (2.5, -2.5):
            line = drive_line(self.town, [0, 1, 2, 3], DriveSettings(lane_offset=offset))   # due east
            self.assertAlmostEqual(line[len(line) // 2, 1], -offset, delta=0.01)

    def test_line_begins_at_the_car(self):
        line = drive_line(self.town, [0, 1, 2], start=(-30.0, 4.0))
        self.assertEqual(tuple(line[0, :2]), (-30.0, 4.0))

    def test_route_starts_the_way_the_car_faces(self):
        self.assertEqual(start_node(self.town, 130.0, 0.0, -math.pi / 2), 2)    # facing east
        self.assertEqual(start_node(self.town, 130.0, 0.0, math.pi / 2), 1)     # facing west

    def test_route_avoids_turning_round(self):
        t = self.town
        east = -math.pi / 2
        self.assertEqual(find_route(t, 8, 7).nodes, [8, 7])                      # free to go either way
        around = find_route(t, 8, 7, facing=east).nodes                          # facing away: go round the block
        self.assertEqual(around[0], 8)
        self.assertNotEqual(around[1], 7)
        self.assertEqual(around[-1], 7)

    def test_far_from_the_line_asks_for_a_new_route(self):
        line = drive_line(self.town, [0, 1, 2, 3])
        self.assertEqual(RouteFollower(Plan(line)).update(50.0, 80.0, 0.0, 5.0).status, "off-route")

    def test_partial_steering_becomes_pulses(self):
        for steer, key, other in ((0.3, "a", "d"), (-0.3, "d", "a")):
            mixer = KeyMixer()
            ticks = [mixer.keys(Command(0.0, steer, "driving")) for _ in range(100)]
            self.assertAlmostEqual(sum(key in k for k in ticks), 30, delta=1)
            self.assertFalse(any(other in k for k in ticks))

    def test_motion_estimate(self):
        motion = MotionEstimator()
        for i in range(20):                       # 12 m/s, turning left through the +-pi seam
            t = i * 0.05
            h = 3.0 + 0.5 * t
            speed, rate = motion.update(t, x := (x if i else 0.0) - math.sin(h) * 0.6, y := (y if i else 0.0) + math.cos(h) * 0.6,
                                        math.remainder(h, math.tau))
        self.assertAlmostEqual(speed, 12.0, delta=0.15)
        self.assertAlmostEqual(rate, 0.5, delta=0.01)
        self.assertEqual(motion.update(5.0, 900.0, 0.0, 0.0), (0.0, 0.0))       # teleported: start over

    def test_reversing_is_negative_speed_and_never_braked(self):
        motion = MotionEstimator()
        for i in range(20):
            speed, _ = motion.update(i * 0.05, 0.0, -6.0 * i * 0.05, 0.0)       # facing north, moving south
        self.assertAlmostEqual(speed, -6.0, delta=0.01)
        line = np.column_stack([np.zeros(200), np.arange(200) * 2.0, np.full(200, 15.0)])
        self.assertGreater(RouteFollower(Plan(line)).update(0.0, 50.0, 0.0, speed).throttle, 0.5)


if __name__ == "__main__":
    unittest.main()

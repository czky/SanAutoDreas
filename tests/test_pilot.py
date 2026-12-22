"""Recovery from blocked roads, walls and a missing radar, with a simulated car. Runs without the game."""
import math
import unittest

from drivebot.config import Settings
from drivebot.harness.sim import NoisyEye, SimCar, SimRun, World
from drivebot.server import AppState
from tests.support import grid_town


class PilotTest(unittest.TestCase):
    def start(self, goal=(500.0, 0.0), pose=(5.0, -2.5, -math.pi / 2)):
        settings = Settings()
        self.state = AppState(grid_town(), settings.drive, settings.car)
        self.state.report(*pose, 0.0)
        self.state.set_point("goal", *goal)
        self.state.set_driving(True)
        self.run = SimRun(self.state, settings, SimCar(*pose), NoisyEye(1), World())
        self.notes = set()

    def finish(self, seconds=240.0):
        while self.state.driving and self.run.now < seconds:
            self.run.step()
            self.notes.add(self.state.note)
        self.assertFalse(self.state.driving, "never arrived")
        return math.hypot(self.run.car.x - 500.0, self.run.car.y)

    def test_drives_around_something_on_the_road(self):
        self.start()
        self.run.world.blocks.append((250.0, -2.5, 1.6))
        self.assertLess(self.finish(), 15.0)
        self.assertGreaterEqual(self.run.car.crashes, 1)
        self.assertTrue(any("go around" in n for n in self.notes))

    def test_takes_another_road_when_this_one_is_closed(self):
        self.start()
        self.run.world.blocks += [(250.0, y, 2.6) for y in range(-16, 17, 4)]
        self.assertLess(self.finish(400.0), 15.0)

    def test_gives_up_in_a_closed_box(self):
        self.start()
        self.run.world.blocks += [(20 + 14 * math.cos(a / 4), 14 * math.sin(a / 4), 2.5) for a in range(26)]
        self.assertGreater(self.finish(400.0), 400.0)
        self.assertIn("Stuck", self.state.note)

    def test_gets_off_a_wall_beside_the_road(self):
        self.start(pose=(150.0, -9.0, -math.pi / 2 - 0.9))          # nose against a wall on the right
        self.run.world.blocks += [(x, -13.5, 2.5) for x in range(100, 260, 4)]
        self.assertLess(self.finish(), 15.0)

    def test_short_radar_loss_is_bridged_and_long_loss_stops_the_car(self):
        self.start()
        while self.run.car.speed < 15.0:
            self.run.step()
        self.run.blind_until = self.run.now + 0.6
        slowest = min(self.run.car.speed for _ in range(12) if self.run.step() is None)
        self.assertGreater(slowest, 13.0)
        self.run.blind_until = self.run.now + 8.0
        for _ in range(110):
            self.run.step()
        self.assertLess(abs(self.run.car.speed), 1.0)
        self.assertLess(self.finish(), 15.0)


if __name__ == "__main__":
    unittest.main()

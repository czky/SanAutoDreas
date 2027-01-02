"""Settings, car profiles, the single-player guard and the calibration maths. Runs without the game."""
import struct
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from drivebot.config import ROOT, STYLES, CarProfile, KeySettings, parse
from drivebot.guard import NotSinglePlayer, check_modules
from drivebot.harness.bench import Bench
from drivebot.harness.calibrate import LEAD, MANOEUVRES, Run, fit
from drivebot.harness.sim import DT, SimCar

GAME = Path("C:/Games/SA")
EXE = str(GAME / "gta_sa.exe")


class ConfigTest(unittest.TestCase):
    def test_empty_config_is_the_normal_style(self):
        self.assertEqual(parse({}).style, "normal")

    def test_style_then_overrides(self):
        cfg = parse({"style": "fast", "drive": {"road_speed": 15}, "keys": {"left": "left"}})
        self.assertEqual(cfg.drive.road_speed, 15.0)
        self.assertEqual(cfg.drive.highway_speed, STYLES["fast"]["highway_speed"])
        self.assertEqual(cfg.keys.left, "left")

    def test_mistakes_are_reported(self):
        for bad in ({"style": "ludicrous"}, {"drive": {"raod_speed": 15}}, {"drive": {"road_speed": "15"}},
                    {"gmae": {}}, {"car": "no-such-car"}, {"game": {"monitor": "left"}}):
            with self.assertRaises(ValueError, msg=str(bad)):
                parse(bad)

    def test_example_config_and_shipped_cars_load(self):
        parse(tomllib.loads((ROOT / "config.example.toml").read_text(encoding="utf-8")))
        for path in (ROOT / "cars").glob("*.toml"):
            self.assertEqual(parse({"car": path.stem}).car.name, path.stem)


class GuardTest(unittest.TestCase):
    def test_offline_game_passes(self):
        check_modules([EXE, "C:/Windows/System32/ntdll.dll", str(GAME / "vorbis.dll")], GAME)

    def test_multiplayer_clients_are_refused(self):
        for dll in ("samp.dll", "omp-client.dll", "client.dll", "EOSSDK-Win32-Shipping.dll",
                    "EasyAntiCheat_x86.dll", "libcef.dll"):
            with self.assertRaises(NotSinglePlayer, msg=dll):
                check_modules([EXE, str(GAME / dll)], GAME)

    def test_another_install_or_an_unreadable_process_is_refused(self):
        for paths in ([], ["C:/Other/game/gta_sa.exe"]):
            with self.assertRaises(NotSinglePlayer):
                check_modules(paths, GAME)


class CalibrationTest(unittest.TestCase):
    def test_recovers_a_known_car(self):
        """It need not find the same numbers, as some make up for others, but a car that drives the same."""
        true = CarProfile("x", steer_lag=0.05, steer_power=3.0, front=2.0, rear=1.6, spin=4.0, stiffness=12.0, grip=19.0, balance=0.43,
                          brake=14.0, pulls=(12.0, 11.0, 10.0, 8.0, 6.0, 5.0, 4.0, 3.0, 2.0))
        names, runs = KeySettings(), []
        for speed, script in MANOEUVRES:
            car, log = SimCar(0.0, 0.0, 0.0, true), []
            car.speed = speed
            for steering, pedal, seconds in [(0, script[0][1], LEAD), *script]:
                down = {k for k, on in ((names.left, steering > 0), (names.right, steering < 0),
                                        (names.accelerate, pedal > 0), (names.brake, pedal < 0)) if on}
                for _ in range(round(seconds / DT)):
                    sin, cos = np.sin(car.heading), np.cos(car.heading)
                    log.append((len(log) * DT, car.heading, -sin * car.speed - cos * car.side, cos * car.speed - sin * car.side,
                                steering, pedal))
                    car.step(down, names)
            runs.append(Run(*np.array(log, float).T))
        found, wrong = fit(runs, CarProfile("x", brake=14.0, pulls=true.pulls), rounds=40)
        self.assertLess(wrong, 0.3)
        self.assertAlmostEqual(found.cornering, true.cornering, delta=0.1 * true.cornering)
        self.assertAlmostEqual(found.min_radius, true.min_radius, delta=0.25 * true.min_radius)


class DamageTest(unittest.TestCase):
    """What the benchmark takes for a damaged car. The dents are from a real crash."""

    def broken(self, *parts) -> bool:
        bench = Bench.__new__(Bench)               # without a game
        bench.game = SimpleNamespace(read=lambda at, fmt: struct.unpack(fmt, struct.pack(fmt, 0.5, *parts)))
        return bench.broken(0x1000)

    def test_dents_and_burst_tyres(self):
        self.assertFalse(self.broken(*[0] * 13))
        self.assertTrue(self.broken(0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 4, 34603024))
        self.assertTrue(self.broken(0, 0, 1, *[0] * 10))


if __name__ == "__main__":
    unittest.main()

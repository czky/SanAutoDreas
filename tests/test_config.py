"""Settings, car profiles, the single-player guard and the calibration maths. Runs without the game."""
import tomllib
import unittest
from pathlib import Path

import numpy as np

from drivebot.config import ROOT, STYLES, CarProfile, KeySettings, parse
from drivebot.driver import Command, KeyMixer
from drivebot.guard import NotSinglePlayer, check_modules
from drivebot.harness.calibrate import DT, WEAVE, fit
from drivebot.harness.sim import SimCar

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
        true = CarProfile("x", turn_rate=0.75, steer_lag=0.3, steer_delay=0.1)
        car = SimCar(0.0, 0.0, 0.0, true)
        car.speed, mixer, log, names = 12.0, KeyMixer(), [], KeySettings()
        for steer, seconds in WEAVE:
            for _ in range(round(seconds / DT)):
                keys = mixer.keys(Command(1.0 if car.speed < 12.0 else 0.0, steer, "driving"))
                log.append((len(log) * DT, car.heading, ("a" in keys) - ("d" in keys)))
                car.step(keys, names)
        rate, lag, delay, r = fit(*np.array(log, float).T)
        self.assertAlmostEqual(rate, 0.75, delta=0.08)
        self.assertAlmostEqual(lag + delay, 0.4, delta=0.1)
        self.assertGreater(r, 0.95)


if __name__ == "__main__":
    unittest.main()

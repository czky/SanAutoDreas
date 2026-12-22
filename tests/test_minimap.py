"""Radar localization: real crops captured from the game, plus synthetic radars.

The fixtures in tests/fixtures/radar were saved by scripts/collect_radar.py
with the true position read from game memory.
"""
import json
import math
import unittest
from pathlib import Path

import cv2
import numpy as np

from drivebot import GAME_DIR
from tests.support import needs_game
from drivebot.harness.sim import draw_radar
from drivebot.minimap import CROP_EXTENT, NORTH_SIZE, RADAR_HEIGHT, Fix, Localizer, geometry_for
from drivebot.radar import build_map, centre_marker, north_marker

FIXTURES = Path(__file__).parent / "fixtures" / "radar"
FRAME = (1024, 768)


@needs_game
class MinimapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.map = cv2.cvtColor(build_map(GAME_DIR), cv2.COLOR_RGB2BGR)
        cls.sprite = cv2.cvtColor(north_marker(GAME_DIR), cv2.COLOR_RGBA2BGRA)
        cls.centre = cv2.cvtColor(centre_marker(GAME_DIR), cv2.COLOR_RGBA2BGRA)
        cls.loc = Localizer(cls.map, cls.sprite, cls.centre)
        cls.samples = []
        for meta_path in sorted(FIXTURES.glob("*.json")):
            meta = json.loads(meta_path.read_text())
            crop = cv2.imread(str(meta_path.with_suffix(".png")))
            cls.samples.append((meta_path.stem, meta, crop, geometry_for(*meta["frame_size"])[1]))

    def check(self, name, fix, x, y, heading, max_m, max_deg=2.0):
        self.assertIsNotNone(fix, name)
        self.assertLess(math.hypot(fix.x - x, fix.y - y), max_m, name)
        if heading is not None:
            self.assertLess(abs(math.degrees(math.remainder(fix.heading - heading, math.tau))), max_deg, name)

    def test_real_frames_whole_map_search(self):
        self.assertGreaterEqual(len(self.samples), 8)
        for name, meta, crop, geom in self.samples:
            fix = self.loc.locate(crop, geom)
            self.check(name, fix, meta["x"], meta["y"], meta.get("camera_heading"), max_m=3.0)
            self.assertEqual(fix.range, 180.0, name)   # all fixtures are on foot

    def test_real_frames_with_a_prior(self):
        for name, meta, crop, geom in self.samples:
            if "camera_heading" in meta:
                prior = Fix(meta["x"] - 90, meta["y"] + 70, 0.0, 180.0, 0.0)
                self.check(name, self.loc.locate(crop, geom, prior),
                           meta["x"], meta["y"], meta["camera_heading"], max_m=3.0)

    def test_an_icon_over_the_north_marker(self):
        """covered-north.png is the real spot where this once put the car into a wall."""
        for name, meta, crop, geom in self.samples:
            x, y, heading = meta["x"], meta["y"], meta.get("camera_heading")
            if heading is not None:
                at = int(geom.cx + geom.ax * math.sin(heading)), int(geom.cy - geom.ay * math.cos(heading))
                crop = cv2.circle(crop.copy(), at, 15, (40, 60, 200), -1)
            prior = Fix(x + 2, y - 2, (heading or 0.0) + 0.05, 180.0, 0.9)
            self.check(name, self.loc.locate(crop, geom, prior), x, y, heading, max_m=4.0)

    def test_synthetic_vehicle_ranges_converge(self):
        """At speed the game zooms the radar out."""
        cases = [(1480.0, -1730.0, 0.6, 240.0), (-1990.0, 300.0, -2.2, 350.0), (2100.0, 1500.0, 3.0, 300.0)]
        for x, y, heading, rng in cases:
            crop, geom = draw_radar(self.map, self.sprite, self.centre, x, y, heading, heading + 0.3, rng)
            fix = self.loc.locate(crop, geom)
            for _ in range(4):
                fix = self.loc.locate(crop, geom, fix)
            self.check(f"range {rng}", fix, x, y, heading, max_m=4.0)
            self.assertLess(abs(fix.range - rng), 12.0)
            self.assertLess(abs(math.remainder(fix.facing - heading - 0.3, math.tau)), 0.04)

    def test_no_radar_gives_no_fix(self):
        (left, top, right, bottom), geom = geometry_for(*FRAME)
        blank = np.zeros((bottom - top, right - left, 3), np.uint8)
        self.assertIsNone(self.loc.locate(blank, geom))

    def test_crop_covers_the_rim_marker(self):
        (left, top, right, bottom), geom = geometry_for(*FRAME)
        self.assertGreater(CROP_EXTENT, 1.0 + NORTH_SIZE / RADAR_HEIGHT)
        self.assertAlmostEqual(geom.cx + left, 139.2, delta=0.5)
        self.assertAlmostEqual(geom.cy + top, 654.9, delta=0.5)


if __name__ == "__main__":
    unittest.main()

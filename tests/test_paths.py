"""Checks on the parsed road graph. Run: python -m unittest discover -t . -s tests -v"""
import unittest

import numpy as np

from drivebot import GAME_DIR
from tests.support import needs_game
from drivebot.paths import load_graph


@needs_game
class RoadGraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = load_graph(GAME_DIR / "data" / "Paths")

    def test_nodes_are_inside_the_map(self):
        g = self.g
        self.assertGreater(len(g.pos), 10_000)
        self.assertTrue((np.abs(g.pos[:, :2]) <= 3000).all())

    def test_edges_are_short_and_valid(self):
        g = self.g
        self.assertGreater(len(g.src), len(g.pos))
        self.assertTrue((g.dst >= 0).all() and (g.dst < len(g.pos)).all())
        self.assertTrue((g.src != g.dst).all())
        self.assertLess(np.percentile(g.length, 99), 120.0)

    def test_one_way_edges_exist_and_have_no_reverse(self):
        g = self.g
        pairs = set(zip(g.src.tolist(), g.dst.tolist()))
        one_way = [(a, b) for a, b in pairs if (b, a) not in pairs]
        self.assertGreater(len(one_way), 500)
        self.assertLess(len(one_way), len(pairs) // 2)

    def test_one_way_chains_do_not_dead_end(self):
        """A flipped lane rule would still pass this; it catches mixed-up rules."""
        g = self.g
        out_deg = np.diff(g.indptr)
        in_deg = np.bincount(g.dst, minlength=len(g.pos))
        touched = (out_deg + in_deg) > 0
        stuck = touched & ((out_deg == 0) | (in_deg == 0))
        self.assertLess(stuck.sum() / touched.sum(), 0.01)

    def test_traffic_drives_on_the_right(self):
        """On divided roads the opposite carriageway must be on the driver's left."""
        g = self.g
        pairs = set(zip(g.src.tolist(), g.dst.tolist()))
        ow = np.array([i for i, (a, b) in enumerate(zip(g.src.tolist(), g.dst.tolist()))
                       if (b, a) not in pairs and g.highway[a]])
        mid = (g.pos[g.src[ow], :2] + g.pos[g.dst[ow], :2]) / 2
        d = g.pos[g.dst[ow], :2] - g.pos[g.src[ow], :2]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        left = right = 0
        rng = np.random.default_rng(0)
        for i in rng.choice(len(ow), size=min(1500, len(ow)), replace=False):
            off = mid - mid[i]
            dist = np.linalg.norm(off, axis=1)
            opposite = (d @ d[i] < -0.9) & (dist > 4) & (dist < 45)
            # keep only segments beside us, not ahead or behind
            beside = opposite & (np.abs(off @ d[i]) < 15)
            if not beside.any():
                continue
            j = np.flatnonzero(beside)[np.argmin(dist[beside])]
            cross = d[i, 0] * off[j, 1] - d[i, 1] * off[j, 0]
            left += cross > 0
            right += cross < 0
        self.assertGreater(left + right, 200)
        self.assertGreater(left / (left + right), 0.9, f"left={left} right={right}")


if __name__ == "__main__":
    unittest.main()

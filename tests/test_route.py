import unittest

import numpy as np

from drivebot import GAME_DIR
from tests.support import needs_game
from drivebot.paths import load_graph
from drivebot.route import find_route

GROVE_STREET = (2495.0, -1687.0)      # Los Santos
DOHERTY_GARAGE = (-2026.0, 160.0)     # San Fierro
LV_STRIP = (2030.0, 1340.0)           # Las Venturas


@needs_game
class RouteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = load_graph(GAME_DIR / "data" / "Paths")

    def test_cross_map_route_follows_edges(self):
        g = self.g
        a, b = g.nearest(*GROVE_STREET), g.nearest(*DOHERTY_GARAGE)
        r = find_route(g, a, b)
        self.assertIsNotNone(r)
        self.assertEqual((r.nodes[0], r.nodes[-1]), (a, b))
        edges = set(zip(g.src.tolist(), g.dst.tolist()))
        self.assertTrue(all(e in edges for e in zip(r.nodes, r.nodes[1:])))
        straight = float(np.linalg.norm(g.pos[a, :2] - g.pos[b, :2]))
        self.assertGreater(r.length, straight)
        self.assertLess(r.length, 2.2 * straight)

    def test_routes_exist_both_ways_between_cities(self):
        g = self.g
        spots = [g.nearest(*p) for p in (GROVE_STREET, DOHERTY_GARAGE, LV_STRIP)]
        for a in spots:
            for b in spots:
                if a != b:
                    self.assertIsNotNone(find_route(g, a, b), f"{a} -> {b}")

    def test_most_of_the_map_is_reachable(self):
        g = self.g
        start = g.nearest(*GROVE_STREET)

        def reach(indptr, dst):
            seen = np.zeros(len(g.pos), bool)
            seen[start] = True
            stack = [start]
            while stack:
                n = stack.pop()
                for e in range(indptr[n], indptr[n + 1]):
                    m = dst[e]
                    if not seen[m]:
                        seen[m] = True
                        stack.append(m)
            return seen

        fwd = reach(g.indptr.tolist(), g.dst.tolist())
        order = np.argsort(g.dst, kind="stable")
        rev_ptr = np.searchsorted(g.dst[order], np.arange(len(g.pos) + 1))
        back = reach(rev_ptr.tolist(), g.src[order].tolist())
        main = g.flood == 1  # the game's own "connected road network" group
        self.assertGreater(main.sum(), 25_000)
        both = (fwd & back & main).sum() / main.sum()
        self.assertGreater(both, 0.98, f"strongly connected share {both:.3f}")
        self.assertFalse((fwd & ~main).any(), "route search left the main network")


if __name__ == "__main__":
    unittest.main()

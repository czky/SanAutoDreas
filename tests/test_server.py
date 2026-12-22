import json
import threading
import unittest
import urllib.error
import urllib.request

from drivebot import GAME_DIR
from tests.support import needs_game
from drivebot.paths import load_graph
from drivebot.server import AppState, serve


@needs_game
class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = serve(AppState(load_graph(GAME_DIR / "data" / "Paths")), port=0)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def call(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as res:
            return json.loads(res.read())

    def test_start_and_goal_produce_a_route(self):
        self.assertIsNone(self.call("/api/state")["route"])
        self.call("/api/start", {"x": 2495, "y": -1687})
        state = self.call("/api/goal", {"x": -2026, "y": 160})
        route = state["route"]
        plan = self.call("/api/plan")
        self.assertEqual(plan["id"], state["plan_id"])
        self.assertGreater(len(plan["points"]), 100)
        self.assertGreater(len(plan["corners"]), 5)
        self.assertGreater(route["length"], 5000)
        self.assertEqual(self.call("/api/state")["route"]["length"], route["length"])

    def test_points_outside_the_map_are_rejected(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.call("/api/goal", {"x": 9999, "y": 0})
        self.assertEqual(cm.exception.code, 400)
        cm.exception.close()

    def test_page_is_served(self):
        with urllib.request.urlopen(self.base + "/") as res:
            self.assertIn(b"<canvas", res.read())


if __name__ == "__main__":
    unittest.main()

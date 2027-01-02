"""Web map: pick a destination, see the plan and the car, start and stop driving.

API (JSON, world coordinates in metres):
    GET  /api/state            position, goal, speed, pedals, next corner, messages
    GET  /api/plan             the line with planned speeds, corners and brake points
    POST /api/goal   {x, y}    set the destination
    POST /api/start  {x, y}    set the start used while no position is known
    POST /api/drive  {on}      start or stop driving to the destination
    POST /api/bench  {...}     testbench only: see harness/webbench.py
"""
from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import BUILD_DIR
from .config import CarProfile, DriveSettings
from .paths import RoadGraph, load_graph
from .driver import Plan
from .planner import plan_drive
from .route import start_node

WEB_DIR = Path(__file__).parent / "web"
STATIC = {
    "/": (WEB_DIR / "index.html", "text/html; charset=utf-8"),
    "/map.png": (BUILD_DIR / "map.png", "image/png"),
}


class AppState:
    """Shared between the web server and the driving loop.

    Planning a long route takes a second or more. Nobody waits for it but the one who asked, and with
    `background` the driving loop does not wait for its own plans either: `waiting` says one is on its way."""

    def __init__(self, graph: RoadGraph, drive: DriveSettings = DriveSettings(),
                 car: CarProfile = CarProfile(), can_drive: bool = True, background: bool = False):
        self.graph, self._drive, self._car, self.can_drive = graph, drive, car, can_drive
        self._background, self.waiting, self._asked = background, False, 0
        self._planning = threading.Lock()         # one plan at a time...
        self._lock = threading.Lock()             # ...and never held for long
        self.position: dict | None = None
        self.start: dict | None = None
        self.goal: dict | None = None
        self.route: dict | None = None
        self.plan: Plan | None = None
        self.line = None          # the plan's line, (M, 2) array
        self.note = ""            # what the pilot is dealing with, for display
        self.telemetry: dict = {}
        self.bench = None         # the testbench's handler for /api/bench
        self._blocks: list[tuple[float, float, float]] = []
        self._slow: dict[int, float] = {}
        self.route_id = 0         # changes whenever the route does
        self.driving = False
        self.speed = 0.0          # m/s, reported by the driving loop

    def set_point(self, name: str, x: float, y: float) -> None:
        """Sets "goal" or "start" and plans again."""
        with self._lock:
            setattr(self, name, {"x": x, "y": y})
        self._replan()

    def report(self, x: float, y: float, heading: float, speed: float) -> None:
        """Called by the driving loop for every position fix."""
        with self._lock:
            first = self.position is None
            self.position = {"x": round(x, 1), "y": round(y, 1), "heading": heading}
            self.speed = speed
        if first:
            self.replan()

    def _replan(self) -> None:
        """Plans with what is known now. The old plan stays in use until the new one is there."""
        with self._planning:
            with self._lock:
                origin, goal, slow, blocks = self.position or self.start, self.goal, dict(self._slow), list(self._blocks)
                drive, car, speed = self._drive, self._car, self.speed
            plan = None
            if origin is not None and goal is not None:
                g, facing = self.graph, origin.get("heading")
                found = plan_drive(g, start_node(g, origin["x"], origin["y"], facing, slow), g.nearest(goal["x"], goal["y"]),
                                   drive, car, facing=facing, at=(origin["x"], origin["y"]), speed=speed, extra=slow, blocks=blocks)
                plan = found[1] if found else None
            with self._lock:
                self.plan, self.line, self.route = plan, None, None
                if plan is not None:
                    self.line = plan.line
                    self.route = {"length": round(len(plan.line) * plan.step, 1), "seconds": round(plan.seconds, 1)}
                else:
                    self.driving = False
                self.route_id += 1

    def set_driving(self, on: bool) -> None:
        """Starting plans from where the car is now, facing the way it faces."""
        with self._lock:
            self._asked += 1
            asked = self._asked
            if on:
                self._blocks, self._slow, self.note = [], {}, ""
            else:
                self.driving = False
        if on:
            self._replan()
            with self._lock:
                if asked == self._asked:          # nobody pressed stop meanwhile
                    self.driving = self.can_drive and self.position is not None and self.plan is not None

    def replan(self) -> bool:
        """For the driving loop: plans again from where the car is. False if there is no way."""
        if not self._background:
            self._replan()
            return self.plan is not None
        if not self.waiting:
            self.waiting = True
            threading.Thread(target=self._replan_and_tell, daemon=True).start()
        return True

    def _replan_and_tell(self) -> None:
        try:
            self._replan()
        finally:
            self.waiting = False

    def go_around(self, x: float, y: float, side: float) -> None:
        """Remembers something in the way; the next plan passes it `side` metres to the left."""
        with self._lock:
            self._blocks = [b for b in self._blocks if math.hypot(b[0] - x, b[1] - y) > 10.0] + [(x, y, side)]

    def avoid(self, x: float, y: float) -> None:
        """Makes the road here so slow that the next plan takes another one if there is any."""
        with self._lock:
            g = self.graph
            a, d = g.pos[g.src, :2], g.pos[g.dst, :2] - g.pos[g.src, :2]
            t = np.clip(((np.array([x, y]) - a) * d).sum(axis=1) / np.maximum((d * d).sum(axis=1), 1e-9), 0, 1)
            near = np.linalg.norm(a + t[:, None] * d - np.array([x, y]), axis=1) < 12.0
            self._slow.update({int(e): 300.0 for e in np.flatnonzero(near)})
            self._blocks = [b for b in self._blocks if math.hypot(b[0] - x, b[1] - y) > 15.0]

    def configure(self, drive: DriveSettings, car: CarProfile) -> None:
        with self._lock:
            self._drive, self._car = drive, car
        self._replan()

    def plan_json(self) -> dict:
        with self._lock:
            p, ident = self.plan, self.route_id
        if p is None:
            return {"id": ident, "points": [], "corners": []}
        at = lambda i: [round(float(p.line[i, 0]), 1), round(float(p.line[i, 1]), 1)]
        return {"id": ident, "step": round(p.step, 3),
                "points": [[round(float(x), 1), round(float(y), 1), round(float(v), 1), round(float(a), 1)]
                           for (x, y), v, a in zip(p.line, p.speed, p.accel)],
                "corners": [{"index": c.apex, "apex": at(c.apex), "angle": round(math.degrees(c.angle)),
                             "radius": round(c.radius), "speed": round(c.speed, 1), "brake": at(c.brake),
                             "distance": round((c.apex - c.brake) * p.step)} for c in p.corners]}

    def snapshot(self) -> dict:
        with self._lock:
            return {"position": self.position, "start": self.start, "goal": self.goal,
                    "route": self.route, "driving": self.driving, "can_drive": self.can_drive, "speed": round(self.speed, 1),
                    "plan_id": self.route_id, "note": self.note, "telemetry": self.telemetry,
                    "bench": self.bench.info() if self.bench else None}


def make_handler(state: AppState):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/api/state":
                return self._json(200, state.snapshot())
            if path == "/api/plan":
                return self._json(200, state.plan_json())
            if path in STATIC:
                file, ctype = STATIC[path]
                if file.exists():
                    return self._send(200, file.read_bytes(), ctype)
            self._json(404, {"error": "not found"})

        def do_POST(self):
            name = self.path.removeprefix("/api/")
            if name not in ("goal", "start", "drive", "bench"):
                return self._json(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if name == "drive":
                    state.set_driving(bool(body["on"]))
                    return self._json(200, state.snapshot())
                if name == "bench":
                    if state.bench is None:
                        return self._json(404, {"error": "only in the testbench"})
                    state.bench.command(body)
                    return self._json(200, state.snapshot())
                x, y = float(body["x"]), float(body["y"])
                if not (-3000 <= x <= 3000 and -3000 <= y <= 3000):
                    raise ValueError("outside the map")
                state.set_point(name, x, y)
            except (KeyError, TypeError, ValueError) as e:
                return self._json(400, {"error": str(e)})
            self._json(200, state.snapshot())

        def log_message(self, fmt, *args):  # keep the console quiet
            pass

    return Handler


def serve(state: AppState, port: int = 8765) -> ThreadingHTTPServer:
    """Bound to localhost only."""
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))

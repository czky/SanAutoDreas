"""The simulator live in the browser: the same map page, driving a simulated car.

Commands from the page (POST /api/bench), any of:
    {"route": name}            a route from benchmarks/routes.toml, and start driving
    {"place": {"x", "y"}}      put the car on the road nearest to a point
    {"factor": 4}              time lapse
    {"paused": true}
    {"style": "fast"}          driving style
    {"car": "infernus"}        car profile, for the driver and the simulated car
    {"block": {"x", "y"}}      put something in the way; {"clear": true} removes all
    {"blind": 2}               radar unreadable for this many seconds
"""
from __future__ import annotations

import math
import queue
import threading
import time
import tomllib
from dataclasses import replace

from .. import GAME_DIR, ROOT
from ..config import STYLES, Settings, load_car, with_style
from ..drive import telemetry
from ..paths import load_graph
from ..server import AppState, serve
from .scoring import ROUTES_FILE
from .sim import DT, NoisyEye, SimCar, SimRun, World, start_pose


class WebBench:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.graph = load_graph(GAME_DIR / "data" / "Paths")
        self.routes = tomllib.loads(ROUTES_FILE.read_text(encoding="utf-8"))
        self.cars = ["default"] + sorted(p.stem for p in (ROOT / "cars").glob("*.toml"))
        self.state = AppState(self.graph, settings.drive, settings.car)
        self.state.bench = self
        self.world, self.factor, self.paused = World(), 1.0, False
        self._inbox: queue.Queue = queue.Queue()
        self.run: SimRun | None = None
        self._route(next(iter(self.routes)), go=False)

    # called from the web server's thread
    def command(self, body: dict) -> None:
        self._inbox.put(body)
        time.sleep(0.03)              # usually long enough for the answer to show the effect

    def info(self) -> dict:
        return {"factor": self.factor, "paused": self.paused, "style": self.settings.style,
                "styles": list(STYLES), "car": self.settings.car.name, "cars": self.cars,
                "routes": list(self.routes), "blocks": [list(b) for b in self.world.blocks],
                "blind": bool(self.run and self.run.now < self.run.blind_until),
                "crashes": self.run.car.crashes if self.run else 0, "time": round(self.run.now, 1) if self.run else 0}

    def _place(self, pose: tuple[float, float, float]) -> None:
        self.state.set_driving(False)
        self.state.report(*pose, 0.0)
        self.run = SimRun(self.state, self.settings, SimCar(*pose, self.settings.car), NoisyEye(), self.world)

    def _route(self, name: str, go: bool = True) -> None:
        spec = self.routes[name]
        self.world.blocks.clear()
        self._place(start_pose(self.graph, self.settings, spec["start"], spec["goal"]))
        self.state.set_point("goal", *spec["goal"])
        if go:
            self.state.set_driving(True)

    def _handle(self, body: dict) -> None:
        if body.get("route") in self.routes:
            self._route(body["route"])
        if "place" in body:
            x, y = float(body["place"]["x"]), float(body["place"]["y"])
            goal = self.state.goal
            pose = start_pose(self.graph, self.settings, (x, y), (goal["x"], goal["y"])) if goal else None
            if pose is None:
                a = self.graph.nearest(x, y)
                edges = self.graph.out_edges(a)
                d = self.graph.pos[self.graph.dst[edges[0]]] - self.graph.pos[a] if len(edges) else (0, 1)
                pose = float(self.graph.pos[a, 0]), float(self.graph.pos[a, 1]), math.atan2(-d[0], d[1])
            self._place(pose)
            self.state.replan()
        if "factor" in body:
            self.factor = min(20.0, max(0.25, float(body["factor"])))
        if "paused" in body:
            self.paused = bool(body["paused"])
        if body.get("style") in STYLES or body.get("car") in self.cars:
            settings = with_style(self.settings, body["style"]) if body.get("style") in STYLES else self.settings
            if body.get("car") in self.cars:
                settings = replace(settings, car=load_car(body["car"]))
            self.settings = settings
            self.state.configure(settings.drive, settings.car)
            old = self.run.car
            fresh = SimCar(old.x, old.y, old.heading, settings.car)
            fresh.speed, fresh.crashes = old.speed, old.crashes
            self.run = SimRun(self.state, settings, fresh, NoisyEye(), self.world)
        if "block" in body:
            self.world.blocks.append((float(body["block"]["x"]), float(body["block"]["y"]), 1.6))
        if body.get("clear"):
            self.world.blocks.clear()
        if "blind" in body:
            self.run.blind_until = self.run.now + min(10.0, float(body["blind"]))

    def loop(self) -> None:
        last, due = time.monotonic(), 0.0
        while True:
            while not self._inbox.empty():
                try:
                    self._handle(self._inbox.get_nowait())
                except (KeyError, TypeError, ValueError) as e:
                    self.state.note = f"Bad command: {e}"
            now = time.monotonic()
            due = min(due + (now - last) * self.factor, 1.0) if not self.paused else 0.0
            last = now
            while due >= DT:
                self.run.step()
                due -= DT
            self.state.telemetry = telemetry(self.run.pilot, self.run.keys, self.settings.keys)
            self.run.log.clear()
            time.sleep(0.01)


def main(settings: Settings, port: int) -> None:
    bench = WebBench(settings)
    server = serve(bench.state, port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"testbench at http://127.0.0.1:{port}/", flush=True)
    bench.loop()

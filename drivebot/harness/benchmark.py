"""Drives the routes in benchmarks/routes.toml and scores each one.

The driving loop runs as its own process and sees pixels only. Game memory is
used here to place the car and to measure what it really did.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import tomllib
import urllib.request

import numpy as np

from .. import BUILD_DIR, GAME_DIR, ROOT, SETTINGS, capture
from ..paths import load_graph
from ..route import drive_line, find_route
from .bench import Bench
from .scoring import ROUTES_FILE, score


def api(port: int, path: str, body=None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as res:
        return json.loads(res.read())


def run_route(name: str, spec: dict, graph, bench: Bench, port: int) -> dict:
    route = find_route(graph, graph.nearest(*spec["start"]), graph.nearest(*spec["goal"]))
    line = drive_line(graph, route.nodes, SETTINGS.drive, min_radius=SETTINGS.car.min_radius)
    d = line[3, :2] - line[0, :2]
    bench.place_car(float(line[0, 0]), float(line[0, 1]), float(route.points[0, 2]), math.atan2(-d[0], d[1]))
    out = {"route": name, "length_m": round(route.length)}
    vehicle, deadline = bench.vehicle, time.monotonic() + 30
    while True:                                   # wait for the loop to find the car at its new place
        pos = api(port, "/api/state")["position"]
        if pos and math.hypot(pos["x"] - line[0, 0], pos["y"] - line[0, 1]) < 30:
            break
        if time.monotonic() > deadline:
            return out | {"result": "not localized"}
        time.sleep(0.3)
    api(port, "/api/goal", {"x": spec["goal"][0], "y": spec["goal"][1]})
    api(port, "/api/drive", {"on": True})

    log, away, tipped, result, others, looked = [], 0.0, 0.0, "timeout", 0, 0.0
    last = t0 = time.monotonic()
    while time.monotonic() - t0 - away < 60 + route.length / 4:
        now = time.monotonic()
        if not capture.is_foreground(bench.hwnd):  # someone is using another window: the game is paused
            away += now - last
            if away > 600:
                result = "lost focus"
                break
        elif bench.vehicle != vehicle or bench.health() < 260:
            result = "wrecked"
            break
        else:
            truth = bench.game.truth()
            log.append((now - away, truth.x, truth.y, truth.heading, truth.speed))
            if now - looked > 1.0:                 # other vehicles on the move: should be none without traffic
                looked, others = now, max(others, bench.game.vehicles()[1] - (truth.speed > 1.0))
            tipped = 0.0 if bench.upright() else tipped + now - last
            if tipped > 3:
                result = "overturned"
                break
            if not api(port, "/api/state")["driving"]:
                result = "arrived"
                break
        last = now
        time.sleep(0.1)
    health = bench.health()
    api(port, "/api/drive", {"on": False})
    log = np.array(log)
    left = math.hypot(log[-1, 1] - line[-1, 0], log[-1, 2] - line[-1, 1])
    if result == "arrived" and left > 25:
        result = "stopped short"
    return (out | {"result": result, "seconds": round(log[-1, 0] - log[0, 0]), "left_m": round(left),
                   "damage": round(1000 - health), "others_moving": others}
            | score(log[:, 0], log[:, 1:3], log[:, 3], log[:, 4], line))


def main(names: list[str], label: str) -> None:
    specs = tomllib.loads(ROUTES_FILE.read_text(encoding="utf-8"))
    unknown = set(names) - set(specs)
    if unknown:
        raise SystemExit(f"unknown route(s) {', '.join(sorted(unknown))}. Known: {', '.join(specs)}")
    graph, bench, port = load_graph(GAME_DIR / "data" / "Paths"), Bench(), SETTINGS.web.port + 10
    print(bench.get_in_car(), flush=True)
    results = []
    with open(BUILD_DIR / "benchmark.log", "w") as log:
        proc = subprocess.Popen([sys.executable, "-m", "drivebot", "drive", "--port", str(port),
                                 "--log", str(BUILD_DIR / "drive_ticks.csv")],
                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 30
            while True:
                try:
                    api(port, "/api/state")
                    break
                except OSError:
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise SystemExit("the drive loop did not start; see build/benchmark.log")
                    time.sleep(0.5)
            for name in names or specs:
                if results and results[-1]["result"] in ("wrecked", "overturned"):
                    print(bench.get_in_car(), flush=True)
                results.append(run_route(name, specs[name], graph, bench, port))
                print(json.dumps(results[-1]), flush=True)
        finally:
            try:
                api(port, "/api/drive", {"on": False})     # lets go of the keys before it is stopped
                time.sleep(0.3)
            except OSError:
                pass
            proc.terminate()
    path = BUILD_DIR / "benchmark.json"
    history = json.loads(path.read_text()) if path.exists() else {}
    history.setdefault(label, {}).update({r["route"]: r for r in results})
    path.write_text(json.dumps(history, indent=1))

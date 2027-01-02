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
from ..gamemem import RAINY, SUNNY
from ..paths import load_graph
from ..planner import plan_drive
from .bench import Bench, same_model
from .record import Recorder, compose
from .scoring import ROUTES_FILE, score


def api(port: int, path: str, body=None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as res:
        return json.loads(res.read())


def run_route(name: str, spec: dict, graph, bench: Bench, port: int, record: bool = False) -> dict:
    route, plan = plan_drive(graph, graph.nearest(*spec["start"]), graph.nearest(*spec["goal"]), SETTINGS.drive, SETTINGS.car)
    line = plan.line
    d = line[3, :2] - line[0, :2]
    for _ in range(3):                            # every lap starts undamaged; being put down can cost a dent as well
        if not bench.undamaged():
            print(bench.get_in_car(same_model(SETTINGS.car.name)), flush=True)
        bench.place_car(float(line[0, 0]), float(line[0, 1]), float(route.points[0, 2]), math.atan2(-d[0], d[1]))
        if bench.undamaged():
            break
    out = {"route": name, "car": bench.model(), "length_m": round(route.length), "planned_s": round(plan.seconds, 1),
           "wet": round(bench.game.wet_roads(), 2)}
    vehicle, deadline = bench.vehicle, time.monotonic() + 30
    while True:                                   # wait for the loop to find the car at its new place
        pos = api(port, "/api/state")["position"]
        if pos and math.hypot(pos["x"] - line[0, 0], pos["y"] - line[0, 1]) < 30:
            break
        if time.monotonic() > deadline:
            return out | {"result": "radar covered by another window" if capture.is_covered(bench.hwnd) else "not localized"}
        time.sleep(0.3)
    film = None
    if record:
        bench.game.set_clock(11)                  # daylight, so there is something to see
        film = Recorder(bench.hwnd, name)
        time.sleep(0.6)
    api(port, "/api/goal", {"x": spec["goal"][0], "y": spec["goal"][1]})
    api(port, "/api/drive", {"on": True})

    log, hits, away, tipped, result, others, looked = [], [], 0.0, 0.0, "timeout", 0, 0.0
    exact = open(BUILD_DIR / f"truth_{name}.csv", "w")     # the last lap of each route
    exact.write("t,x,y,z,heading,vx,vy,vz,range,health\n")
    health, last = bench.health(), time.monotonic()
    t0 = last
    while time.monotonic() - t0 - away < 60 + route.length / 4:
        now = time.monotonic()
        if not capture.is_foreground(bench.hwnd):  # someone is using another window: the game is paused
            away += now - last
            if away > 600:
                result = "lost focus"
                break
        elif bench.vehicle != vehicle or bench.health() < 260:
            result = "wrecked" if bench.driver_health() > 0 else "driver died"
            break
        else:
            truth = bench.game.truth()
            log.append((now - away, truth.x, truth.y, truth.heading, truth.speed))
            health, before = bench.health(), health
            if health < before - 1.0:
                hits.append([round(truth.x), round(truth.y), round(before - health)])
            exact.write(f"{now:.3f},{truth.x:.2f},{truth.y:.2f},{truth.z:.2f},{truth.heading:.4f},"
                        f"{truth.velocity[0]:.2f},{truth.velocity[1]:.2f},{truth.velocity[2]:.2f},"
                        f"{truth.radar_range:.0f},{health:.0f}\n")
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
        time.sleep(0.025)
    exact.close()
    health = bench.health()
    api(port, "/api/drive", {"on": False})
    log = np.array(log)
    left = math.hypot(log[-1, 1] - line[-1, 0], log[-1, 2] - line[-1, 1])
    if result == "arrived" and left > 25:
        result = "stopped short"
    times = None
    if film:
        time.sleep(1.5)
        times = film.stop()
    done = (out | {"result": result, "seconds": round(log[-1, 0] - log[0, 0], 1), "left_m": round(left),
                   "damage": round(1000 - health), "driver": round(bench.driver_health()), "hits": hits, "others_moving": others}
            | score(log[:, 0], log[:, 1:3], log[:, 3], log[:, 4], line))
    if film:
        done["frames_covered"] = film.covered
        done["_film"] = (times, plan)
    return done


def summary(results: list[dict]) -> str:
    """One line per route: how many laps were clean, and the best, middle and worst time."""
    lines = []
    for name in dict.fromkeys(r["route"] for r in results):
        laps = [r for r in results if r["route"] == name]
        times = [r["seconds"] for r in laps if r["result"] == "arrived"]
        clean = sum(r["result"] == "arrived" and r["damage"] < 1 for r in laps)
        shown = f"{min(times):6.1f} {np.median(times):6.1f} {max(times):6.1f} s" if times else "never arrived"
        lines.append(f"{name:16s} {clean} of {len(laps)} clean  {shown}  off line {max(r.get('off_line_max_m', 99) for r in laps):.1f} m"
                     f"  hits {[h for r in laps for h in r.get('hits', [])]}")
    return "\n".join(lines)


def save(results: list[dict], label: str) -> None:
    """Keeps the laps so far in build/benchmark.json, in place of earlier ones with this label."""
    path = BUILD_DIR / "benchmark.json"
    history = json.loads(path.read_text()) if path.exists() else {}
    for name in {r["route"] for r in results}:
        history.setdefault(label, {})[name] = [r for r in results if r["route"] == name]
    path.write_text(json.dumps(history, indent=1))


def main(names: list[str], label: str, record: bool = False, laps: int = 1, rain: bool = False) -> None:
    specs = tomllib.loads(ROUTES_FILE.read_text(encoding="utf-8"))
    unknown = set(names) - set(specs)
    if unknown:
        raise SystemExit(f"unknown route(s) {', '.join(sorted(unknown))}. Known: {', '.join(specs)}")
    graph, bench, port = load_graph(GAME_DIR / "data" / "Paths"), Bench(), SETTINGS.web.port + 10
    car = same_model(SETTINGS.car.name)           # times only mean something in the car the profile describes
    print(bench.get_in_car(car), flush=True)
    bench.game.set_weather(RAINY if rain else SUNNY)      # wet roads are slippery: keep runs comparable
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
            for name in [n for _ in range(laps) for n in names or specs]:
                results.append(run_route(name, specs[name], graph, bench, port, record))
                film = results[-1].pop("_film", None)
                print(json.dumps(results[-1]), flush=True)
                save(results, label)
                if film:
                    print("video:", compose(name, specs[name].get("title", name), *film, results[-1]), flush=True)
        finally:
            try:
                api(port, "/api/drive", {"on": False})     # lets go of the keys before it is stopped
                time.sleep(0.3)
            except OSError:
                pass
            proc.terminate()
            bench.game.set_weather(None)
    print(summary(results), flush=True)

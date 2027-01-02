"""Finds fast and safe [drive] settings for the configured car, in the simulator.

Random search around the best settings so far. Every candidate drives the
same routes, with cars that differ from the profile as real ones do. The
score is the time taken, with heavy penalties for leaving the line.
"""
from __future__ import annotations

import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from .. import GAME_DIR
from ..config import Settings
from ..paths import load_graph
from .scoring import ROUTES_FILE
from .sim import NoisyEye, _init, _worker, drive, random_routes, vary

RANGES = {"tracking": (0.8, 3.5), "steering": (0.6, 1.0), "line_width": (0.0, 2.0), "lookahead_min": (4.0, 9.0),
          "lookahead_time": (0.3, 1.0), "corner_speed": (3.5, 6.0), "keep_line": (1.5, 8.0), "keep_speed": (0.5, 5.0),
          "hurry": (0.2, 2.0), "calm": (0.0, 0.3), "cresting": (5.0, 14.0), "edge_margin": (1.9, 3.0)}
SAFE = 3.0          # metres off the line that cost nothing


def _score(args) -> tuple[int, float, float, bool]:
    who, spec, drive_cfg, seed = args
    settings = replace(_worker["settings"], drive=drive_cfg)
    rng = np.random.default_rng(seed)
    run = drive(_worker["graph"], settings, spec["start"], spec["goal"], vary(settings.car, 0.15, rng), NoisyEye(seed))
    if run["result"] == "no route":
        return who, 0.0, 0.0, True
    off = run["off_line_max_m"]
    lost = run["result"] in ("timeout", "gave up")
    cost = run["seconds"] * (1.0 + 0.05 * max(0.0, off - SAFE) ** 2 + 0.002 * run["swerves_per_km"]) + 300.0 * lost
    return who, cost, run["seconds"], off <= 4.5 and not lost


def main(settings: Settings, seconds: float = 60.0, routes: int = 24, seed: int = 100) -> dict[str, float]:
    specs = list(tomllib.loads(ROUTES_FILE.read_text(encoding="utf-8")).values())
    specs += list(random_routes(load_graph(GAME_DIR / "data" / "Paths"), max(0, routes - len(specs)), seed).values())
    rng, best, best_cost, tried, spread = np.random.default_rng(seed), settings.drive, None, 0, 0.35
    began = time.perf_counter()
    with ProcessPoolExecutor(initializer=_init, initargs=(settings, False)) as pool:
        while time.perf_counter() - began < seconds:
            batch = [best] if best_cost is None else []
            while len(batch) < 4:
                change = {}
                for name, (lo, hi) in RANGES.items():
                    if getattr(best, name) and rng.random() < 0.5:          # what is switched off stays off
                        change[name] = float(np.clip(getattr(best, name) + rng.normal(0, spread * (hi - lo)), lo, hi))
                batch.append(replace(best, **change))
            jobs = [(i, spec, cfg, seed + k) for i, cfg in enumerate(batch) for k, spec in enumerate(specs)]
            cost, drove, good = np.zeros(len(batch)), np.zeros(len(batch)), np.zeros(len(batch), int)
            for who, c, s, ok in pool.map(_score, jobs, chunksize=4):
                cost[who] += c
                drove[who] += s
                good[who] += ok
            tried += len(batch)
            i = int(cost.argmin())
            if best_cost is None:
                print(f"start: {drove[0]:.0f} s of driving, {good[0]} of {len(specs)} clean, cost {cost[0]:.0f}", flush=True)
                best_cost = cost[0]
            if cost[i] < best_cost:
                best, best_cost = batch[i], cost[i]
                print(f"{tried:4d} tried: {drove[i]:.0f} s, {good[i]} of {len(specs)} clean, cost {cost[i]:.0f}", flush=True)
            spread = max(0.06, spread * 0.95)
    found = {name: round(getattr(best, name), 2) for name in RANGES}
    print("\n[drive]")
    for name, value in found.items():
        print(f"{name} = {value}")
    return found

"""Plans a complete drive: tries several routes, works each one out to the last brake point, takes the fastest."""
from __future__ import annotations

from .config import CarProfile, DriveSettings
from .driver import Plan
from .paths import RoadGraph
from .route import RANKINGS, Route, drive_line, find_route


def plan_drive(g: RoadGraph, start: int, goal: int, cfg: DriveSettings, car: CarProfile, *, facing: float | None = None,
               at: tuple[float, float] | None = None, speed: float = 0.0, extra: dict[int, float] | None = None,
               blocks=()) -> tuple[Route, Plan] | None:
    """The fastest route found and its plan, or None. `at` is where the car is, `extra` and `blocks` what to avoid."""
    best, seen = None, set()
    for speeds in RANKINGS:
        route = find_route(g, start, goal, facing, extra, speeds)
        if route is None:
            return None
        if tuple(route.nodes) in seen:
            continue
        seen.add(tuple(route.nodes))
        plan = Plan(drive_line(g, route.nodes, cfg, at, car.min_radius, blocks), cfg, car, speed)
        # pieces marked as blocked cost their penalty here too, or a detour would never win
        cost = plan.seconds
        if extra:
            used = set(zip(route.nodes, route.nodes[1:]))
            cost += sum(more for e, more in extra.items() if (int(g.src[e]), int(g.dst[e])) in used)
        if best is None or cost < best[0]:
            best = (cost, route, plan)
    return best[1], best[2]

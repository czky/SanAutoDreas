"""Driving scores shared by the simulator and the in-game benchmark."""
from __future__ import annotations

import numpy as np

from .. import ROOT

ROUTES_FILE = ROOT / "benchmarks" / "routes.toml"


def score(t, xy, heading, speed, line: np.ndarray) -> dict:
    """Driving quality from a recorded run and the line it was meant to follow."""
    off = np.array([np.hypot(line[:, 0] - x, line[:, 1] - y).min() for x, y in xy])
    yaw = np.degrees(np.diff(np.unwrap(heading)) / np.maximum(np.diff(t), 1e-3))
    side = np.sign(yaw[np.abs(yaw) > 5])
    km = max(float(np.hypot(*np.diff(xy, axis=0).T).sum()) / 1000, 0.05)
    return {"mean_kmh": round(float(np.mean(speed)) * 3.6), "max_kmh": round(float(np.max(speed)) * 3.6),
            "off_line_p95_m": round(float(np.percentile(off, 95)), 1), "off_line_max_m": round(float(off.max()), 1),
            "swerves_per_km": round(float((np.diff(side) != 0).sum()) / km, 1)}

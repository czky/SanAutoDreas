"""Keeps a position fix across frames: local search, whole-map search when lost."""
from __future__ import annotations

import cv2

from . import BUILD_DIR
from .minimap import Fix, Localizer, radar_crop

MIN_SCORE = 0.6          # real fixes score 0.8 and up; below this the radar is hidden or covered
MISSES_BEFORE_RESET = 5  # tracked frames to lose before searching the whole map again
GLOBAL_INTERVAL = 2.0    # seconds between whole-map searches (each takes about half a second)


def load_localizer() -> Localizer:
    images = []
    for name, mode in (("map", cv2.IMREAD_COLOR), ("north", cv2.IMREAD_UNCHANGED), ("centre", cv2.IMREAD_UNCHANGED)):
        image = cv2.imread(str(BUILD_DIR / f"{name}.png"), mode)
        if image is None:
            raise SystemExit(f"build/{name}.png is missing. Run: python -m drivebot setup")
        images.append(image)
    return Localizer(*images)


class Tracker:
    def __init__(self, localizer: Localizer):
        self._loc = localizer
        self.fix: Fix | None = None
        self._misses = 0
        self._last_global = -GLOBAL_INTERVAL

    def update(self, frame, now: float) -> Fix | None:
        """Returns this frame's fix, or None when the radar could not be read."""
        return self.update_crop(*radar_crop(frame), now)

    def update_crop(self, crop, geom, now: float) -> Fix | None:
        new = self._loc.locate(crop, geom, self.fix) if self.fix else None
        if new is None or new.score < MIN_SCORE:
            new = None
            self._misses += 1
            lost = self.fix is None or self._misses >= MISSES_BEFORE_RESET
            if lost and now - self._last_global >= GLOBAL_INTERVAL:
                self._last_global = now
                new = self._loc.locate(crop, geom, None)
                if new is not None and new.score < MIN_SCORE:
                    new = None
        if new is not None:
            self.fix, self._misses = new, 0
        return new

"""Films benchmark runs: the game's picture next to a live map of the plan and the car.

The game window is recorded during the run. Afterwards the map, speed and
pedals are drawn beside it from the exact data of the same run.
"""
from __future__ import annotations

import csv
import math
import threading
import time

import cv2
import numpy as np

from .. import BUILD_DIR, capture
from ..radar import world_to_px

FPS = 30
SIZE, GAME = (1280, 720), (960, 720)
FOLDER = BUILD_DIR / "video"
INK, TEXT, DIM = (27, 21, 16), (243, 237, 230), (176, 161, 147)            # BGR, as on the web map
BRAKE, GO, HOLD, CAR, GOAL = (82, 82, 255), (127, 208, 53), (250, 247, 244), (255, 209, 79), (63, 210, 255)


def _writer(path, size):
    w = cv2.VideoWriter(str(path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"avc1"), FPS, size)
    if not w.isOpened():
        raise RuntimeError("no H.264 encoder found")
    return w


class Recorder:
    """Records the game window in the background until stopped."""

    def __init__(self, hwnd: int, name: str):
        FOLDER.mkdir(parents=True, exist_ok=True)
        self._hwnd, self._path = hwnd, FOLDER / f"{name}.raw.mp4"
        self.times: list[float] = []
        self.covered = 0                     # frames during which another window was in the way
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        cap, out, due = capture.WindowCapture(self._hwnd), None, time.monotonic()
        while not self._stop.is_set():
            if capture.is_foreground(self._hwnd):
                if capture.any_covered(self._hwnd):
                    self.covered += 1        # never film somebody's other windows
                else:
                    frame = cv2.resize(cap.grab(), GAME, interpolation=cv2.INTER_AREA)
                    out = out or _writer(self._path, GAME)
                    out.write(frame)
                    self.times.append(time.monotonic())
            due += 1 / FPS
            time.sleep(max(0.0, due - time.monotonic()))
        if out:
            out.release()

    def stop(self) -> np.ndarray:
        self._stop.set()
        self._thread.join()
        return np.array(self.times)


class _Type:
    """Text in the system's sans-serif font."""

    def __init__(self):
        self._face = cv2.FontFace("sans")

    def __call__(self, img, text, x, y, size, colour, weight=400, right=False):
        if right:
            x -= cv2.getTextSize((1, 1), text, (0, 0), self._face, size, weight)[2]
        cv2.putText(img, text, (int(x), int(y)), colour, self._face, size, weight)


def _polyline(img, pts, colour, width):
    cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], False, colour, width, cv2.LINE_AA, 4)


def compose(name: str, title: str, times: np.ndarray, plan, result: dict) -> str:
    """Draws the finished video of a run and returns its path."""
    with open(BUILD_DIR / f"truth_{name}.csv") as f:
        truth = {k: np.array(v, float) for k, v in zip(f.readline().strip().split(","), zip(*csv.reader(f)))}
    with open(BUILD_DIR / "drive_ticks.csv") as f:
        ticks = list(csv.DictReader(f))
    tick_t = np.array([float(r["t"]) for r in ticks])
    at = lambda key, t: float(np.interp(t, truth["t"], truth[key]))
    heading = np.unwrap(truth["heading"])
    speed = np.hypot(truth["vx"], truth["vy"])
    kind = np.where(plan.accel < -0.6, 0, np.where(plan.accel > 0.6, 1, 2))
    base = cv2.imread(str(BUILD_DIR / "map.png"))
    write, panel_w = _Type(), SIZE[0] - GAME[0]
    view_h, scale = 430, 1.15                                   # map part of the panel; pixels per metre
    film, out = cv2.VideoCapture(str(FOLDER / f"{name}.raw.mp4")), _writer(FOLDER / f"{name}.full.mp4", SIZE)
    begin, end = truth["t"][0], truth["t"][-1]
    travelled = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(truth["x"]), np.diff(truth["y"])))])
    for t in times:
        ok, frame = film.read()
        if not ok:
            break
        if t < begin - 0.5 or t > end + 2.0:
            continue
        img = np.full((SIZE[1], SIZE[0], 3), INK, np.uint8)
        img[:, :GAME[0]] = frame
        x, y, h, v = at("x", t), at("y", t), float(np.interp(t, truth["t"], heading)), float(np.interp(t, truth["t"], speed))
        # map, north up, the car in the middle
        c, k = world_to_px(np.array([x, y])), base.shape[0] / 6000.0 / scale
        shot = cv2.warpAffine(base, np.float32([[k, 0, c[0] - panel_w / 2 * k], [0, k, c[1] - view_h / 2 * k]]),
                              (panel_w, view_h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        shot = (shot * 0.6).astype(np.uint8)
        q = np.stack([(plan.line[:, 0] - x) * scale + panel_w / 2, (y - plan.line[:, 1]) * scale + view_h / 2], axis=1)
        seen = np.flatnonzero((np.abs(q - (panel_w / 2, view_h / 2)) < 300).all(axis=1))
        for run in np.split(seen, np.flatnonzero(np.diff(seen) > 1) + 1) if len(seen) else []:
            _polyline(shot, q[run], INK, 7)
            for a in run[:-1]:
                _polyline(shot, q[a:a + 2], (BRAKE, GO, HOLD)[kind[a]], 4)
        past = truth["t"] <= t
        _polyline(shot, np.stack([(truth["x"][past] - x) * scale + panel_w / 2, (y - truth["y"][past]) * scale + view_h / 2], axis=1)[-400:], CAR, 1)
        for corner in plan.corners:
            p = q[corner.apex]
            if (np.abs(p - (panel_w / 2, view_h / 2)) < (140, 200)).all():
                cv2.circle(shot, (int(p[0]), int(p[1])), 4, INK, -1, cv2.LINE_AA)
                cv2.circle(shot, (int(p[0]), int(p[1])), 4, HOLD, 1, cv2.LINE_AA)
                write(shot, f"{corner.speed * 3.6:.0f}", p[0] + 9, p[1] + 5, 15, HOLD, 600)
        turn = np.array([[math.cos(h), math.sin(h)], [-math.sin(h), math.cos(h)]])
        arrow = np.array([[0, -11], [7, 8], [0, 4], [-7, 8]]) @ turn.T + (panel_w / 2, view_h / 2)
        cv2.fillPoly(shot, [np.round(arrow * 16).astype(np.int32)], CAR, cv2.LINE_AA, 4)
        img[:view_h, GAME[0]:] = shot
        # numbers
        left, right = GAME[0] + 22, SIZE[0] - 22
        clock = min(max(t - begin, 0.0), end - begin)
        write(img, f"{v * 3.6:.0f}", left, view_h + 82, 74, TEXT, 700)
        write(img, "km/h", right, view_h + 82, 24, DIM, 400, right=True)
        near = int(np.searchsorted(tick_t, t, side="right")) - 1
        keys = ticks[near]["keys"] if 0 <= near < len(ticks) and t - tick_t[near] < 0.3 else ""
        for j, (label, colour, on) in enumerate((("Brake", BRAKE, "s" in keys), ("Throttle", GO, "w" in keys))):
            bx = left + j * 142
            cv2.rectangle(img, (bx, view_h + 108), (bx + 134, view_h + 140), colour if on else (69, 55, 43), -1)
            write(img, label, bx + 12, view_h + 131, 19, INK if on else DIM, 600)
        i = int(np.hypot(plan.line[:, 0] - x, plan.line[:, 1] - y).argmin())
        ahead = next((q_ for q_ in plan.corners if q_.apex >= i), None)
        rows = [("Time", f"{int(clock // 60)}:{clock % 60:04.1f}"), ("Distance", f"{float(np.interp(t, truth['t'], travelled)) / 1000:.2f} km"),
                ("Next corner", f"{abs(math.degrees(ahead.angle)):.0f}\u00b0 in {(ahead.apex - i) * plan.step:.0f} m" if ahead else "none")]
        for j, (label, value) in enumerate(rows):
            write(img, label, left, view_h + 178 + 27 * j, 18, DIM)
            write(img, value, right, view_h + 178 + 27 * j, 18, TEXT, 600, right=True)
        write(img, title, left, view_h + 272, 17, TEXT, 600)
        out.write(img)
    film.release()
    out.release()
    return str(FOLDER / f"{name}.full.mp4")

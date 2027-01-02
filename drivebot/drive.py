"""The driving loop: radar pixels in, key presses out, web map alongside.

It follows the planned line and has no idea what is on the road, so use it on
empty roads (`launch` turns traffic off by default). Keys are sent only while
the game is the front window. When the game loses focus it pauses and the loop
lets go of the keys; when focus returns it leaves the pause menu and carries
on to the same destination.
"""
from __future__ import annotations

import ctypes
import math
import threading
import time

import cv2

from . import GAME_DIR, SETTINGS, capture, keys, menu
from .config import Settings
from .guard import require_single_player
from .minimap import radar_crop
from .paths import load_graph
from .pilot import Pilot
from .server import AppState, serve
from .tracker import Tracker, load_localizer

COVERED = "Another window covers the game's radar"
LOG_HEADER = "t,x,y,facing_deg,speed,turn_rate,target,steer,throttle,keys,seen,off,status,route,raw_x,raw_y,raw_facing,took\n"


class KeyState:
    """Presses and releases only what changes, and can let go of everything."""

    def __init__(self):
        self._down: set[str] = set()

    def hold(self, wanted: set[str]) -> None:
        for key in self._down - wanted:
            keys.release(key)
        for key in wanted - self._down:
            keys.press(key)
        self._down = set(wanted)

    def release(self) -> None:
        self.hold(set())


def telemetry(pilot: Pilot, down: set[str], names) -> dict:
    """What the web page shows about the driving right now."""
    out = {"throttle": names.accelerate in down, "brake": names.brake in down,
           "steer": round(pilot.cmd.steer, 2), "pedal": round(pilot.cmd.throttle, 2), "status": pilot.cmd.status}
    if pilot.follower is not None:
        out |= {"plan": pilot._route_id, "target": round(pilot.follower.target, 1), "index": pilot.follower.index,
                "off": round(pilot.follower.off, 1)}
        ahead = pilot.follower.next_corner()
        if ahead:
            corner, to_brake, to_apex = ahead
            out["corner"] = {"angle": round(math.degrees(corner.angle)), "speed": round(corner.speed, 1),
                             "radius": round(corner.radius), "to_brake": round(to_brake), "to_apex": round(to_apex)}
    return out


def run(settings: Settings = SETTINGS, port: int | None = None, hz: float = 20.0,
        watch_only: bool = False, log_path: str | None = None) -> None:
    """Serves the map and drives when asked. With `watch_only` no key is ever sent."""
    port = port or settings.web.port
    tracker = Tracker(load_localizer())
    state = AppState(load_graph(GAME_DIR / "data" / "Paths"), settings.drive, settings.car,
                     can_drive=not watch_only, background=True)
    server = serve(state, port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"map at http://127.0.0.1:{port}/  style {settings.style}, car {settings.car.name}", flush=True)
    log = open(log_path, "w") if log_path else None
    if log:
        log.write(LOG_HEADER)

    # Late key presses are crashes: other programs may wait.
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x80)        # HIGH_PRIORITY_CLASS
    held, pilot = KeyState(), Pilot(state, settings)
    cap, hwnd, last_unpause, lost, covered = None, 0, 0.0, 0, False
    try:
        while True:
            now = time.monotonic()
            if not hwnd or capture.find_game_window() != hwnd:
                held.release()
                hwnd, cap = capture.find_game_window(), None
                if not hwnd:
                    time.sleep(1.0)
                    continue
                require_single_player(hwnd, GAME_DIR)
                cap = capture.WindowCapture(hwnd)
                print("game window found", flush=True)
            frame = fix = None
            try:
                frame = cap.grab()
                fix = tracker.update(frame, now)
            except (TimeoutError, cv2.error):      # window minimised or off-screen
                pass
            if fix is None and capture.is_covered(hwnd):
                state.note, covered = COVERED, True
            elif covered:
                state.note, covered = "", False
            front = capture.is_foreground(hwnd)
            if log and fix is None and frame is not None and front and state.driving and lost < 40:
                cv2.imwrite(log_path + f".lost{lost:02d}.png", radar_crop(frame)[0])
                lost += 1
            if fix is None and frame is not None and menu.is_menu(frame):
                # Paused. Back in front after an alt-tab, leave the pause menu and carry on.
                held.release()
                pilot.pause()
                if state.driving and front and now - last_unpause > 1.5:
                    keys.tap("esc")
                    last_unpause = now
            else:
                down = pilot.tick(now, fix)
                if not front:
                    held.release()
                    pilot.pause()
                else:
                    held.hold(down)
                state.telemetry = telemetry(pilot, down, settings.keys)
                if log and state.driving and pilot.follower and pilot.pose:
                    x, y, facing = pilot.pose
                    log.write(f"{now:.3f},{x:.1f},{y:.1f},{math.degrees(facing):.1f},{pilot.speed:.1f},"
                              f"{pilot.turn_rate:.2f},{pilot.follower.target:.1f},{pilot.cmd.steer:.2f},"
                              f"{pilot.cmd.throttle:.2f},{''.join(sorted(down))},{int(fix is not None)},"
                              f"{pilot.follower.off:.1f},{pilot.cmd.status},{state.route_id},"
                              + (f"{fix.x:.2f},{fix.y:.2f},{math.degrees(fix.facing if fix.facing is not None else fix.heading):.2f}"
                                 if fix else ",,") + f",{time.monotonic() - now:.4f}\n")
                    log.flush()
            time.sleep(max(0.0, 1.0 / hz - (time.monotonic() - now)))
    finally:
        held.release()

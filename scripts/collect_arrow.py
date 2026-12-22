"""Collects radar crops where the player's heading differs from the camera's.

    python scripts/collect_arrow.py COUNT [OUT_DIR]

With the player standing or parked, turns the camera by random amounts with
the mouse and saves the radar crop with the true player and camera headings.
"""
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from drivebot import BUILD_DIR, capture, keys, menu
from drivebot.gamemem import Game
from drivebot.minimap import radar_crop


def main() -> None:
    count = int(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else BUILD_DIR / "radar_arrow"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    hwnd = capture.find_game_window()
    game, cap = Game(), capture.WindowCapture(hwnd)
    menu.resume(hwnd, cap)
    for i in range(count):
        if not capture.is_foreground(hwnd):
            raise SystemExit("game lost focus; stopped")
        step = rng.choice((-40, 40))
        for _ in range(rng.randrange(2, 25)):
            keys.mouse_move(step, 0)
            time.sleep(0.015)
        time.sleep(0.5)
        frame = cap.grab()
        truth = game.truth()
        crop, _ = radar_crop(frame)
        cv2.imwrite(str(out / f"{i:03d}.png"), crop)
        (out / f"{i:03d}.json").write_text(json.dumps({
            "frame_size": [frame.shape[1], frame.shape[0]], "x": truth.x, "y": truth.y,
            "heading": truth.heading, "camera_heading": truth.camera_heading,
            "radar_range": truth.radar_range, "speed": truth.speed, "in_vehicle": truth.in_vehicle}))
    print(f"saved {count} samples to {out}")


if __name__ == "__main__":
    main()

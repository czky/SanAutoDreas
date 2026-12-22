"""Collects radar crops with ground truth from the running single-player game.

    python scripts/collect_radar.py COUNT [OUT_DIR] [SEED]

Teleports the player to random road nodes, turns the camera by a random
amount, and saves the radar region of the screen next to a JSON file with
the true position, camera heading and radar range. Start the game first:
    python -m drivebot launch
"""
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from drivebot import BUILD_DIR, GAME_DIR, capture, keys, menu
from drivebot.gamemem import Game
from drivebot.minimap import radar_crop
from drivebot.paths import load_graph


def main() -> None:
    count = int(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else BUILD_DIR / "radar_set"
    rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    out.mkdir(parents=True, exist_ok=True)

    graph = load_graph(GAME_DIR / "data" / "Paths")
    nodes = [i for i in range(len(graph.pos)) if graph.flood[i] == 1 and not graph.minor[i]]
    hwnd = capture.find_game_window()
    game, cap = Game(), capture.WindowCapture(hwnd)
    menu.resume(hwnd, cap)

    # The save starts inside the Johnson house, facing its exit marker.
    deadline = time.monotonic() + 15
    while game.truth().interior != 0:
        if time.monotonic() > deadline or not capture.is_foreground(hwnd):
            keys.release("w")
            raise SystemExit("could not walk out of the building")
        keys.press("w")
        time.sleep(0.2)
    keys.release("w")
    time.sleep(3.0)

    saved = 0
    while saved < count:
        x, y, z = (float(v) for v in graph.pos[rng.choice(nodes)])
        end = time.monotonic() + 2.5
        while time.monotonic() < end:      # hold in place while the area streams in
            game.teleport(x, y, z + 1.5)
            time.sleep(0.05)
        if not capture.is_foreground(hwnd) or menu.is_menu(cap.grab()):
            menu.resume(hwnd, cap)
            continue
        for _ in range(rng.randrange(0, 12)):   # turn the camera
            keys.mouse_move(rng.choice((-60, 60)), 0)
            time.sleep(0.02)
        time.sleep(1.2)
        frame = cap.grab()
        truth = game.truth()
        if not capture.is_foreground(hwnd) or menu.is_menu(frame) or truth.interior != 0:
            continue
        crop, _ = radar_crop(frame)
        name = f"{saved:03d}"
        cv2.imwrite(str(out / f"{name}.png"), crop)
        (out / f"{name}.json").write_text(json.dumps({
            "frame_size": [frame.shape[1], frame.shape[0]],
            "x": truth.x, "y": truth.y, "z": truth.z,
            "camera_heading": truth.camera_heading, "radar_range": truth.radar_range,
        }))
        saved += 1
        print(name, f"({truth.x:.0f}, {truth.y:.0f}) cam {truth.camera_heading:+.2f} range {truth.radar_range:.0f}")


if __name__ == "__main__":
    main()

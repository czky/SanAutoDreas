"""Scores the localizer on radar crops saved by collect_radar.py.

    python scripts/eval_radar.py [SET_DIR] [--tracking]

Default is a global search with no prior. --tracking gives each sample a prior
120 m away from the truth, as the live loop would have from the previous frame.
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from drivebot import BUILD_DIR
from drivebot.minimap import Fix, geometry_for
from drivebot.tracker import load_localizer


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tracking = "--tracking" in sys.argv
    folder = Path(args[0]) if args else BUILD_DIR / "radar_set"
    loc = load_localizer()
    pos_err, head_err, scores, times, bad = [], [], [], [], []
    for meta_path in sorted(folder.glob("*.json")):
        meta = json.loads(meta_path.read_text())
        crop = cv2.imread(str(meta_path.with_suffix(".png")))
        _, geom = geometry_for(*meta["frame_size"])
        prior = Fix(meta["x"] + 85, meta["y"] - 85, 0.0, meta["radar_range"], 0.0) if tracking else None
        t = time.perf_counter()
        fix = loc.locate(crop, geom, prior)
        times.append(time.perf_counter() - t)
        if fix is None:
            bad.append((meta_path.stem, "no N marker"))
            continue
        err = math.hypot(fix.x - meta["x"], fix.y - meta["y"])
        dh = math.degrees(abs(math.remainder(fix.heading - meta["camera_heading"], math.tau)))
        pos_err.append(err); head_err.append(dh); scores.append(fix.score)
        if err > 15:
            bad.append((meta_path.stem, f"err {err:.0f} m, score {fix.score:.2f}, range {fix.range:.0f}, "
                                        f"heading err {dh:.1f} deg, truth ({meta['x']:.0f}, {meta['y']:.0f})"))
    pos, head = np.array(pos_err), np.array(head_err)
    print(f"samples {len(pos)}  mode {'tracking' if tracking else 'global'}")
    print(f"position error m: median {np.median(pos):.2f}  p90 {np.percentile(pos, 90):.2f}  max {pos.max():.1f}")
    print(f"within 5 m: {(pos < 5).mean():.0%}   within 15 m: {(pos < 15).mean():.0%}")
    print(f"heading error deg: median {np.median(head):.2f}  p90 {np.percentile(head, 90):.2f}  max {head.max():.1f}")
    print(f"score: min {min(scores):.2f} median {np.median(scores):.2f}   time per fix: {np.median(times) * 1000:.0f} ms")
    for name, why in bad:
        print("  miss", name, why)


if __name__ == "__main__":
    main()

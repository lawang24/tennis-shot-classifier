"""Print the peak wrist speed of every shot in a saved analysis:

    tennis-shot-classifier predict match.mp4 --save match.json
    python examples/wrist_speed.py match.json

Speed is in body heights per second, measured in the image. It ignores motion toward or away
from the camera, so use it to compare swings filmed from the same place.
"""
import sys

import numpy as np

from tennis_shot_classifier import JOINT_NAMES, Analysis

WRISTS = [JOINT_NAMES.index("left_wrist"), JOINT_NAMES.index("right_wrist")]


def main():
    result = Analysis.load(sys.argv[1])
    arrays = result.to_numpy()
    times = arrays["times"]
    wrists = arrays["joints"][:, WRISTS]
    positions = np.where(wrists[..., 2:] >= .3, wrists[..., :2], np.nan)
    speed = np.linalg.norm(np.diff(positions, axis=0), axis=2) / np.diff(times)[:, None]
    height = arrays["player_box"][:, 3] - arrays["player_box"][:, 1]
    print("time,stroke,peak_wrist_speed")
    for shot in result.shots:
        near = np.abs(times - shot.time) <= .5
        values = speed[near[1:]]
        # Blank when the wrists were not visible around the shot.
        peak = f"{np.nanmax(values) / np.nanmedian(height[near]):.2f}" if np.isfinite(values).any() else ""
        print(f"{shot.time:.2f},{shot.stroke},{peak}")


if __name__ == "__main__":
    main()

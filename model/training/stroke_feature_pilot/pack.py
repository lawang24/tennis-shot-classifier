"""Pack the reviewed raw pilot observations into masked classifier inputs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tennis_shot_classifier._inference import window
from tennis_shot_classifier._inference.window import OBJECT_FEATURES, pack_window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    run = json.loads((folder / "run.json").read_text())
    with (folder / "coverage.csv").open(newline="") as stream:
        clips = list(csv.DictReader(stream))
    if len(clips) != len(run["selected_events"]):
        raise ValueError("Extraction is incomplete.")

    joints, objects, normalization, labels, clip_ids, frame_times, grid_times = [], [], [], [], [], [], []
    feature_names = [
        f"{joint}_{channel}" for joint in run["joints"] for channel in ("x", "y", "confidence", "valid")
    ]
    for clip, expected in zip(clips, run["selected_events"]):
        feature = json.loads((folder / f"{clip['clip']}.json").read_text())
        if feature["event"] != expected or len(feature["frames"]) != run["steps"]:
            raise ValueError(f"Extracted data do not match run metadata for {clip['clip']}")
        rows = feature["frames"]
        pose, tracked, valid = pack_window(rows, len(run["joints"]), run["joint_confidence_threshold"])
        joints.append(pose)
        objects.append(tracked)
        normalization.append(valid)
        labels.append(run["classes"].index(expected["label"]))
        clip_ids.append(clip["clip"])
        frame_times.append([row["source_seconds"] for row in rows])
        grid_times.append([row["sample_seconds"] for row in rows])

    with (folder / "features.npz").open("xb") as stream:
        np.savez_compressed(
            stream, joints=np.stack(joints), objects=np.stack(objects),
            normalization_valid=np.stack(normalization), labels=np.asarray(labels, dtype=np.int64),
            classes=run["classes"], clip_ids=clip_ids, joint_channels=feature_names,
            object_channels=OBJECT_FEATURES, frame_seconds=frame_times, sample_seconds=grid_times,
            packer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            normalization_sha256=hashlib.sha256(Path(window.__file__).read_bytes()).hexdigest(),
        )


if __name__ == "__main__":
    main()

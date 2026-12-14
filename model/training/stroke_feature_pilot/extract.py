"""Export a training-only pilot using the local tennis-highlights trackers."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch

if not __package__:  # The documented pilot command also runs this file directly.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tennis_shot_classifier._inference import features
from tennis_shot_classifier._inference.features import (
    BALL_WEIGHT, CORE_JOINTS, CORE_MINIMUM, FPS, JOINTS, JOINT_CONFIDENCE, POSE_WEIGHT,
    RACKET_SOURCE, RACKET_WEIGHT, RASTER, STEPS, Trackers, near_pose, racket_observation,
    rackets_with_flow, read_window,
)
from model.training.build_dataset import (
    DEFAULT_MANIFEST, SHOT_CLASSES as CLASSES, dataset_root, load_manifest, manifest_hashes,
)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def select_events(manifest):
    train = manifest["splits"]["train"]
    selected = []
    for source_number, source_id in enumerate(train["source_ids"]):
        source = manifest["sources"][source_id]
        events = [event for event in train["events"] if event["source_id"] == source_id]
        for label_number, label in enumerate(CLASSES):
            candidates = sorted(
                (event for event in events if event["label"] == label
                 and 1.2 <= event["timestamp_seconds"] <= source["media"]["duration_seconds"] - 1.2),
                key=lambda event: event["timestamp_seconds"],
            )
            quantile = (0.2, 0.4, 0.6, 0.8)[(source_number + label_number) % 4]
            selected.append(candidates[round(quantile * (len(candidates) - 1))])
    return selected


def draw(frame, row, bones, label):
    colors = {"joints": (255, 220, 50), "ball": (0, 255, 255), "racket": (245, 75, 255)}
    view = cv2.resize(frame, (960, 540))

    def point(value):
        return tuple(np.rint(np.asarray(value[:2]) / 2).astype(int))

    joints = row["joints"]
    if joints is not None:
        for a, b in bones:
            if joints[a][2] >= JOINT_CONFIDENCE and joints[b][2] >= JOINT_CONFIDENCE:
                cv2.line(view, point(joints[a]), point(joints[b]), colors["joints"], 2, cv2.LINE_AA)
        for joint in joints:
            if joint[2] >= JOINT_CONFIDENCE:
                cv2.circle(view, point(joint), 3, colors["joints"], -1, cv2.LINE_AA)
    for key, radius in (("ball", 6), ("racket", 9)):
        record = row[key]
        if record is not None:
            cv2.circle(view, point(record["xy"]), radius, colors[key],
                       2 if record["status"] == "detected" else 1, cv2.LINE_AA)
    cv2.rectangle(view, (0, 0), (960, 54), (26, 25, 24), -1)
    cv2.putText(view, f"{label}   {row['offset_seconds']:+.2f}s from annotation", (14, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.53, (246, 246, 246), 1, cv2.LINE_AA)
    for x, key, present in (
        (14, "joints", row["pose_usable"]),
        (174, "ball", row["ball"] is not None),
        (290, "racket", row["racket"] is not None),
    ):
        status = "missing"
        if present:
            status = "usable" if key == "joints" else row[key]["status"]
        cv2.putText(view, f"{key} {status}", (x, 42), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, colors[key], 1, cv2.LINE_AA)
    return view


def encode(path, views):
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "960x540", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
        "-threads", "2", "-preset", "fast", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for view in views:
            process.stdin.write(view.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"Failed to encode {path}")


def coverage(rows):
    return {
        "steps": len(rows),
        "unique_source_frames": len({row["source_frame"] for row in rows}),
        "pose_usable": sum(row["pose_usable"] for row in rows),
        "ball_detected": sum(row["ball"] is not None for row in rows),
        "racket_detected": sum(row["racket"] is not None and row["racket"]["status"] == "detected"
                               for row in rows),
        "racket_flow_tracked": sum(row["racket"] is not None and row["racket"]["status"] == "flow_tracked"
                                   for row in rows),
        "all_three": sum(row["pose_usable"] and row["ball"] is not None and row["racket"] is not None
                         for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", help="Auto-select CPU, MPS or CUDA when omitted")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    events = select_events(manifest)
    sources = {event["source_id"]: manifest["sources"][event["source_id"]] for event in events}
    data_root = dataset_root(args.manifest)
    for source in sources.values():
        for key in ("media", "labels"):
            record = source[key]
            if file_hash(data_root / record["path"]) != record["sha256"]:
                raise RuntimeError(f"Manifest hash mismatch: {record['path']}")
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    args.output.mkdir(parents=True)
    legacy = args.legacy.resolve()
    print(f"Loading trackers on {device}", flush=True)
    models = Trackers(legacy, args.output.resolve(), device)
    write_json(args.output / "run.json", {
        "dataset_id": manifest["dataset_id"], **manifest_hashes(args.manifest, manifest),
        "extractor_sha256": file_hash(Path(__file__)),
        "features_sha256": file_hash(Path(features.__file__)),
        "tracker_files": {str(path): file_hash(legacy / path) for path in (
            Path("pose_pipeline.py"), Path("track_ball.py"), Path("tracknet.py"), RACKET_SOURCE,
            POSE_WEIGHT, BALL_WEIGHT, RACKET_WEIGHT,
        )},
        "device": device, "versions": models.versions, "threads": args.threads,
        "fps": FPS, "steps": STEPS, "classes": CLASSES, "joints": JOINTS,
        "joint_confidence_threshold": JOINT_CONFIDENCE, "minimum_core_joints": CORE_MINIMUM,
        "core_joint_indices": CORE_JOINTS, "raster_width_height": RASTER,
        "sources": sources, "selected_events": events,
    })
    output_rows = []
    for number, event in enumerate(events, 1):
        slug = f"{event['source_id']}-{event['label']}-{event['annotation_index']:03}"
        print(f"{number}/{len(events)} {slug} at {event['timestamp_seconds']:.3f}s", flush=True)
        path = data_root / sources[event["source_id"]]["media"]["path"]
        window = read_window(path, event["timestamp_seconds"])
        rows, frames = models.extract(*window)
        summary = coverage(rows)
        report = {
            "clip": slug, **event, "split": "train",
            **summary, **{f"center_{key}": value for key, value in coverage(rows[21:40]).items()},
        }
        output_rows.append(report)
        bones = models.pose_helpers.COCO_SKELETON
        encode(args.output / f"{slug}.mp4", (
            draw(frame, row, bones, event["label"]) for frame, row in zip(frames, rows)
        ))
        cv2.imwrite(str(args.output / f"{slug}.jpg"), draw(frames[30], rows[30], bones, event["label"]))
        write_json(args.output / f"{slug}.json", {"event": event, "coverage": report, "frames": rows})
        with (args.output / "coverage.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=report.keys())
            writer.writeheader()
            writer.writerows(output_rows)
        print(summary, flush=True)


if __name__ == "__main__":
    main()

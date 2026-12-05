"""Export train and validation features using the reviewed pilot extractors."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from model.training.build_dataset import DEFAULT_MANIFEST, dataset_root, load_manifest, manifest_hashes
from model.training.stroke_feature_pilot import extract
from demo.features import gru_window, stroke_gru as features
from model.stroke_gru import classifier


def export_features(manifest_path, legacy, output, device):
    manifest = load_manifest(manifest_path)
    splits = ("train", "validation")
    events = [(split, event) for split in splits for event in manifest["splits"][split]["events"]]
    root = dataset_root(manifest_path)
    sources = {event["source_id"]: manifest["sources"][event["source_id"]] for _, event in events}
    weights = ("pose_pipeline.py", "track_ball.py", "tracknet.py", extract.RACKET_SOURCE,
               extract.POSE_WEIGHT, extract.BALL_WEIGHT, extract.RACKET_WEIGHT)
    metadata = {
        **manifest_hashes(manifest_path, manifest),
        "code_sha256": {path.name: extract.file_hash(path) for path in (
            Path(__file__), Path(extract.__file__), Path(features.__file__), Path(gru_window.__file__), Path(classifier.__file__).with_name("spec.json"),
        )},
        "trackers": {str(path): extract.file_hash(legacy / path) for path in weights},
        "steps": extract.STEPS, "fps": extract.FPS, "classes": list(extract.CLASSES),
        "device": device, "torch": str(torch.__version__), "opencv": cv2.__version__,
    }
    for source in sources.values():
        for key in ("media", "labels"):
            record = source[key]
            if extract.file_hash(root / record["path"]) != record["sha256"]:
                raise ValueError(f"Source hash mismatch: {record['path']}")
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "windows"
    cache.mkdir(exist_ok=True)
    metadata_path = output / "export.json"
    if metadata_path.exists():
        if json.loads(metadata_path.read_text()) != metadata:
            raise ValueError("Export settings changed. Choose a new output folder.")
    else:
        extract.write_json(metadata_path, metadata)

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    with TemporaryDirectory(prefix="stroke-trackers-") as scratch:
        trackers = None
        for number, (split, event) in enumerate(events, 1):
            source_id = event["source_id"]
            clip = f"{source_id}-{event['annotation_index']:04}"
            target = cache / f"{clip}.npz"
            if target.exists():
                continue
            print(f"{number}/{len(events)} {split} {clip}", flush=True)
            if trackers is None:
                trackers = extract.Trackers(legacy, Path(scratch), device)
            source = sources[source_id]["media"]
            # Leave room for TrackNet's pre-roll at the start of a recording.
            anchor = min(max(1.1, event["timestamp_seconds"]), source["duration_seconds"] - 1.1)
            rows, _ = trackers.extract(*extract.read_window(root / source["path"], anchor))
            joints, objects, valid = gru_window.pack_window(
                rows, len(extract.JOINTS), extract.JOINT_CONFIDENCE,
            )
            with target.with_suffix(".tmp").open("wb") as stream:
                np.savez_compressed(
                    stream, joints=joints, objects=objects, normalization_valid=valid,
                    clip=clip, source_id=source_id, split=split, label=event["label"],
                    annotation_seconds=event["timestamp_seconds"], window_center_seconds=anchor,
                    source_seconds=[row["source_seconds"] for row in rows],
                    sample_seconds=[row["sample_seconds"] for row in rows],
                    coverage=json.dumps(extract.coverage(rows)),
                )
            os.replace(target.with_suffix(".tmp"), target)
    print(f"Exported {len(events)} windows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, type=Path)
    parser.add_argument("--legacy", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    export_features(args.manifest, args.legacy.resolve(), args.output, args.device)


if __name__ == "__main__":
    main()

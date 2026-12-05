"""Score a Stroke GRU checkpoint on the locked, previously extracted feature windows."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from model.stroke_gru.classifier import Checkpoint
from model.training.locked_benchmark import (
    BENCHMARK_SHA256,
    BENCHMARK_DIR,
    centered_windows,
    load_benchmark,
    score_centered,
)


def verified_bytes(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return raw


def checkpoint_predictions(checkpoint_path, feature_index=None):
    load_benchmark()
    if feature_index is None:
        run = BENCHMARK_DIR.parents[1] / "outputs/runs/frozen-740-pilot-vs-antoine"
        feature_index = run / f"features-{BENCHMARK_SHA256[:12]}-test.json"
    raw_index = verified_bytes(feature_index, "3d497351736326bcce7225e49e3b73277caee8067da72adc7bdbf62d1377ce75")
    index = json.loads(raw_index)
    locked_ids = [row["clip_id"] for row in centered_windows()]
    if (
        index["split"] != "test"
        or index["manifest_sha256"] != BENCHMARK_SHA256
        or [row["clip"] for row in index["windows"]] != locked_ids
    ):
        raise ValueError("Feature index differs from the locked test selection")

    weights = checkpoint_path.read_bytes()
    checkpoint = Checkpoint(BytesIO(weights))
    features = []
    for record in index["windows"]:
        path = feature_index.parent / "windows" / (record["clip"] + ".npz")
        with np.load(BytesIO(verified_bytes(path, record["sha256"])), allow_pickle=False) as window:
            features.append(np.column_stack((window["joints"], window["objects"])))

    probabilities = checkpoint.predict_proba(np.stack(features))
    if probabilities.shape != (len(features), len(checkpoint.classes)) or not np.isfinite(probabilities).all():
        raise ValueError("Checkpoint returned invalid probabilities")
    predictions = []
    for record, winner in zip(index["windows"], probabilities.argmax(axis=1)):
        prediction = checkpoint.classes[winner] if record["valid_frames"] else "tracking_failure"
        predictions.append({"clip_id": record["clip"], "prediction": prediction})
    return {
        "benchmark_sha256": BENCHMARK_SHA256,
        "checkpoint_sha256": sha256(weights).hexdigest(),
        "feature_index_sha256": sha256(raw_index).hexdigest(),
        "checkpoint_classes": list(checkpoint.classes),
        "variant": checkpoint.variant,
        "predictions": predictions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--feature-index", type=Path, help="Restored feature index beside its windows/ directory")
    args = parser.parse_args()
    try:
        submission = checkpoint_predictions(args.checkpoint, args.feature_index)
        result = score_centered(submission)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    for key in ("feature_index_sha256", "checkpoint_classes", "variant"):
        result[key] = submission[key]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

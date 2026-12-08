"""Verify the permanent AI holdout and score centered-window predictions."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

from model.training.build_dataset import file_sha256


DATASETS_DIR = Path(__file__).resolve().parents[2] / "datasets"
BENCHMARK_DIR = DATASETS_DIR / "window_benchmarks"
BENCHMARK_SHA256 = "346e381d9ac6e878e1499229c8e14fe1d4f45fdc7792d7213522e0ba8bced173"


def verify_file(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


# Opt-in substitute recordings, such as YouTube re-downloads, for machines without the original media.
# Label, review and benchmark files are still verified. Results are not comparable to verified runs.
UNVERIFIED_MEDIA_ENV = "TSC_UNVERIFIED_MEDIA"
unverified_media = {}


def verify_media(path, expected):
    """Verify a recording, or with TSC_UNVERIFIED_MEDIA=1 record a substitute's actual hash."""
    if os.environ.get(UNVERIFIED_MEDIA_ENV) != "1":
        return verify_file(path, expected)
    actual = file_sha256(path)
    if actual != expected:
        unverified_media[str(path)] = {"expected_sha256": expected, "actual_sha256": actual}
        print(f"WARNING: using unverified recording {path}", file=sys.stderr)


def load_benchmark():
    path = BENCHMARK_DIR / "benchmark.json"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != BENCHMARK_SHA256:
        raise ValueError(f"SHA-256 mismatch for {path}")
    benchmark = json.loads(raw)
    for name, digest in benchmark["files"].items():
        verify_file(BENCHMARK_DIR / name, digest)
    return benchmark


def centered_windows():
    with (BENCHMARK_DIR / "windows.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def score_centered(submission):
    benchmark = load_benchmark()
    if submission["benchmark_sha256"] != BENCHMARK_SHA256:
        raise ValueError("Predictions belong to a different benchmark")
    windows = centered_windows()
    classes = benchmark["classes"]
    if not re.fullmatch("[0-9a-f]{64}", submission["checkpoint_sha256"]):
        raise ValueError("Expected a checkpoint SHA-256")
    outcomes = [*classes, "tracking_failure"]
    predictions = {}
    for row in submission["predictions"]:
        clip = row["clip_id"]
        prediction = row["prediction"]
        if prediction not in outcomes or clip in predictions:
            raise ValueError(f"Invalid prediction or duplicate clip: {clip}")
        predictions[clip] = prediction
    expected = {row["clip_id"] for row in windows}
    if predictions.keys() != expected:
        raise ValueError(f"Expected exactly one result per locked window "
                         f"({len(expected - predictions.keys())} missing, "
                         f"{len(predictions.keys() - expected)} extra)")

    confusion = {label: dict.fromkeys(outcomes, 0) for label in classes}
    for row in windows:
        confusion[row["label"]][predictions[row["clip_id"]]] += 1
    correct = sum(confusion[label][label] for label in classes)
    failures = sum(counts["tracking_failure"] for counts in confusion.values())
    tracked = len(windows) - failures
    return {
        "benchmark_id": benchmark["benchmark_id"], "benchmark_sha256": submission["benchmark_sha256"],
        "checkpoint_sha256": submission["checkpoint_sha256"], "windows": len(windows),
        "correct": correct, "tracking_failures": failures, "tracked": tracked,
        "accuracy_all_windows": correct / len(windows),
        "accuracy_tracked": correct / tracked if tracked else None,
        "confusion_by_reference": confusion,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="Verify locked references and the source videos")
    verify.add_argument("--datasets", type=Path, default=BENCHMARK_DIR.parent)
    score = commands.add_parser("score", help="Score one prediction per locked window")
    score.add_argument("predictions", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "verify":
            benchmark = load_benchmark()
            for source in benchmark["sources"].values():
                media = source["media"]
                verify_media(args.datasets / media["path"], media["sha256"])
            windows = centered_windows()
            result = {
                "benchmark_id": benchmark["benchmark_id"], "benchmark_sha256": BENCHMARK_SHA256,
                "verified_recordings": len(benchmark["sources"]), "centered_windows": len(windows),
                "class_counts": dict(Counter(row["label"] for row in windows)),
            }
            if unverified_media:
                result["unverified_media"] = unverified_media
        else:
            result = score_centered(json.loads(args.predictions.read_bytes()))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

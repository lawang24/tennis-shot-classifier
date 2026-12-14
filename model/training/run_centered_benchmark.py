"""Classify the 740 frozen centered windows with the released Python/ONNX video pipeline."""

import argparse
from collections import defaultdict
import json
import platform
import sys
from time import perf_counter

import cv2
import numpy as np

from tennis_shot_classifier._inference.features import FPS, RASTER
from tennis_shot_classifier._inference.video import GRID_FRAMES, GRID_SIZE, FrameSample, score_video
from model.stroke_gru import FRAMES
from tennis_shot_classifier._inference.release import MANIFEST, verify_assets
from model.training.locked_benchmark import (
    BENCHMARK_SHA256, DATASETS_DIR, centered_windows, load_benchmark, score_centered,
    unverified_media, verify_media,
)


def sample_indices(center, fps, count):
    """The manifest's 60-sample grid: floor(sample_time * native_fps + 0.5), clamped to the recording."""
    times = (center + (i - FRAMES // 2) / FPS for i in range(FRAMES))
    return [min(count - 1, max(0, int(np.floor(t * fps + .5)))) for t in times]


def group_end(indices, count):
    """Last source frame read by the window's GridTrackNet groups."""
    first = indices[0]
    return min(count - 1, first + -(-(indices[-1] - first + 1) // GRID_FRAMES) * GRID_FRAMES - 1)


def window_samples(indices, frames, count):
    """Mirror `sampled_frames`, with GridTrackNet groups starting at the window's first sampled frame.

    Training aligned each centered window the same way. Groups use the real following frames,
    and repeat the recording's final frame past its end.
    """
    first, small, samples = indices[0], {}, []
    for target in indices:
        if samples and samples[-1].source_index == target:
            samples[-1].repetitions += 1
            continue
        start = first + (target - first) // GRID_FRAMES * GRID_FRAMES
        members = [min(count - 1, k) for k in range(start, start + GRID_FRAMES)]
        for k in members:
            if k not in small:
                small[k] = cv2.resize(frames[k], GRID_SIZE, interpolation=cv2.INTER_LINEAR)
        samples.append(FrameSample(target, frames[target], (), 1, (start, tuple(small[k] for k in members))))
    return samples


def run_source(source, rows, classifier, trackers):
    path = DATASETS_DIR / source["media"]["path"]
    verify_media(path, source["media"]["sha256"])
    capture = cv2.VideoCapture(str(path))
    fps, count = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    rows = sorted(rows, key=lambda row: float(row["window_center_seconds"]))
    plans = [sample_indices(float(row["window_center_seconds"]), fps, count) for row in rows]
    # Each window keeps every native frame its GridTrackNet groups read.
    needed = [set(range(plan[0], group_end(plan, count) + 1)) for plan in plans]
    last_use = defaultdict(int)
    for w, keep in enumerate(needed):
        for k in keep:
            last_use[k] = w
    frames, decoded, predictions, windows_seconds = {}, -1, {}, 0.0
    try:
        for w, (row, plan) in enumerate(zip(rows, plans)):
            while decoded < max(needed[w]):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Video decoding stopped at frame {decoded + 1} of {path}")
                decoded += 1
                if decoded in last_use and last_use[decoded] >= w:
                    frames[decoded] = frame if frame.shape[:2][::-1] == RASTER else cv2.resize(frame, RASTER)
            before = perf_counter()
            # Tracking state resets for each window because score_video starts fresh.
            _, scores = score_video(classifier, trackers, window_samples(plan, frames, count))
            windows_seconds += perf_counter() - before
            predictions[row["clip_id"]] = (
                classifier.classes[int(scores.mean(axis=0).argmax())] if len(scores) else "tracking_failure")
            for k in [k for k in frames if last_use[k] <= w]:
                del frames[k]
            print(f"  {w + 1}/{len(rows)} {row['clip_id']} {predictions[row['clip_id']]}", file=sys.stderr, flush=True)
    finally:
        capture.release()
    return predictions, {"fps": fps, "frames": count, "manifest_fps": source.get("native_fps"),
                         "windows": len(rows), "elapsed_seconds": windows_seconds}


def run(only=None):
    import onnxruntime as ort
    from tennis_shot_classifier._inference.onnx_models import ReleasedClassifier, ReleasedTrackers

    benchmark = load_benchmark()
    assets = verify_assets()
    classifier, trackers = ReleasedClassifier(assets), ReleasedTrackers(assets)
    by_source = defaultdict(list)
    for row in centered_windows():
        by_source[row["source_id"]].append(row)
    predictions, sources = {}, {}
    for source_id, rows in by_source.items():
        if only and source_id not in only:
            continue
        print(f"Classifying {source_id} ({len(rows)} windows)…", file=sys.stderr, flush=True)
        result, sources[source_id] = run_source(benchmark["sources"][source_id], rows, classifier, trackers)
        predictions.update(result)
    submission = {
        "benchmark_sha256": BENCHMARK_SHA256, "checkpoint_sha256": MANIFEST["checkpoint_sha256"],
        "predictions": [{"clip_id": k, "prediction": v} for k, v in predictions.items()],
    }
    return {
        "media_verified": not unverified_media, "unverified_media": unverified_media,
        "score": None if only else score_centered(submission),
        "submission": submission, "assets": MANIFEST["assets"],
        "performance": {
            "runtime": "Python ONNX Runtime CPU", "platform": platform.platform(),
            "python": platform.python_version(), "opencv": cv2.__version__, "onnxruntime": ort.__version__,
            "video_backend": "OpenCV default", "sources": sources,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", help="Only these source IDs (no score)")
    args = parser.parse_args()
    print(json.dumps(run(args.source), indent=2, allow_nan=False))

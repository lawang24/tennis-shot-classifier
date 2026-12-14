"""Measure continuous detection with the released Python/ONNX video pipeline."""

import argparse
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from itertools import chain
import json
import platform
import sys
from time import perf_counter

import cv2

from tennis_shot_classifier._inference.events import detect_events
from tennis_shot_classifier._inference.features import FPS
from tennis_shot_classifier._inference.video import sampled_frames, score_video
from tennis_shot_classifier._inference.release import MANIFEST, verify_assets
from model.training.locked_benchmark import DATASETS_DIR, unverified_media, verify_media
from model.training.holdout_isolation import continuous_suites
from model.training.score_holdout_passages import DEFAULT_SUITE, load_passage_index, score_passages, suite_location


def passage_samples(frames, start, stop):
    """Slice the production sample grid, including partial repeated-frame groups."""
    position = 0
    for sample in frames:
        end = position + sample.repetitions
        repeats = min(end, stop) - max(position, start)
        if repeats > 0:
            yield replace(sample, repetitions=repeats)
        if end >= stop:
            return
        position = end
    raise ValueError("Recording ended before the requested passage")


def run_passage(passage, context, classifier, trackers):
    path = DATASETS_DIR.parent / passage["media_path"]
    verify_media(path, passage["media_sha256"])
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    start, end = passage["start"], passage["end"]
    read_start, read_end = start - context, end + context
    if fps <= 0 or not 0 <= read_start < read_end <= count / fps:
        raise ValueError(f"Invalid video duration or passage bounds for {path}")
    with closing(sampled_frames(path, fps, count, read_end, False, fused=True, grid=True)) as frames:
        segment = passage_samples(frames, round(read_start * FPS), round(read_end * FPS))
        # Position at the passage before timing. Each score_video call starts fresh tracking state.
        first = next(segment)
        before = perf_counter()
        times, scores = score_video(classifier, trackers, chain([first], segment))
        centers = [read_start + t for t in times]
        selected = [i for i, t in enumerate(centers) if start <= t < end]
        centers = [centers[i] for i in selected]
        events = detect_events(centers, scores[selected], end, classifier.classes,
                               threshold=MANIFEST["threshold"], min_gap=MANIFEST["minGap"])
        elapsed = perf_counter() - before
    return {
        "media_sha256": passage["media_sha256"],
        "classified_window_centers": centers,
        "events": [{"time": e["time"], "label": e["stroke"], "score": e["score"]} for e in events],
        "elapsed_seconds": elapsed,
        "processed_seconds": read_end - read_start,
    }


def run(suite=DEFAULT_SUITE):
    import onnxruntime as ort
    from tennis_shot_classifier._inference.onnx_models import ReleasedClassifier, ReleasedTrackers

    index = load_passage_index(suite)
    _, digest = suite_location(suite)
    assets = verify_assets()
    before = perf_counter()
    classifier, trackers = ReleasedClassifier(assets), ReleasedTrackers(assets)
    initialization = perf_counter() - before
    settings = {"threshold": MANIFEST["threshold"], "min_gap_seconds": MANIFEST["minGap"], "mirrored": False}
    submission = {
        "benchmark_sha256": digest, "checkpoint_sha256": MANIFEST["checkpoint_sha256"],
        "settings_sha256": sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest(),
        "passages": {},
    }
    for passage in index["passages"]:
        print(f"Measuring {passage['id']}…", file=sys.stderr, flush=True)
        submission["passages"][passage["id"]] = run_passage(
            passage, index["scoring"]["read_context_seconds_each_side"], classifier, trackers)
    report = score_passages(submission, suite)
    timings = {name: {k: p[k] for k in ("elapsed_seconds", "processed_seconds")}
               for name, p in submission["passages"].items()}
    elapsed = sum(p["elapsed_seconds"] for p in timings.values())
    footage = sum(p["processed_seconds"] for p in timings.values())
    return {
        "media_verified": not unverified_media, "unverified_media": unverified_media,
        "score": report, "submission": submission, "settings": settings, "assets": MANIFEST["assets"],
        "performance": {
            "runtime": "Python ONNX Runtime CPU", "platform": platform.platform(),
            "python": platform.python_version(), "opencv": cv2.__version__, "onnxruntime": ort.__version__,
            "session_initialization_seconds": initialization, "passages": timings,
            "processed_seconds": footage, "elapsed_seconds": elapsed, "realtime_multiple": footage / elapsed,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["original", *continuous_suites()], default=DEFAULT_SUITE,
                        help="Benchmark suite (default: %(default)s)")
    args = parser.parse_args()
    print(json.dumps(run(args.suite), indent=2, allow_nan=False))

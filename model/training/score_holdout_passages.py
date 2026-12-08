"""Score decoded strokes and valid classified-window centers on reviewed continuous tennis footage."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from model.training.holdout_isolation import continuous_suites
from model.training.locked_benchmark import BENCHMARK_DIR, BENCHMARK_SHA256, DATASETS_DIR, verify_file


PASSAGE_DIR = DATASETS_DIR / "continuous_benchmarks"
DEFAULT_SUITE = "usta-night-2025"
ORIGINAL_PASSAGE_SHA256 = "77596397f654ea017dd512d9cdd4311821afe5ff5206459072d59e07cee67377"
STROKES = ("forehand", "backhand", "serve")


def match_events(references, predictions, tolerance):
    """Maximize chronological matches, then minimize total timing error without using class."""
    empty = (0, 0.0, ())
    later = [empty] * (len(predictions) + 1)
    for i in reversed(range(len(references))):
        row = later.copy()
        for j in reversed(range(len(predictions))):
            # Match the historical scorer's tie order: skip reference, skip prediction, pair.
            options = [later[j], row[j + 1]]
            delta = abs(references[i]["time"] - predictions[j]["time"])
            if delta <= tolerance:
                count, cost, pairs = later[j + 1]
                options.append((count + 1, cost - delta, ((i, j),) + pairs))
            row[j] = max(options, key=lambda option: option[:2])
        later = row
    return dict(later[0][2])


def suite_location(suite):
    if suite == "original":
        return BENCHMARK_DIR / "passages", ORIGINAL_PASSAGE_SHA256
    entry = continuous_suites()[suite]
    return PASSAGE_DIR / entry["directory"], entry["index_sha256"]


def load_passage_index(suite=DEFAULT_SUITE):
    folder, digest = suite_location(suite)
    path = folder / "index.json"
    verify_file(path, digest)
    return json.loads(path.read_bytes())


def score_passages(payload, suite=DEFAULT_SUITE):
    folder, digest = suite_location(suite)
    index = load_passage_index(suite)
    # Earlier submissions cite the original joint manifest for these same two reviews.
    accepted = {digest, BENCHMARK_SHA256} if suite == "original" else {digest}
    if payload["benchmark_sha256"] not in accepted:
        raise ValueError("Predictions cite a different benchmark")
    for key in ("checkpoint_sha256", "settings_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", payload[key]):
            raise ValueError(f"Expected SHA-256 for {key}")
    submitted = payload["passages"]
    if set(submitted) != {p["id"] for p in index["passages"]}:
        raise ValueError("Predictions must cover exactly the locked passages")

    counts = Counter()
    per_class = {label: Counter() for label in STROKES}
    reviewed_seconds = 0
    ledgers = {}
    for passage in index["passages"]:
        name = passage["id"]
        run = submitted[name]
        if run["media_sha256"] != passage["media_sha256"]:
            raise ValueError(f"Recording hash mismatch for {name}")
        review_path = folder / passage["review_file"]
        verify_file(review_path, passage["review_sha256"])
        review = json.loads(review_path.read_bytes())
        centers, events = run["classified_window_centers"], run["events"]
        if not isinstance(centers, list) or not isinstance(events, list):
            raise ValueError(f"Expected lists of window centers and events for {name}")
        for time in [*centers, *(event["time"] for event in events)]:
            if type(time) not in (float, int) or not passage["start"] <= time < passage["end"]:
                raise ValueError(f"Invalid source timestamp for {name}: {time!r}")
        if any(event["label"] not in STROKES for event in events):
            raise ValueError(f"Unknown stroke label for {name}")

        events = sorted(events, key=lambda event: event["time"])
        references = sorted(review["events"], key=lambda event: event["time"])
        pairs = match_events(references, events, index["scoring"]["match_tolerance_seconds"])
        matched = set(pairs.values())
        ledger = []
        for i, reference in enumerate(references):
            label = reference["label"]
            prediction = events[pairs[i]] if i in pairs else None
            if prediction is None:
                tracking_tolerance = index["scoring"]["tracking_tolerance_seconds"]
                tracked = any(abs(t - reference["time"]) <= tracking_tolerance for t in centers)
                outcome = "miss_with_tracking" if tracked else "miss_without_tracking"
            else:
                outcome = "correct" if prediction["label"] == label else "wrong_class"
            per_class[label][outcome] += 1
            counts[outcome] += 1
            ledger.append({
                "reference_time": reference["time"], "reference_label": label,
                "prediction": prediction, "outcome": outcome,
            })

        uncertain = sorted((row["start"], row["end"]) for row in review["uncertain"])
        reviewed_seconds += passage["end"] - passage["start"]
        covered_end = passage["start"]
        for lo, hi in uncertain:
            reviewed_seconds -= max(0, hi - max(lo, covered_end))
            covered_end = max(covered_end, hi)
        for i, event in enumerate(events):
            if i not in matched:
                masked = any(lo <= event["time"] <= hi for lo, hi in uncertain)
                outcome = "unscored_uncertain" if masked else "extra_event"
                counts[outcome] += 1
                ledger.append({"reference_time": None, "reference_label": None, "prediction": event, "outcome": outcome})
        ledgers[name] = ledger

    false_calls = counts["wrong_class"] + counts["extra_event"]
    hits = counts["correct"]
    misses = counts["miss_with_tracking"] + counts["miss_without_tracking"] + counts["wrong_class"]
    return {
        "benchmark_sha256": payload["benchmark_sha256"],
        "passage_index_sha256": digest,
        "true_positives": hits, "false_positives": false_calls, "false_negatives": misses,
        "precision": hits / (hits + false_calls) if hits + false_calls else None,
        "recall": hits / (hits + misses) if hits + misses else None,
        "checkpoint_sha256": payload["checkpoint_sha256"],
        "settings_sha256": payload["settings_sha256"],
        "reviewed_seconds": round(reviewed_seconds, 6),
        "per_class": {
            label: {"support": sum(c.values()), "correct": c["correct"], "missed": sum(c.values()) - c["correct"],
                    "miss_without_tracking": c["miss_without_tracking"],
                    "recall": c["correct"] / sum(c.values()) if sum(c.values()) else None}
            for label, c in per_class.items()
        },
        "tracking_failures": counts["miss_without_tracking"],
        "false_calls": false_calls,
        "false_calls_per_reviewed_minute": false_calls * 60 / reviewed_seconds,
        "unscored_uncertain": counts["unscored_uncertain"],
        "passages": ledgers,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--suite", choices=["original", *continuous_suites()], default=DEFAULT_SUITE,
                        help="Benchmark suite (default: %(default)s)")
    args = parser.parse_args()
    try:
        report = score_passages(json.loads(args.predictions.read_bytes()), args.suite)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"Passage scoring failed: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

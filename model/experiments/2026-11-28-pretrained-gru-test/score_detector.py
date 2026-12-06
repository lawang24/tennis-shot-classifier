"""Replay the released event decoder on the held-out test's saved window scores."""
from hashlib import sha256
import json
from collections import Counter
from pathlib import Path

import numpy as np

from demo.events.events import decode_scores

# Fixed conventions of the archived detector that produced the saved scores.
CLASSES = ("backhand", "forehand", "neutral", "serve")
FPS = WINDOW = 30

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "outputs/runs/pretrained-gru-v2-test-20261128"
THRESHOLD = 0.98
CLIP_FRAMES = 60


def score_clip(row):
    starts = row["starts"]
    scores = np.array(row["scores"], dtype=float)
    if not starts and scores.size == 0:
        scores = scores.reshape(0, len(CLASSES))
    if (scores.shape != (len(starts), len(CLASSES)) or starts != sorted(set(starts))
            or any(start < 0 or start + WINDOW > CLIP_FRAMES for start in starts)):
        raise ValueError(f"Invalid saved windows for {row['clip']}")

    # Clip-relative times on the same 30 Hz sampling grid as the video detector.
    centers = (np.array(starts) + (WINDOW - 1) / 2) / FPS
    events = decode_scores(centers, scores, CLIP_FRAMES / FPS, threshold=THRESHOLD)
    prediction = "no_detection" if starts else "untracked"
    first_crossing = prediction
    if events:
        # All possible window centers are within one second of one another.
        event, = events
        prediction = "serve" if event["stroke"] == "unknown" else event["stroke"]
        for probabilities in scores:
            label = int(probabilities.argmax())
            if CLASSES[label] != "neutral" and probabilities[label] > THRESHOLD:
                first_crossing = CLASSES[label]
                break
    return {
        "clip": row["clip"], "source_id": row["source_id"], "origin": row["origin"],
        "label": row["label"], "classified_windows": len(starts), "events": events,
        "prediction": prediction, "first_crossing": first_crossing,
    }


def summarize(rows, classes):
    pairs = Counter((row["label"], row["prediction"]) for row in rows)
    per_class = {}
    for label in classes:
        tp = pairs[label, label]
        fp = sum(n for (actual, predicted), n in pairs.items() if predicted == label and actual != label)
        fn = sum(n for (actual, predicted), n in pairs.items() if actual == label and predicted != label)
        per_class[label] = {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / max(1, 2 * tp + fp + fn)}
    correct = sum(c["tp"] for c in per_class.values())
    return {
        "total": len(rows), "correct": correct, "accuracy": correct / len(rows),
        "wrong_stroke": sum(c["fp"] for c in per_class.values()),
        "no_detection": sum(row["prediction"] == "no_detection" for row in rows),
        "untracked": sum(row["prediction"] == "untracked" for row in rows),
        "macro_f1": sum(c["f1"] for c in per_class.values()) / len(classes), "classes": per_class,
        "first_crossing_correct": sum(row["first_crossing"] == row["label"] for row in rows),
    }


def main():
    manifest_path = ROOT / "outputs/dataset-layout-history/before-match-folders/datasets/stroke-classifier-v2/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    scores_path = RUN / "predictions.json"
    saved = json.loads(scores_path.read_text())
    if sha256(manifest_path.read_bytes()).hexdigest() != saved["manifest_sha256"] or tuple(saved["score_order"]) != CLASSES:
        raise ValueError("Saved scores do not match the held-out manifest or decoder class order")
    expected = manifest["splits"]["test"]["events"]
    clips = []
    for event, row in zip(expected, saved["events"], strict=True):
        clip = f"{event['source_id']}-{event['annotation_index']:04d}"
        if clip != row["clip"] or any(row[k] != v for k, v in event.items()):
            raise ValueError(f"Mismatched test event {clip}")
        clips.append(score_clip(row))
    groups = {"all": clips}
    for row in clips:
        for key in ("origin", "source_id"):
            groups.setdefault(row[key], []).append(row)
    summary = {name: summarize(rows, manifest["classes"]) for name, rows in groups.items()}
    report = {
        "manifest_sha256": saved["manifest_sha256"], "saved_scores_sha256": sha256(scores_path.read_bytes()).hexdigest(),
        "threshold": THRESHOLD, "score_order": CLASSES, "summary": summary, "clips": clips,
    }
    (RUN / "detector-peak-98.json").write_text(json.dumps(report, indent=2) + "\n")
    for name in ("human", "ai", "all"):
        print(name, json.dumps(summary[name]))


if __name__ == "__main__":
    main()

"""Turn timestamped class probabilities into playback events."""
import math

import numpy as np

from model.tennis_rnn.classifier import CLASSES, FPS

DEFAULT_THRESHOLD = .98
DEFAULT_MIN_GAP = 2.0


def detect_events(times, scores, duration, classes, *, threshold, min_gap, before=1.2, after=.9, fps=30):
    """One peak per confident class run, followed by cross-class suppression."""
    if not 0 < threshold <= 1 or not math.isfinite(min_gap) or min_gap <= 0:
        raise ValueError("Invalid threshold or minimum gap")
    times, scores = np.asarray(times), np.asarray(scores)
    if scores.shape != (len(times), len(classes)) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite probability per output class")
    candidates, run = [], []
    def finish():
        if run:
            candidates.append(max(run, key=lambda p: p[2]))
            run.clear()
    for t, probabilities in zip(times, scores):
        winner = int(np.argmax(probabilities))
        label = classes[winner]
        confidence = float(probabilities[winner])
        if label in ("neutral", "no_shot") or confidence <= threshold:
            finish()
            continue
        if run and (label != run[-1][1] or t - run[-1][0] > 1.5/fps):
            finish()
        run.append((float(t), label, confidence))
    finish()
    selected = []
    for candidate in sorted(candidates, key=lambda p: p[2], reverse=True):
        if all(abs(candidate[0] - other[0]) >= min_gap for other in selected):
            selected.append(candidate)
    events = []
    for index, (t, label, score) in enumerate(sorted(selected), 1):
        events.append({"id": index, "time": round(t, 3), "start": round(max(0, t-before), 3),
                       "end": round(min(duration, t+after), 3), "stroke": label,
                       "score": round(score, 4)})
    return events


def decode_scores(times, scores, duration, threshold=DEFAULT_THRESHOLD, min_gap=DEFAULT_MIN_GAP, before=1.2, after=.9):
    """Preserve the released demo's event format and serve display policy."""
    events = detect_events(times, scores, duration, CLASSES, threshold=threshold,
                           min_gap=min_gap, before=before, after=after, fps=FPS)
    for event in events:
        label = event["stroke"]
        event.update(stroke="unknown" if label == "serve" else label, include=label != "serve",
                     reason=f"Tennis RNN: {label}; 30-frame MoveNet sequence")
    return events

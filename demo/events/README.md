# Event detection

The classifier scores every two-second window. Event detection turns that stream of probabilities into the strokes that the CLI prints and the browser lists and counts. Both runtimes use the same algorithm and the same release settings: [events.py](../../tennis_shot_classifier/_inference/events.py) for the Python CLI and evaluation, and [events.js](events.js) for the browser. Given the same scores, both return the same strokes at the same times. Python rounds each event's score to four decimal places.

## Input

The classifier produces one probability per output class for each 60-sample window (two seconds at 30 fps). Windows advance one sample at a time, so a score arrives every 1/30 second. Each score is timestamped at the center of its window in source seconds. A window with no valid pose tracking gets no score, which leaves a gap in the timeline.

## Steps

1. **Find confident runs.** For each window, take the class with the highest probability. The window is confident when that class is a stroke and its probability is above the threshold. A window that `no_shot` wins (or `neutral`, in earlier models), or one that falls at or below the threshold, ends the current run. A run also ends when the winning class changes or when consecutive confident windows are more than 1.5 samples (0.05 s) apart. Because of that last rule, a tracking gap always splits a run.
2. **Pick one peak per run.** Each run contributes one candidate: its highest-probability window, with that window's time, class and score.
3. **Suppress nearby peaks across classes.** Starting with the highest-scoring candidate, keep each candidate that is at least the minimum gap away from every candidate already kept. Suppression ignores class, so a forehand peak can suppress a nearby backhand peak with a lower score.
4. **Build playback events.** Sort the kept candidates by time. Each event gets the peak `time`, plus a playback interval that starts 1.2 s before the peak and ends 0.9 s after it, clipped to the video.

## Settings

| Setting | Release value | Effect |
| --- | --- | --- |
| Threshold | 0.95 | A stroke with no window above this probability is missed. Lowering it finds more strokes and creates more false positives. |
| Minimum gap | 1.5 s | Two peaks closer than this become one event, the one with the higher score. |

The release values are recorded in the [release manifest](../../tennis_shot_classifier/assets/manifest.json) and were chosen on validation recordings. The CLI accepts `--threshold` and `--min-gap` to override them. Research checkpoints, run with `python -m demo.cli`, keep the earlier defaults of 0.98 and 2.0 s. Choose new settings on validation recordings, not on the benchmarks. [Validating inference changes](../../AGENTS.md#optimization-regression-instructions)

## Live counts in the browser

While analysis is still running, the browser updates its stroke counts as scores arrive ([scores.js](../app/scores.js)). Confident windows that are at least the minimum gap apart cannot suppress each other, so counts for earlier groups are final and only the most recent group can still change. When analysis finishes, the counts match the events found over the whole video.

## Tests

[tests/python/test_events.py](../../tests/python/test_events.py) · [tests/browser/events.test.js](../../tests/browser/events.test.js) · [tests/browser/live-scores.test.js](../../tests/browser/live-scores.test.js)

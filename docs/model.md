# Model usage and release

The browser and Python CLI use the December 3 fused Stroke GRU. Each window contains 60 samples of near-player pose, ball and racket observations. Both runtimes load the same four ONNX files and use the class order, score threshold (0.95) and minimum event gap (1.5 seconds) recorded in the [release manifest](../model/stroke_gru/browser-assets/manifest.json). Python decodes video with OpenCV and runs the networks with ONNX Runtime on CPU. Browser decoding and tracking can produce different scores for a video.

In the browser, choose the near player’s racket hand before opening a video. Right-handed uses the tracked features directly. Left-handed reflects the hip-relative horizontal positions of the joints, ball and racket and exchanges the anatomical left/right joint channels before classification. The overlay follows the source footage. Enable **Mirrored video** separately if the recording itself is horizontally flipped.

## Install the Python package

Run `uv sync --locked` in the checkout, or install a wheel built with `uv build --wheel`. The package includes the classifier and trackers. Run `tennis-shot-classifier setup` to verify the bundled files and `tennis-shot-classifier predict VIDEO` to classify footage. Use `setup --model-dir DIR` to install the release files in another directory, then pass `--model-dir DIR` to predict or set `TENNIS_SHOT_CLASSIFIER_MODEL_DIR`. The `tennis-recognition` command also remains available.

To use a research checkpoint, pass both `--checkpoint` and `--trackers` in its PyTorch tracker environment. Decoder settings can be overridden with `--threshold` and `--min-gap`. [Python examples](../README.md#run-from-python)

## Prediction output

| Field | Meaning |
| --- | --- |
| `model`, `runtime` | Model name and inference runtime |
| `checkpoint` | Released checkpoint SHA-256, or the supplied research checkpoint path |
| `classes` | Ordered classifier outputs |
| `duration` | Video duration analyzed, in seconds |
| `classifiedWindows` | Count of complete windows with usable pose tracking |
| `events` | Timestamp-ordered predictions on the source timeline |
| `events[].time` | Center time of the selected peak, in source seconds |
| `events[].stroke` | `forehand`, `backhand`, or `serve` |
| `events[].score` | Classifier probability for the selected stroke |
| `events[].start`, `events[].end` | Playback interval around the stroke |

A winning `no_shot` ends a stroke run. It produces no event. [Event detection](../demo/events/events.py) · [Historical Antoine baseline](../model/experiments/DECISIONS.md)

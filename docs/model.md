# Model usage and release

The live browser demo runs the December 3 fused Stroke GRU using 60 frames of near-player pose, ball and racket observations per window. Its four outputs are forehand, backhand, serve and no shot. The [export manifest](../model/stroke_gru/browser-assets/manifest.json) identifies the source checkpoint, its three trackers and the validation-selected event settings.

## Python CLI baseline

**Tennis RNN v1** (`tennis-rnn-v1`) consumes 30-frame MoveNet pose windows and returns
class probabilities. The [model specification](../model/tennis_rnn/spec.json) defines
the input and output order. The [asset manifest](../model/tennis_rnn/assets.py)
pins the published baseline weights.
The Python runtime uses OpenCV and TensorFlow. Its video decoding and resize
implementation can produce different pixels and scores from the browser runtime.

## Install the Python package

Run `uv sync --locked` for an editable installation in the checkout. For an
installable artifact, run `uv build --wheel`, install the resulting wheel, and
then run `tennis-shot-classifier setup` and `tennis-shot-classifier predict VIDEO`.

Downloaded models go to `benchmarks/tennis-rnn/` in this checkout, or
`~/.cache/tennis-shot-classifier/tennis-rnn-v1/` for an installed wheel. Use
`--model-dir`, the Python `model_dir` argument, or the
`TENNIS_SHOT_CLASSIFIER_MODEL_DIR` environment variable to point to a verified copy.
Existing installs can still use the `tennis-recognition` command, the
`TENNIS_RECOGNITION_MODEL_DIR` variable, and previously cached weights.
For an existing checkout with a `models/` cache, rename it to `benchmarks/` before running setup to reuse the downloaded files.
The browser build prepares its pinned assets independently under
`demo/public/runtime/`.

## Prediction output

The table describes the pretrained Tennis RNN CLI output. With a trained stroke GRU checkpoint, the Python CLI also reports its class order and checkpoint path. A detected serve from that pipeline carries the label `serve`. Both pipelines report source time in seconds.

| Field | Meaning |
| --- | --- |
| `model`, `runtime` | Model release and inference implementation |
| `duration` | Video duration analyzed, in seconds |
| `classifiedWindows` | Count of windows with sufficient tracked pose frames |
| `events` | Timestamp-ordered predictions on the source timeline |
| `events[].time` | Estimated stroke time in source seconds |
| `events[].stroke` | `forehand`, `backhand`, or `unknown` for a serve-like event |
| `events[].score` | Classifier score |
| `events[].start`, `events[].end` | Baseline context interval around the prediction |

The legacy Tennis RNN browser API also supports optional window scores and frame traces. The
[optimization guide](optimization-regression.md) defines how to use them to
verify equivalent inference changes.

## Provenance

The Tennis RNN baseline checkpoint comes from Antoine Keller's tennis shot recognition project
at revision `6fdfd938f8d6893e2c926eb12fcc7f9bfc3e792f`. MoveNet is supplied by
Google. Setup downloads and verifies both weight files.
[Pinned GRU checkpoint](https://github.com/antoinekeller/tennis_shot_recognition/blob/6fdfd938f8d6893e2c926eb12fcc7f9bfc3e792f/tennis_rnn.h5) ·
[Model selection and implementation details](../model/experiments/DECISIONS.md#model-provenance-and-implementation-details)

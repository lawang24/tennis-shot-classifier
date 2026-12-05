# Tennis Shot Classifier

Extract your tennis shots from raw footage using this ML model.

Analyze court-level tennis footage locally in your browser or with the Python CLI. The public browser build lets you review saved shot predictions alongside your video.

## How the repository is split

| Area | What it owns |
| --- | --- |
| [`model/`](model/) | The stroke classifiers. Give a classifier one window of features and it returns class probabilities. This area also contains the [training and held-out evaluation workflow](model/training/README.md) and [experiment reports](model/experiments/README.md). |
| [`demo/`](demo/) | Everything between a video file and a playable shot list. It decodes frames, runs the trackers required by the selected model, prepares feature windows, attaches source timestamps to predictions, and displays the results. It owns the probability threshold, peak selection, and minimum time between events. [Features](demo/features/) · [Event detection](demo/events/) · [Browser viewer](demo/app/) · [Video pipeline](demo/pipeline/) · [Python CLI](demo/cli.py) |

## Model inputs and outputs

One inference call scores one window sampled at 30 Hz. Each row below specifies the probabilities available to the caller. The trained checkpoints record their own class order.

| Model | Input for one prediction | Output classes |
| --- | --- | --- |
| Pretrained Tennis RNN | 30 frames × 26 values. Each frame contains crop-local `(y, x)` for the nose and 12 shoulder-to-ankle MoveNet joints. | `backhand`, `forehand`, `neutral`, `serve` |
| Stroke GRU, joints only (v2/v3) | 60 frames × 75 values. Each frame contains 17 joints × 4 channels (normalized x, y, confidence, valid). The last seven channels are zero. | `forehand`, `backhand`, `serve` |
| Stroke GRU, joints + ball + racket (v2/v3) | The same 68 joint channels plus ball x, y, and detection flag, and racket x, y, detection flag, and optical-flow flag. | `forehand`, `backhand`, `serve` |
| Stroke GRU no-shot pilot, joints only | Same 60 × 75 joints-only input, with the seven object channels zeroed. | `forehand`, `backhand`, `serve`, `no_shot` |
| Stroke GRU no-shot pilot, joints + ball + racket | Same 60 × 75 joint, ball, and racket input. | `forehand`, `backhand`, `serve`, `no_shot` |

The **v4 stroke-only view** selects the forehands, backhands and serves from the **current four-class dataset**. The **Stroke GRU no-shot pilot** is an earlier experiment trained on v3 strokes plus reviewed background windows. [Dataset manifests](model/training/README.md) · [Pilot results](model/experiments/2026-11-30-no-shot-pilot/README.md)

The GRU features are centered at the hips and scaled by visible torso length. Missing measurements use zero coordinates and a cleared validity or tracking flag. The demo reads the checkpoint's `fused` flag to decide whether to run the ball and racket trackers. [Tennis RNN specification](model/tennis_rnn/spec.json) · [Stroke GRU specification](model/stroke_gru/spec.json)

To score a prepared GRU window directly in the training environment:

```python
import numpy as np
from model.stroke_gru.classifier import Checkpoint

classifier = Checkpoint("outputs/runs/no-shot-pilot-20261130/candidate/gru/joints.pt")
with np.load("path/to/exported-window.npz") as features:
    window = np.column_stack((features["joints"], features["objects"]))
print(classifier.predict_window(window))  # {class name: probability}
```

## Run the browser demo

From the repository root, install Node.js dependencies and have Python 3.10–3.12 and uv available for model setup.

```sh
npm ci
npm run dev
```

Open the printed local URL, choose a video, and select **Analyze video**. The browser runs the pretrained Tennis RNN. Its playback policy displays forehands and backhands. The underlying classifier also scores neutral and serve on every valid window.

## Build the public viewer

```sh
npm ci
npm run build
npm run preview
```

Publish the contents of `dist/`. The build requires only Node.js dependencies and excludes the model weights and local inference runtime. To review shots, choose a video and load its predictions JSON through **View saved CLI predictions**.

## Run from Python

```sh
uv sync --locked
uv run tennis-shot-classifier setup
uv run tennis-shot-classifier predict /path/to/match.mp4 > predictions.json
```

Setup downloads and verifies the pinned weights. Prediction prints JSON with the analyzed duration, model, number of classified windows, and timestamped events. A zero window count means tracking yielded too little input to classify. Use `--handedness left` for the baseline's left-handed feature transform or `--mirrored` for horizontally flipped footage. The released baseline reports a serve-like event as `unknown`. [Output fields](docs/model.md)

```python
from demo.pipeline import recognize_video

result = recognize_video("match.mp4")
for event in result["events"]:
    print(event["time"], event["stroke"], event["score"])
```

To run a trained GRU, use the Python environment containing its PyTorch and YOLO tracker dependencies. Pass the checkpoint and the matching tracker directory from the training run. For example, from a checkout with the Stroke GRU no-shot pilot artifacts:

```sh
/path/to/tracker-env/bin/python -m demo.cli predict match.mp4 \
  --checkpoint outputs/runs/no-shot-pilot-20261130/candidate/gru/joints_ball_racket.pt \
  --trackers outputs/runs/stroke-gru-v3-20261129/snapshot/trackers \
  --threshold 0.95 --min-gap 2 > predictions.json
```

Choose `joints.pt` to run the pose tracker alone. To review either checkpoint in the browser, choose the same video and open `predictions.json` under **View saved CLI predictions**. A winning `neutral` or `no_shot` ends a stroke run. For the three-class models, every scored window assigns all its probability to stroke classes. The threshold and minimum gap determine which peaks become events. [Stroke GRU no-shot pilot and evaluated settings](model/experiments/2026-11-30-no-shot-pilot/README.md)

## Data and development

The local [trained-models/](trained-models/) folder holds the GRU checkpoints grouped by training run and Antoine Keller’s pretrained Tennis RNN in `antoine-tennis-rnn/`. Each original run in `outputs/runs/` keeps its checkpoints, features, and results. Downloaded baseline weights live in `benchmarks/tennis-rnn/`, active recordings and AI labels live in `datasets/`, and the retired human collections live in the sibling review archive. [Storage and recovery](docs/local-data.md)

From a fresh checkout, run `uv sync --locked`, `npm ci`, and `npm run setup` before `npm run test:all`. The tests use the exported model weights. Use Sol for [source labeling](docs/data-collection.md) and held-out windows and continuous passages for [classifier evaluation](model/training/README.md#training-runs). [Development](docs/development.md)

## License

The project's original source code is available under the [MIT License](LICENSE). Third-party dependencies and model weights are subject to their respective owners' terms.

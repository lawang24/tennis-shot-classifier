# Model

The Stroke GRU classifies two-second windows of the near player's tracked motion as `forehand`, `backhand`, `serve` or `no_shot`. An event detector turns those window scores into timestamped strokes. The released model is the **December 6 GridTrackNet Stroke GRU**. It correctly classifies 707 of 740 held-out stroke windows. On a five-minute stretch of continuous match play it finds 11 of 14 strokes and makes 13 false calls. [Performance](PERFORMANCE.md)

The Python CLI and the [browser demo](../demo/README.md) run the same released files. This guide covers how a video becomes strokes, how the model was built, and how to run it from Python.

## How a video becomes strokes

Training, the Python CLI and the browser all use this pipeline. Training runs steps 1–3 around labeled moments; inference runs all five on a whole video.

1. **Sample.** Read the video at 30 samples per second. Lower frame rates repeat frames.
2. **Track.** YOLO26s pose finds the near player's 17 joints. GridTrackNet locates the ball from groups of five frames. YOLO26n segmentation finds the racket near the player, and optical flow fills short racket gaps. [Python trackers](../tennis_shot_classifier/_inference/onnx_models.py) · [Near-player and racket selection](../tennis_shot_classifier/_inference/features.py)
3. **Pack a window.** Sixty consecutive samples (two seconds) become a 60 × 75 array. Joint coordinates are centered on the hips and scaled by the visible torso length. [Window spec](../tennis_shot_classifier/_inference/spec.json) · [Feature packer](../tennis_shot_classifier/_inference/window.py)

   | Channels | Values |
   | --- | --- |
   | 68 joint channels | x, y, confidence and a validity flag for each of 17 COCO joints |
   | 7 object channels | Ball x, y and detected flag; racket x, y, detected flag and an optical-flow flag |

4. **Classify.** A single-layer GRU with 32 hidden units returns one probability per class. The *fused* model reads all 75 channels; the *joints-only* variant zeros the 7 object channels. The release is a fused four-class model. Each score is timestamped at its window's center; windows with no pose tracking get no score. [Classifier](stroke_gru/classifier.py)
5. **Detect strokes.** Keep the highest-scoring window in each run of confident predictions above 0.95, and merge peaks less than 1.5 s apart. A `no_shot` win ends a run. [Event detection](../demo/events/README.md)

## Building the model

### 1. Label the footage

The footage is amateur and professional match and practice video from YouTube. The [downloader](../scripts/download_recordings.py) saves each recording and indexes its SHA-256, URL, duration, frame rate and dimensions.

Labels are drafted by an AI labeler (Sol Medium) that checks the bounce, the hitter and the racket–ball contact in the footage around each candidate. It marks a forehand or backhand only when the near player hits a groundstroke after the bounce, and a serve only for the delivery that starts a point. Volleys, rally overheads and far-player hits are skipped, and inconclusive actions stay unresolved. Reviewed windows with no near-player stroke are marked `no_shot`. Each pass is saved with its AI origin. Model predictions alone never establish a label. [Labeling workflow](../.agents/skills/label-tennis-strokes/SKILL.md)

### 2. Build a dataset version

A *manifest* is a versioned file that pins recordings and label files by hash, selects rows from completed AI passes, and assigns each recording group to the training, validation or test split. Related recordings and alternate uploads share a group, so the same footage never appears in two splits. `load_manifest` resolves a manifest into labeled events. It rejects any group or identical media that crosses splits, or that belongs to a reserved benchmark. Readers that bypass it must call `verify_holdout_isolation`. [Manifest loader](training/build_dataset.py) · [Holdout check](training/holdout_isolation.py)

The datasets are kept locally and are not in this repository. To print the current selection's totals, splits and per-video counts, use the [inventory command](../.agents/skills/tennis-data-inventory/local-data.md#print-the-dataset-inventory). [Local data and selections](../.agents/skills/tennis-data-inventory/local-data.md)

### 3. Extract features

The exporter runs the same trackers and feature packer as inference on 60 samples around each labeled moment. It saves one `.npz` window per label with its sample times, split and class, and resumes from the last completed window when rerun. It expects 1920×1080 footage and needs the local recordings, labels, manifest, and tracker code and weights. [Exporter and trainer](training/stroke_gru_v1/README.md)

### 4. Train

The trainer fits the joints-only and fused variants on the same windows, seed and minibatch order, using class-weighted cross-entropy. Validation recordings select the epoch with the highest macro-F1 (mean F1 across classes), with lower loss breaking ties. A *checkpoint* stores the weights, class order and input variant. Each trainer calls `publish_checkpoint` to copy the finished checkpoint into the Git-ignored `trained-models/` folder. The decoder settings (threshold and minimum gap) are also chosen on validation recordings. [Exporter and trainer](training/stroke_gru_v1/README.md)

Each run records its frozen labels and split manifest, the extractor and feature schema, the sampling and window recipe, the run configuration, the seed and the checkpoint. Related recordings and overlapping footage go in the same split before windows are generated, and uncertain labels and tracking failures stay distinct from confirmed negatives. Generated features, checkpoints and logs go under the Git-ignored `outputs/runs/`. The copy in `trained-models/` keeps the same run path, including any selection subdirectories; for a run outside `outputs/runs/`, look in `trained-models/external/<folder>-<path hash>/`. The trainer prints the saved path.

### 5. Evaluate

Every generation is scored on the same two fixed benchmarks. Their recording groups, including later cuts and re-encodes, are reserved for evaluation and never used for training or tuning.

- **Frozen windows** measure classification. There are 740 two-second windows centered on labeled moments (307 forehands, 237 backhands, 180 serves and 16 `no_shot`) from seven reserved recordings. A window that can't be tracked counts as a miss.
- **USTA Night** measures detection on uninterrupted play: 35:00–40:00 of a USTA 4.5 singles match, through rallies, ball retrieval and a change of ends. An independent review found 14 near-player strokes in 295.5 reviewed seconds. The score counts misses and false calls per reviewed minute. A wrong-class call counts as both a miss and a false call.

| Model | Frozen windows correct / 740 | USTA Night correct / 14 | USTA Night false calls |
| --- | ---: | ---: | ---: |
| December 6 GridTrackNet GRU (released) | 707 | 11 | 13 |
| December 3 fused GRU with TrackNet | 706 | 10 | 14 |

The [performance page](PERFORMANCE.md) has every generation, errors by class, precision and recall, Python speed, and the steps for adding a result. The benchmark files and their detailed READMEs are local, under the Git-ignored `datasets/window_benchmarks/` and `datasets/continuous_benchmarks/`. Changes meant to leave results unchanged, such as decoding or runtime speedups, follow the [validation procedure for inference changes](../AGENTS.md#optimization-regression-instructions).

### 6. Release

The released files are in [`tennis_shot_classifier/assets/`](../tennis_shot_classifier/assets/): `classifier.onnx`, `pose.onnx`, `grid.onnx` and `racket.onnx`, plus a [manifest](../tennis_shot_classifier/assets/manifest.json). The manifest records the checkpoint and dataset selection hashes, the class order, threshold and minimum gap, and the hashes of every tracker and ONNX file. `tennis-shot-classifier setup` and the browser's `npm run setup` both verify the files against it.

For the current release, `grid.onnx` was copied unchanged from the [GridTrackNet experiment](experiments/2026-12-06-gridtracknet-retrain.md). `classifier.onnx` is the December 3 graph with the December 6 weights written in by [`reweight_classifier.py`](stroke_gru/reweight_classifier.py), which needs no PyTorch; its docstring has the exact command. The pose and racket graphs came from [`export_browser.py`](stroke_gru/export_browser.py), run in the tracker environment with ONNX installed. That exporter still targets the December 3 release. It also rewrites `classifier.onnx` and `manifest.json` and writes an unused `ball.onnx`, so restore those from Git after running it.

## Run the model on a video

Install the package with `uv sync --locked`, or install a wheel built with `uv build --wheel`. The package includes the classifier and trackers.

```sh
uv run tennis-shot-classifier setup
uv run tennis-shot-classifier predict match.mp4 > predictions.json
```

`setup` verifies the bundled files. Use `setup --model-dir DIR` to install them elsewhere, then pass `--model-dir DIR` to `predict` or set `TENNIS_SHOT_CLASSIFIER_MODEL_DIR`. `predict` takes `--mirrored` for horizontally flipped footage and `--limit N` to analyze only the first N seconds. `--save FILE` also writes the tracking and probabilities, which `Analysis.load` reads. The Python CLI has no racket-hand option; the browser demo does. The older `tennis-recognition` command still works. [Python API](../README.md#use-it-in-your-project)

To run a research checkpoint, use `python -m demo.cli predict` from a clone with both `--checkpoint` and `--trackers`, in the Python environment that has its PyTorch and YOLO tracker dependencies. Research checkpoints default to a 0.98 threshold and a 2.0 s gap. `--threshold` and `--min-gap` override the decoder settings for any model.

| Field | Meaning |
| --- | --- |
| `source` | File name of the analyzed video |
| `model`, `runtime` | Model name and inference runtime |
| `checkpoint` | Released checkpoint SHA-256, or the supplied research checkpoint path |
| `classes` | Ordered classifier outputs |
| `duration` | Video duration analyzed, in seconds |
| `classifiedWindows` | Number of windows with pose tracking that received a score |
| `events` | Detected strokes in time order |
| `events[].time` | Center time of the selected peak window, in source seconds |
| `events[].stroke` | `forehand`, `backhand` or `serve` |
| `events[].score` | Classifier probability for that stroke |
| `events[].start`, `events[].end` | Playback interval around the stroke |

Python decodes video with OpenCV and runs the networks with ONNX Runtime on CPU, while the browser uses WebCodecs and ONNX Runtime Web. Their window probabilities for a video can differ slightly. [Differences from the browser](../demo/README.md#differences-from-the-python-cli)

## Where things are

| Path | Contents |
| --- | --- |
| [`stroke_gru/`](stroke_gru/) | Research checkpoint loader and export tools |
| [`training/`](training/) | Dataset manifests and inventory, feature export, trainers, benchmark runners and scorers |
| [`PERFORMANCE.md`](PERFORMANCE.md) | Accuracy, precision, recall and Python speed for each generation |
| [`experiments/`](experiments/README.md) | The active candidate's or latest release's experiment note |
| [`../tennis_shot_classifier/`](../tennis_shot_classifier/) | The installable package: public API, CLI, released ONNX files, and the tracking, window packing and event detection shared by training and inference |

Further reading: [labeling workflow](../.agents/skills/label-tennis-strokes/SKILL.md) · [local data, selections and recovery](../.agents/skills/tennis-data-inventory/local-data.md) · [validating inference changes](../AGENTS.md#optimization-regression-instructions)

Raw run evidence is kept under the Git-ignored `outputs/runs/`, and datasets under the Git-ignored `datasets/`.

# Stroke recognition models

| Classifier | Input for one window | Output probabilities |
| --- | --- | --- |
| [Tennis RNN](tennis_rnn/spec.json) | 30 frames × 26 values. Crop-local `(y, x)` coordinates for 13 MoveNet joints. | `backhand`, `forehand`, `neutral`, `serve` |
| [Stroke GRU](stroke_gru/spec.json) | 60 frames × 75 values. Each of 17 joints supplies normalized x, y, confidence and a validity flag. The fused model uses seven more channels for ball and racket coordinates and tracking flags. The joints-only model zeros those channels. | `forehand`, `backhand`, `serve`. The [Stroke GRU no-shot pilot](experiments/2026-11-30-no-shot-pilot/README.md) adds `no_shot`. |

The browser worker timestamps each window at its midpoint. The event decoder keeps the peak of each same-stroke run above 98% and suppresses peaks less than two seconds apart. Playback lists forehands and backhands. The decoder marks serve peaks `unknown`. [Browser worker](../demo/pipeline/tennis.worker.js) · [Event decoder](../demo/events/events.js)

## Walk through one forehand

1. **Mark the shot.** Check the source video for the near player hitting a forehand after the bounce. Record the class and source time. In the Rublev–Fritz Madrid 2024 AI draft (`labels.json`), row 3 (zero-based) marks `forehand` at 8.875 seconds, an approximate anchor. Sol saves each reviewed pass in the match’s annotation directory. [Labeling guide](../docs/data-collection.md#stroke-definitions)
2. **Select the row and split.** A *manifest* is a versioned file identifying recordings, label files, selected rows and recording splits. The local `datasets/dataset-manifests/archive-expanded-strokes-v3/expanded-manifest.json` pins the video and draft by hash and retains row 3. The whole `madrid-2024` recording group is assigned to training. `load_manifest` rejects groups or identical media that cross splits and returns this shot in `splits["train"]["events"]`. [Manifest loader](training/build_dataset.py)
3. **Export one window.** Using the event and original footage, the exporter samples 60 steps around 8.875 seconds. It tracks joints, ball and racket, then centers coordinates on the hips and scales by visible torso length. It writes the arrays, sample times, split and label to `windows/rublev-fritz-madrid-2024-0003.npz`. [Exporter](training/stroke_gru_v1/export.py) · [Feature packer](../demo/features/gru_window.py)
4. **Fit and validate.** The trainer joins the window’s arrays and uses the manifest’s class index for `forehand` as its target in class-weighted cross-entropy. Training windows update the weights. Validation windows select the epoch with the highest macro-F1 (mean F1 across classes), breaking ties by lower loss. A *checkpoint* is a file containing the selected weights, class order and input variant. The trainer writes `gru/joints.pt`, `gru/joints_ball_racket.pt` and validation metrics in `gru/results.json`. [Trainer](training/stroke_gru_v1/train.py)
5. **Test on unseen recordings.** The v3 evaluator loads both checkpoints and asks how often the top class matches the annotation on a known shot window from a held-out recording. It writes per-clip predictions, accuracy, macro-F1 and confusion matrices to `held-out/results.json`. [Held-out report](experiments/2026-11-29-stroke-gru-v3/README.md#held-out-test) · [Evaluator in the local run](../outputs/runs/stroke-gru-v3-20261129/held-out/evaluate.py)
6. **Find shots in a new video.** Give the Python CLI a video, `--checkpoint` and matching `--trackers`. The pipeline scores sliding windows with the saved weights. The Python event decoder takes those probabilities and window times and returns timestamped shots with class and score in the CLI’s JSON output. [CLI](../demo/cli.py) · [Video pipeline](../demo/pipeline/stroke_gru.py) · [Weight loader](stroke_gru/classifier.py) · [Event decoder](../demo/events/events.py)

## Directory map

| Open | When you want to… |
| --- | --- |
| [`training/`](training/README.md) | Resolve the selected labels, export windows or fit GRU weights. |
| [`tennis_rnn/`](tennis_rnn/) | Find the pinned weight downloads and the classifier that scores MoveNet windows in the demo. |
| [`stroke_gru/`](stroke_gru/) | Inspect the candidate architecture or load saved weights to predict on a prepared window. |
| [`experiments/`](experiments/README.md) | Read or record a dated result. Committed reports summarize runs whose generated windows, weights and predictions live under local `outputs/runs/`. |

## Where do I start?

- **Run the pretrained demo.** From a fresh clone, setup downloads the pinned weights. Supply your own video. [Browser setup](../README.md#run-the-browser-demo)
- **Inspect the training dataset.** Read the selection summary in a fresh clone. To print the per-recording inventory, restore the local manifest and its referenced label files. [Dataset inventory](training/README.md#print-the-dataset-inventory) · [Local data layout](../docs/local-data.md)
- **Train a GRU.** Export needs local footage, labels, the manifest and tracker code and weights. The stock exporter expects 1920×1080 footage. The v3 run used an extractor that resizes smaller sources. Fitting needs PyTorch, the matching manifest and labels, and the completed export. [Export and train](training/stroke_gru_v1/README.md) · [V3 run recipe](experiments/2026-11-29-stroke-gru-v3/README.md)
- **Evaluate results.** Read the reports in a fresh clone. To rescore held-out shots, restore the run’s checkpoints and labeled test windows. Use reviewed continuous test passages to measure missed strokes and false calls. [Held-out evaluation](training/README.md#training-runs)

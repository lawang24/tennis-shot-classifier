# Future stroke labeling

For all new near-player stroke labels, including AI draft passes, mark a forehand or backhand only when the near player hits a groundstroke after the bounce. Mark a serve only for the delivery that starts a point. Check the source footage around the event for the bounce, hitter and contact. Skip volleys, rally overheads, far-player hits and other out-of-scope actions. If the footage is inconclusive, leave the candidate unresolved. In clip review, use `no_shot` for a reviewed window with no near-player stroke. Omit excluded strokes from the labeled set. Model predictions alone cannot establish a label.

Select completed AI labels directly from the saved match pass when building a dataset version. The labeler checks the footage when creating the marks. Keep their AI origin and the recording group’s split.

# Label inventory and training readiness

Before reporting how much labeled data is available or whether it is ready for training, read [the local data reference](.agents/skills/tennis-data-inventory/local-data.md) and inspect the current classifier manifest it identifies. Use the manifest for counts by split and label origin. For the full local inventory, also check the AI label catalog it lists.

Use the [dataset inventory command](.agents/skills/tennis-data-inventory/local-data.md#print-the-dataset-inventory) to print totals, splits, and per-video label counts.

Use explicit units such as selected classifier windows, AI draft marks, or usable pose windows. Multiple AI passes can label the same shots. When local files are unavailable, state which counts you could verify.

# Training checkpoints

Reserve every recording group in the [permanent AI test set](datasets/window_benchmarks/README.md) for evaluation across generations, including alternate passes, cuts and re-encodes. Reserve the recording groups and alternate uploads in the [continuous benchmark registry](model/training/continuous_suites.json) under the same policy. Use the frozen windows and [five-minute USTA Night benchmark](datasets/continuous_benchmarks/README.md) for comparisons. Select checkpoints and decoder settings on validation recordings. New dataset readers that bypass `load_manifest` must call `model.training.holdout_isolation.verify_holdout_isolation(manifest)` before training or tuning.

When adding a trainer or a one-off training run, keep the finished checkpoint in the run directory and call `model.training.checkpoints.publish_checkpoint(run_directory, checkpoint)` to copy it into the repository’s Git-ignored `trained-models/` folder.

# Optimization regression instructions

Before changing video decoding, frame selection, preprocessing, tracking, models or performance, follow this baseline/candidate validation procedure.

Evaluate classifiers on held-out windows and continuous test passages. Record the manifest hash, checkpoint hashes, input footage, runtime and settings for each run. Select thresholds and suppression gaps on validation data before scoring test passages. Report the centered-window confusion matrix and tracking coverage. For continuous video, report missed strokes by class, false calls per reviewed minute and tracking failures. For comparisons across generations, score both models on the same frozen windows and five-minute USTA Night passage.

For equivalent optimizations, which must preserve full inputs and scores (clip accuracy alone is insufficient):

1. Work in an isolated checkout. Record the actual baseline source, including local edits, dependency lock and model weights. Run the baseline and candidate with identical settings and inputs.
2. Compare sampled times, full input tensor hashes, poses, crops, tracking validity, complete score vectors and emitted events. Exercise continuous video so crop and sequence state carry across windows. For decoder work, identify which decoder handled each input and check fallback and cancellation.
3. Measure speed separately after verifying correctness. Use the same machine and runtime, warm up both versions, and alternate their order. Record the tested footage, runtime and limitations.

Preserve immutable frozen datasets, raw human labels and previous run outputs. Do not merge or deploy without explicit user authorization.

# Browser ONNX Runtime pin

The browser demo pins `onnxruntime-web` to the dev build `1.33.0-dev.20261112-74f861c52`. Stable releases through 1.31.1 have a WebGPU `Conv2dMM` bug that misreads inputs with three channels per group, such as the 15-channel GridTrackNet input and the 9-channel input of the earlier TrackNet. TrackNet got almost no ball detections (fix: microsoft/onnxruntime#33432, in GitHub release v1.32.0). Keep the exact pin until a stable `onnxruntime-web` of 1.32.0 or later reaches npm, then move to it and rerun `experiments/browser-profile/tracker-research/layout-root-cause/reproduce.html` and the browser benchmark. Do not use `preferredLayout: 'NCHW'` as a workaround; it slows ball tracking by about 30%. Evidence: `outputs/runs/onnxruntime-web-dev-upgrade-20261207/`.

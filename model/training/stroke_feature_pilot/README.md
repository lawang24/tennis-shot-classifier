# Stroke feature pilot

Run one forehand, one backhand, and one serve from each training recording in
the active [classifier manifest](../../../.agents/skills/tennis-data-inventory/local-data.md#current-classifier-selection). Selection uses a deterministic
spread through each recording. The extractor verifies source and label hashes
before decoding. Validation and test footage stay outside the pilot.

The pilot uses the local `tennis-highlights` environment and weights. The
exporter reuses its YOLO pose pipeline, TrackNet ball detector, and
segmentation-mask and optical-flow helpers for racket tracking. It estimates
the near player from pose-box position, size, and continuity. It uses the
closest sufficiently confident wrist to associate racket candidates. Short
racket gaps can be filled by flow when forward and backward tracks agree with
both observed endpoints. Missing tracks are recorded as null.

Run from the repository root using a new local output folder.

```sh
../tennis-highlights/.venv/bin/python -B \
  model/training/stroke_feature_pilot/extract.py \
  --legacy ../tennis-highlights \
  --output outputs/runs/stroke-feature-pilot-new
.venv/bin/python -B model/training/stroke_feature_pilot/pack.py \
  outputs/runs/stroke-feature-pilot-new
```

- `run.json` records the selected annotation rows, source identities, model
  and extractor hashes, and feature settings.
- Each clip has an MP4 overlay, an annotation-time still, and JSON containing
  the 17 joint coordinates and confidences, ball center, and racket-head
  center and observation status. Coordinates are in source-image pixels.
- Each sample retains both its requested grid time and its decoded frame's
  source timestamp. The 60 steps span offsets from -1.000 to +0.967 seconds
  around the approximate annotation. Native 25 Hz footage reuses its nearest
  source frame where required. TrackNet receives consecutive native input
  frames even when the export samples a subset of them.
- `coverage.csv` counts observations per clip for the whole two seconds and
  the central 19 samples (±0.30 seconds). A usable pose has at least six of
  eight shoulder, elbow, wrist, and hip joints above the 0.3 confidence
  threshold. Coverage measures the presence of estimates. Inspect the overlays
  to verify identities and localization.
- `features.npz` packs both model inputs in the same clip order. The joints
  array has 17 × 4 channels for normalized x/y, confidence, and a validity
  mask. The objects array has seven channels for ball x/y and detection flag,
  and racket x/y with separate detection and flow flags. Coordinates are
  centered on each frame's hip midpoint and divided by the window's median
  visible torso length. Missing measurements use zero and a cleared mask.
  Concatenate the two arrays along the channel dimension for the full input.

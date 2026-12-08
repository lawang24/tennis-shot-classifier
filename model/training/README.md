# Training

This area trains GRU checkpoints from versioned datasets. The browser and CLI default to the
[December 3 fused checkpoint](../stroke_gru/browser-assets/manifest.json).
The [stroke feature pilot](../experiments/2026-11-25-stroke-feature-pilot/README.md)
exports a small training subset. The [GRU exporter and trainer](stroke_gru_v1/README.md)
use the reference manifest for full train and validation splits.

## From AI labels to a dataset

Save the footage-checked labels under `datasets/annotations/ai/<match>/` and list the pass in the match’s `metadata.json`. When building a dataset version, select eligible rows directly from that pass. Record its label-file hash and AI origin, and keep related recordings in the same split. Saving a pass adds it to the annotation catalog. Adding its rows to the manifest includes them in the dataset.

## Current classifier selection

Open `datasets/dataset-manifests/current-four-class/manifest.json` for four-class training and `datasets/dataset-manifests/stroke-only-view/manifest.json` for stroke timestamps. Folders beginning with `archive-` hold earlier selections. Old folder names are Finder-hidden symlinks used by pinned manifests and saved runs. When replacing the current selection, move the outgoing folder to an archive name and repoint its historical symlink to that archive first.

The **current four-class dataset** is the source of truth for selected windows, labels, timestamps, clip IDs and splits. The four-class runner reads it directly. The **v4 stroke-only view** reads the dataset’s forehand, backhand and serve rows through `model.training.build_dataset.load_manifest`. It stores only the manifest reference and class filter. [Current four-class manifest](../../datasets/dataset-manifests/current-four-class/manifest.json) · [v4 stroke-only view](../../datasets/dataset-manifests/stroke-only-view/manifest.json)

| Selection | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Current four-class dataset | 2,007 | 646 | 489 | 3,142 |
| v4 stroke-only view | 1,817 | 622 | 473 | 2,912 |
| `no_shot` windows | 190 | 24 | 16 | 230 |

For the November 30 relabel, Sol Medium reviewed 1,255 Antoine-derived AI timestamps against the footage with the prior class hidden. The selection incorporates eligible decisions and retains independent background reviews from r2. The four-class runner records the four-class manifest hash with the new run. Three-class exports record both the view hash and the four-class manifest hash. [Review decisions and original timestamps](../../outputs/runs/annotation-batches/2026-11-30-antoine-blind-relabel/label-changes.csv) · [Four-class training runner](../../outputs/runs/fused-four-retrain-20261130/run_pipeline.py)

The earlier **Stroke GRU no-shot pilot** trained joints-only and fused models on v3 strokes plus its own reviewed background windows. [Pilot manifest and checkpoints](../experiments/2026-11-30-no-shot-pilot/README.md)

## Historical expanded v3 selection

`datasets/dataset-manifests/archive-expanded-strokes-v3/expanded-manifest.json` selects 1,907 two-second
stroke clips across 32 recordings. It includes 1,253 training clips, 349
validation clips and 305 test clips. All selected labels are AI drafts.
The first expansion added 252 clips to the 1,182 retained from v2. The
next update incorporated 474 additional verified events from the v4
dataset expansion checkpoint and dropped one earlier Sam vs Dylan clip with zero valid
normalized poses. Recording and split-group assignments were preserved.
The manifest's `checkpoint_merge` field pins both input manifests and
identifies the recordings that use the checkpoint selections.
A courtside official appeared in all 46 human-labeled
Djokovic vs Sinner test clips.

The visibility review checked each clip for additional people on court or
courtside who could enter the joints classifier, including coaches, ball kids,
officials and camera operators. The review ignored spectators in the stands.

The review used the training pose model and its near-player selection criteria.
A candidate must be among the top 12 poses at detector confidence 0.25 or
higher, with a box at least 8.5% of the image height and a bottom edge reaching
at least 57% of the way down the image. The review used the classifier's 60
samples at 30 Hz. A visually confirmed extra person on any one of those frames
excludes the clip. The adjacent
`visibility-review.csv` records each decision and the source frame, timestamp
and normalized bounding box for each exclusion.

The expansion decisions are in `expansion-review-2026-11-29.csv` beside
the manifest. The CSV identifies each original draft row and distinguishes
the November 28 player-only batch review from classifier-frame screening.
The former reviewed three-second contexts around post-follow-through marks.
Other recordings can use approximate contact timestamps. The manifest pins
the preceding v3 selection and both audit tables by SHA-256.

Existing clips retain their IDs and splits. For the two recordings with added
events, the pinned combined label file preserves the existing projected rows
first and records the raw inputs for the appended rows. On new recordings,
`labels.indices` projects the original rows onto the three shot classes before
`selected_annotation_indices` applies the visibility review. Use
`load_manifest` to resolve the selection.

These counts measure shot labels. The stock GRU exporter requires 1920×1080
frames. The Phuket source is 854×470. The saved v2 raster-compatible
extractor resizes such frames before feature extraction.

## V4 selection before the Antoine review

The archived November 30 consolidation selected 2,940 AI-labeled stroke timestamps from
33 recordings, with 1,829 for training, 630 for validation and 481 for testing.
The original v4 dataset expansion checkpoint is pinned as its parent. The adjacent
`consolidation-20261130/catalog-audit.csv` records the decision for every
input draft mark and the retained clip ID for each matched duplicate. The reviewed manifest pins this archive by SHA-256. [Archived consolidation](../../datasets/dataset-manifests/archive-stroke-expansion-v4/consolidated-before-antoine-review-20261130.json)

## Parent dataset (v2)

`datasets/dataset-manifests/archive-strokes-v2/manifest.json` pins the near-player shot events and
their media and label provenance. Each source names its recording, split,
canonical annotation file and SHA-256. Paths are relative to `datasets/`.
A source uses all its rows unless `labels.indices` lists an ordered, zero-based
selection from the pinned file. Shared human snapshots are filtered by source ID.
The manifest contains only references. Use
`model.training.build_dataset.load_manifest(path)` to resolve them into
`splits[name]["events"]` in memory. Clip IDs retain the v2 annotation indices. For a subset, `labels.indices[event["annotation_index"]]` locates the raw row.

| Split | Label origin | Recordings | Forehand | Backhand | Serve | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Train | AI | 9 | 498 | 389 | 113 | 1000 |
| Validation | AI | 7 | 146 | 105 | 49 | 300 |
| Test | 203 AI, 46 human | 4 | 117 | 115 | 17 | 249 |

The human-labeled test recording is Djokovic vs Sinner, Turin 2023. Earlier 300-event evaluations also included Alcaraz vs Medvedev, Turin 2023.
The match catalog consists of `datasets/annotations/ai/<match>/metadata.json` files.
Each lists its draft passes, labeling model when recorded, and original footage.
The inventory reads the listed drafts so new matches and alternate passes appear
without regenerating a central index.
Compare alternate AI passes by selecting them in a new dataset version while
keeping each recording and its variants in the same split.

Earlier manifests retain the original holdout assignments for the two local recordings and their re-encode. Stroke classifier v2 has three positive shot
classes. Unmarked intervals have unknown labels. AI and human timestamps are
event anchors and may differ from true contact time.

Full verification checks recording hashes, label hashes, and split isolation. Historical selections that use human label files can resolve those files from the sibling archive. See [local data and recovery](../../docs/local-data.md#retired-human-label-collections).

```sh
uv run python -m model.training.build_dataset datasets/dataset-manifests/stroke-only-view/manifest.json
```

## Print the dataset inventory

```sh
python3 -m model.training.dataset_inventory datasets/dataset-manifests/current-four-class/manifest.json
python3 -m model.training.dataset_inventory datasets/dataset-manifests/stroke-only-view/manifest.json
```

The command prints the video and label totals, the split breakdown, and the shot
counts for each video. It also counts cataloged AI draft marks, including alternate
passes. AI drafts can overlap the classifier labels. The command reports unavailable inputs in the terminal.

## Training runs

The [window benchmark](../../datasets/window_benchmarks/README.md) compares classification on 740 centered windows across seven reserved recordings. The [USTA Night continuous benchmark and run history](../../datasets/continuous_benchmarks/README.md) measure stroke detection from 35:00 to 40:00 of one reserved match, including the time between points.

Run the released Python detector on USTA Night from the repository root. The JSON includes event-level true positives, false positives, false negatives, misses without tracking, precision, recall, false calls per reviewed minute and processing speed.

```sh
uv run python -m model.training.run_continuous_benchmark > continuous-run.json
```

Use `--suite original` to reproduce historical Joe and Jason passage results. The training loader protects the window and continuous benchmark recording groups. Select checkpoints and decoder settings on separate validation recordings.

The four-class pipeline locks decoder settings on validation passages, scores continuous test passages for missed events and false calls, and evaluates centered four-class test windows. The fused-versus-Antoine comparison also reports groundstroke recall, false positives and tracking failures on held-out forehand, backhand and background windows. [Four-class runner](../../outputs/runs/fused-four-retrain-20261130/run_pipeline.py) · [Groundstroke scoring](groundstroke-metrics.mjs)

Each body-only run should record the frozen labels and split manifest,
extractor and feature schema, sampling and window recipe, run configuration,
seed, and checkpoint. Assign related recordings and overlapping footage to the
same split before generating windows. Keep uncertain labels and tracking
failures distinct from confirmed negatives when building training targets.

Store local inputs under ignored `datasets/` and generated features, checkpoints,
and logs under `outputs/runs/`. The trainers also copy each finished checkpoint
to the Git-ignored `trained-models/` folder at the repository root. The path
under `outputs/runs/` identifies the run in both locations, including any
selection subdirectories. For an export elsewhere, look in
`trained-models/external/<folder>-<path hash>/`. The trainer prints the saved path.
Record the small summary and evaluation results
under `model/experiments/`. Use a separate held-out set to compare a new checkpoint
against the pretrained release.

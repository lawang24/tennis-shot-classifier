# Training

This area trains GRU checkpoints from versioned datasets. The browser and CLI default to the
[December 3 fused checkpoint](../stroke_gru/browser-assets/manifest.json).
The [GRU exporter and trainer](stroke_gru_v1/README.md) build windows from a dataset
manifest and fit the joints-only and fused checkpoints. Results for each checkpoint go in
the [model status page](../experiments/README.md).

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

## Earlier selections

Folders named `datasets/dataset-manifests/archive-*/` hold earlier selections (v2, v3, v4, the no-shot pilot and the first four-class versions) with their review audits. Saved runs pin them by SHA-256, so keep them unchanged. Each archived manifest records its own counts, parent manifest and review tables.

A manifest contains only references. `model.training.build_dataset.load_manifest(path)` resolves them into `splits[name]["events"]`, checking recording hashes, label hashes and split isolation. A source uses all its rows unless `labels.indices` lists an ordered, zero-based selection from the pinned label file. Selections that cite retired human labels resolve them from the sibling archive. [Local data and recovery](../../docs/local-data.md#retired-human-label-collections)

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

Use `--suite original` to reproduce historical Joe and Jason passage results. The training loader protects the window and continuous benchmark recording groups. Select checkpoints and decoder settings on separate validation recordings. Record the results on the [model status page](../experiments/README.md).

The four-class pipeline locks decoder settings on validation passages, scores continuous test passages for missed events and false calls, and evaluates centered four-class test windows. [Four-class runner](../../outputs/runs/fused-four-retrain-20261130/run_pipeline.py) · [Groundstroke scoring](groundstroke-metrics.mjs)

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
Add the checkpoint's benchmark scores to the [model status page](../experiments/README.md)
next to the release.

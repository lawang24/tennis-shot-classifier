# Local data, dataset selections and recovery

Keep active recordings, AI label passes and classifier selections under the Git-ignored `datasets/` directory. Store generated run outputs in `outputs/runs/`. Links into `datasets/` and `outputs/` work only in a checkout that has the local data. Paths in this file are relative to the repository root.

## Current classifier selection

The released model was trained on **`datasets/dataset-manifests/all-eligible-annotations-no-shot-2026-12-02/`**. Its `training-manifest.json` is the file the release pins: its SHA-256 is the `selection_sha256` in the [release manifest](../../../model/stroke_gru/browser-assets/manifest.json). It sits beside `manifest.json`, which selects the same windows, and records the hash of the manifest it was derived from. Use this folder for new runs and for unqualified inventory requests.

The selection builds on `all-eligible-annotations-2026-12-02/`, which carried forward the eligible November 30 windows, added the December 1 batches and the completed Ying vs. Eric pass, and recorded 98 catalog passes and their review decisions in `provenance.json`. The no-shot folder then added 39 reviewed `no_shot` windows from recordings already in the selection (`negative-reviews.json`). Each folder's README has the details.

Counts below are selected classifier windows, all AI-labeled, as printed by the inventory command on December 8, 2026:

| Split | Recordings | Forehand | Backhand | Serve | No shot | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 43 | 1,976 | 1,056 | 1,284 | 217 | 4,533 |
| Validation | 7 | 263 | 193 | 166 | 36 | 658 |
| **Total** | **50** | **2,239** | **1,249** | **1,450** | **253** | **5,191** |

The test split is empty. Testing uses the separate 740-window benchmark, whose seven recording groups are excluded from the whole manifest.

`datasets/dataset-manifests/stroke-only-view-2026-12-02/manifest.json` is a class view of this selection: it reads only the forehand, backhand and serve rows (4,316 train and 622 validation windows) and stores just the source reference and class filter. It is the default `--manifest` for the three-class v1 exporter, v1 trainer and feature pilot.

Saving an AI pass adds it to the annotation catalog; adding its rows to a manifest is what puts them in the dataset. Record each pass's label-file hash and AI origin, and keep related recordings in the same split. New recording groups join the training split; previously selected recordings keep their split and clip IDs.

### The November 30 selection

`datasets/dataset-manifests/current-four-class/` is the **November 30** selection, despite its folder name: 3,142 selected windows (2,007 train, 646 validation, 489 test), including 230 `no_shot`. `stroke-only-view/` reads its forehand, backhand and serve rows (2,912 windows) through `load_manifest` and stores only the manifest reference and class filter. The December 2 selection carried its eligible windows forward. Both the December 3 and December 6 releases were trained on the December 2 selection, under the `fused-four-retrain-20261130` run's `selections/06f2768c…/` folder.

For the November 30 relabel, Sol Medium reviewed 1,255 Antoine-derived AI timestamps against the footage with the prior class hidden. The selection incorporates eligible decisions and retains independent background reviews from r2. Review decisions and original timestamps: `outputs/runs/annotation-batches/2026-11-30-antoine-blind-relabel/label-changes.csv`. Four-class training runner: `outputs/runs/fused-four-retrain-20261130/run_pipeline.py`, which locks decoder settings on validation passages, scores continuous test passages and evaluates centered four-class test windows.

Old folder names are Finder-hidden symlinks used by pinned manifests and saved runs (for example `fused-four-antoine-reviewed-20261130` → `current-four-class`). When retiring a selection, move its folder to an `archive-` name and repoint its historical symlink to that archive first.

## Print the dataset inventory

```sh
python3 -m model.training.dataset_inventory datasets/dataset-manifests/all-eligible-annotations-no-shot-2026-12-02/training-manifest.json
python3 -m model.training.dataset_inventory datasets/dataset-manifests/current-four-class/manifest.json
```

The first command covers the current selection; the second, the November 30 selection. The command prints the video and label totals, the split breakdown, and the shot counts for each video. It also counts cataloged AI draft marks, including alternate passes. AI drafts can overlap the classifier labels. The command reports unavailable inputs in the terminal.

## Manifests and earlier selections

A manifest contains only references. `model.training.build_dataset.load_manifest(path)` resolves them into `splits[name]["events"]`, checking recording hashes, label hashes and split isolation. A source uses all its rows unless `labels.indices` lists an ordered, zero-based selection from the pinned label file. Selections that cite retired human labels resolve them from the sibling archive ([below](#retired-human-label-collections)). Verify a selection with:

```sh
uv run python -m model.training.build_dataset datasets/dataset-manifests/all-eligible-annotations-no-shot-2026-12-02/training-manifest.json
```

Folders named `datasets/dataset-manifests/archive-*/` hold earlier selections (v2, v3, v4, the no-shot pilot and the first four-class versions) with their review audits. Saved runs pin them by SHA-256, so keep them unchanged. Each archived manifest records its own counts, parent manifest and review tables.

## Data layout

| Location | Role | Recovery |
| --- | --- | --- |
| `datasets/recordings/` | Original videos, download metadata and media manifests, grouped by recording collection or match | Back up the media and manifests together. |
| `datasets/window_benchmarks/` | Permanent centered AI test windows | Back up the seven recordings named in `benchmark.json` alongside these references. Verification and scoring: `datasets/window_benchmarks/README.md`. |
| `datasets/continuous_benchmarks/` | Reviewed continuous footage, contact times and uncertain intervals | Back up the passage index, review files and hash-matched original media. See `datasets/continuous_benchmarks/README.md`. |
| `datasets/annotations/ai/<match>/` | Match metadata, canonical AI drafts, alternate passes and review evidence | Read `metadata.json` for the source URL, recording path and hash, and each pass's label file and recorded model. Label paths are relative to the match folder. A null model or URL means the source record did not identify one. |
| `datasets/dataset-manifests/` | Classifier selections. `all-eligible-annotations-no-shot-2026-12-02/` is the current one, `stroke-only-view-2026-12-02/` its three-class view and `all-eligible-annotations-2026-12-02/` its parent; `current-four-class/` and `stroke-only-view/` are the November 30 selection; `archive-*/` holds earlier selections and their audits. | Preserve the old-name symlinks, manifests, referenced media and annotations together. |
| `small-clip.mov`, `inputs/`, source videos referenced by manifests | Original recordings | Restore byte-for-byte from a separate backup. |
| `outputs/dataset-layout-history/before-match-folders/datasets/` | Historical v2 layout and original batch evidence used by earlier experiments | Keep it with the runs that cite the previous manifest hash. Older callers and in-progress labelers have compatibility links. |
| `outputs/runs/` | New generated features, model checkpoints, predictions, and evaluation evidence | Back up runs needed for reproduction. |
| `trained-models/<run>/` | Training automatically copies finished stroke classifier checkpoints here, grouped by run | Restore from the run's `gru/` folder. The no-shot pilot stores its originals in `candidate/gru/`. |
| `trained-models/antoine-tennis-rnn/` | Antoine Keller's pretrained classifier, its browser export, and the MoveNet pose model it uses | Copy `tennis_rnn.h5`, `weights.json`, and `movenet.tflite` from the archived `benchmarks/tennis-rnn/` cache. |
| Other `outputs/` subdirectories | May contain exports, score caches, or manual reviews | Inspect before cleanup; retain edited shot lists and any evidence referenced by reports. |
| `model/PERFORMANCE.md`, `model/experiments/` | Committed model performance page and the latest experiment note | Restore from Git. Older reports remain in Git history. |
| `model/_antoine_tennis_rnn_basline/`, `benchmarks/tennis-rnn/` | Archived Antoine baseline code and downloaded weights | Back up these local files with the historical runs that use them. |
| `demo/public/runtime/` | Staged browser runtime | Recreate with `npm run setup`. |
| `dist/`, `node_modules/`, `.venv/`, Python caches | Build output, installed dependencies, caches | Recreate from source and lockfiles. |

## Retired human label collections

The manual collector and frozen regression corpus were archived on November 30, 2026, under `../tennis-shot-recognition-local-archive/2026-11-30-retired-labels/` relative to the repository root. The archive preserves these original paths:

| Path within the archive | Contents |
| --- | --- |
| `datasets/annotations/human/` | Both collectors, their original annotations, revisions, download index, analysis runs and pinned snapshots |
| `datasets/recordings/`, `datasets/court-level-round-2` | Copies of indexed recordings and the original round-two shortcut |
| `outputs/regression-review-v1/` | Frozen snapshot, review state, policy, clip media and proposal cache |
| `datasets/evaluation/`, `outputs/manual-review-backups/`, `inputs/` | Dataset copy of the regression corpus, earlier reviews and the two original source videos |

Run `shasum -a 256 -c SHA256SUMS` from the archive to verify its files. `symlinks.json` records the original link targets. The active classifier uses its existing AI-origin windows. Historical selections that reference archived human annotations resolve them from the sibling archive and check the original hashes. Keep the archive beside the checkout when reproducing those selections. For a historical script with fixed paths, restore the required archive entries at their recorded relative paths in a separate reproduction checkout. Frozen snapshots can also contain absolute paths to the original videos.

## Backing up and restoring

1. Stop annotation activity before copying the dataset so the manifest, annotations, and snapshots form a consistent backup. Use a separate backup destination; do not replace an earlier backup.
2. Copy the active dataset, sibling review archive, original recordings, and any raw experiment evidence. Include sources outside the dataset directory; the manifest records their paths and hashes.
3. Restore to the recorded paths where possible. Existing manifests can contain absolute paths. Moving the repository alone does not make those references portable. Do not rewrite frozen files to adapt them to another machine.
4. Verify restored classifier selections with the `build_dataset` command [above](#manifests-and-earlier-selections).

Restore the historical Joe and Jason passage files under `datasets/window_benchmarks/passages/` so the window manifest can verify their hashes. The December 2 training selection pins two provenance ledgers by checksum. Their historical benchmark path identifies the window manifest, `datasets/window_benchmarks/benchmark.json`. The archived scoring scripts in `../tennis-shot-recognition-local-archive/2026-12-05-benchmark-paths/outputs` preserve the code hashes recorded by the December 3 evaluation runs.

Use `datasets/recordings/`, `datasets/annotations/ai/` and `datasets/dataset-manifests/` for new data. The Finder-hidden `datasets/stroke-datasets` symlink resolves paths stored in checksummed manifests, the window benchmark and saved runs. The 2026-11-28 recording rename produced a new regression snapshot and updated local manifest checksums. Original frozen files, source recordings, version manifests, and affected run metadata are archived under `../tennis-shot-recognition-local-archive/2026-11-28/` at their former relative paths. Earlier published hashes identify those archived bytes. Resolve paths embedded in historical manifests relative to their archived dataset root. The active manifest resolves its events from the canonical annotations. Match metadata gives the current recording path even when an original draft contains a historical path. Back up the active data directories and the historical inputs required by any saved run. Preserve symlinks as links.

Raw evidence for the November 16 decoder promotion is in the machine-local `experiments/sequential-decode/promotion-20261116/` worktree, which a fresh clone does not include.

The USTA Night continuous benchmark uses the full original video under `datasets/recordings/deuce-bags-45-usta-night-singles-2025/media/`. When restoring the December 5 archive, place the frozen `index.json` and `review.json` directly in `datasets/continuous_benchmarks/`. Its training exclusion is recorded in the continuous benchmark registry, `model/training/continuous_suites.json`.

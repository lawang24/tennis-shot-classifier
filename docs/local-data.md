# Local data and recovery

Keep active recordings, AI label passes and classifier selections under the
Git-ignored `datasets/` directory. Store generated run outputs in `outputs/runs/`.

| Location | Role | Recovery |
| --- | --- | --- |
| `datasets/recordings/` | Original videos, download metadata and media manifests, grouped by recording collection or match | Back up the media and manifests together. |
| `datasets/window_benchmarks/` | Permanent centered AI test windows | Back up the seven recordings named in `benchmark.json` alongside these references. [Verification and scoring](../datasets/window_benchmarks/README.md) |
| `datasets/continuous_benchmarks/` | Reviewed continuous footage, contact times and uncertain intervals | Back up the passage index, review files and hash-matched original media. [Continuous benchmark](../datasets/continuous_benchmarks/README.md) |
| `datasets/annotations/ai/<match>/` | Match metadata, canonical AI drafts, alternate passes and review evidence | Read `metadata.json` for the source URL, recording path and hash, and each pass's label file and recorded model. Label paths are relative to the match folder. A null model or URL means the source record did not identify one. |
| `datasets/dataset-manifests/` | Classifier selections. `current-four-class/` holds the current training set, `stroke-only-view/` selects its three stroke classes, and `archive-*/` holds earlier selections and their audits. | Preserve the old-name symlinks, manifests, referenced media and annotations together. See [training](../model/training/README.md). |
| `small-clip.mov`, `inputs/`, source videos referenced by manifests | Original recordings | Restore byte-for-byte from a separate backup. |
| `outputs/dataset-layout-history/before-match-folders/datasets/` | Historical v2 layout and original batch evidence used by earlier experiments | Keep it with the runs that cite the previous manifest hash. Older callers and in-progress labelers have compatibility links. |
| `outputs/runs/` | New generated features, model checkpoints, predictions, and evaluation evidence | Back up runs needed for reproduction. |
| `trained-models/<run>/` | Training automatically copies finished stroke classifier checkpoints here, grouped by run | Restore from the run’s `gru/` folder. The no-shot pilot stores its originals in `candidate/gru/`. |
| `trained-models/antoine-tennis-rnn/` | Antoine Keller’s pretrained classifier, its browser export, and the MoveNet pose model it uses | Copy `tennis_rnn.h5`, `weights.json`, and `movenet.tflite` from the archived `benchmarks/tennis-rnn/` cache. |
| Other `outputs/` subdirectories | May contain exports, score caches, or manual reviews | Inspect before cleanup; retain edited shot lists and any evidence referenced by reports. |
| `model/experiments/` | Committed historical reports and prediction snapshots | Restore tracked files from Git; preserve any additional local raw evidence separately. |
| `model/_antoine_tennis_rnn_basline/`, `benchmarks/tennis-rnn/` | Archived Antoine baseline code and downloaded weights | Back up these local files with the historical runs that use them. |
| `demo/public/runtime/` | Staged browser runtime | Recreate with `npm run setup`. |
| `dist/`, `node_modules/`, `.venv/`, Python caches | Build output, installed dependencies, caches | Recreate from source and lockfiles. |

## Retired human label collections

The manual collector and frozen regression corpus were archived on November 30,
2026, under `../tennis-shot-recognition-local-archive/2026-11-30-retired-labels/` relative to
the repository root. The archive preserves these original paths:

| Path within the archive | Contents |
| --- | --- |
| `datasets/annotations/human/` | Both collectors, their original annotations, revisions, download index, analysis runs and pinned snapshots |
| `datasets/recordings/`, `datasets/court-level-round-2` | Copies of indexed recordings and the original round-two shortcut |
| `outputs/regression-review-v1/` | Frozen snapshot, review state, policy, clip media and proposal cache |
| `datasets/evaluation/`, `outputs/manual-review-backups/`, `inputs/` | Dataset copy of the regression corpus, earlier reviews and the two original source videos |

Run `shasum -a 256 -c SHA256SUMS` from the archive to verify its files.
`symlinks.json` records the original link targets. The active classifier uses
its existing AI-origin windows. Historical selections that reference archived human annotations resolve them from the sibling archive and check the original hashes. Keep the archive beside the checkout when reproducing those selections. For a historical script with fixed paths, restore the required
archive entries at their recorded relative paths in a separate reproduction
checkout. Frozen snapshots can also contain absolute paths to the original
videos.

## Backing up and restoring

1. Stop annotation activity before copying the dataset so the manifest,
   annotations, and snapshots form a consistent backup. Use a separate backup
   destination; do not replace an earlier backup.
2. Copy the active dataset, sibling review archive, original recordings, and any raw
   experiment evidence. Include sources outside the dataset directory; the
   manifest records their paths and hashes.
3. Restore to the recorded paths where possible. Existing manifests can contain
   absolute paths. Moving the repository alone does not make those references
   portable. Do not rewrite frozen files to adapt them to another machine.
4. Verify restored classifier selections with the [manifest verification command](../model/training/README.md).

Restore the historical Joe and Jason passage files under `datasets/window_benchmarks/passages/` so the window manifest can verify their hashes. The December 2 training selection pins two provenance ledgers by checksum. Their historical benchmark path identifies the [window manifest](../datasets/window_benchmarks/benchmark.json). The [archived scoring scripts](../../tennis-shot-recognition-local-archive/2026-12-05-benchmark-paths/outputs) preserve the code hashes recorded by the December 3 evaluation runs.

Use `datasets/recordings/`, `datasets/annotations/ai/` and `datasets/dataset-manifests/` for new data.
The Finder-hidden `datasets/stroke-datasets` symlink resolves paths stored in
checksummed manifests, the window benchmark and saved runs.
The 2026-11-28 recording rename produced a new regression snapshot and updated local
manifest checksums. Original frozen files, source recordings, version manifests,
and affected run metadata are archived under
`../tennis-shot-recognition-local-archive/2026-11-28/` at their former relative
paths. Earlier published hashes identify those archived bytes. Resolve paths embedded in historical manifests
relative to their archived dataset root. The active manifest resolves its
events from the canonical annotations. Match metadata gives the current
recording path even when an original draft contains a historical path.
Back up the active data directories and the historical inputs required by any
saved run. Preserve symlinks as links.

The [experiment index](../model/experiments/README.md) also identifies raw evidence in a
separate local worktree that is not included in a fresh clone.

The [USTA Night continuous benchmark](../datasets/continuous_benchmarks/README.md) uses the full original video under `datasets/recordings/deuce-bags-45-usta-night-singles-2025/media/`. When restoring the December 5 archive, place the frozen [index](../datasets/continuous_benchmarks/index.json) and [review](../datasets/continuous_benchmarks/review.json) directly in `datasets/continuous_benchmarks/`. Its training exclusion is recorded in the [continuous benchmark registry](../model/training/continuous_suites.json).

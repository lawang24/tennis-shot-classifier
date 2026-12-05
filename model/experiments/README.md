# Data and experiment index

Use this index to choose an input, find a previous run, or record a new one.
Paths in backticks are relative to the repository root. Entries under
`datasets/` and `outputs/` require the corresponding local files or backup.

## Choose an input

| If you need | Start here | How to reuse it |
| --- | --- | --- |
| Current four-class dataset | `datasets/dataset-manifests/current-four-class/manifest.json` | Use all four classes for training. For stroke timestamps, load the v4 stroke-only view at `datasets/dataset-manifests/stroke-only-view/manifest.json`. [Inventory and build commands](../training/README.md) |
| AI labels or alternate passes | `datasets/annotations/ai/<match>/metadata.json` | Follow the catalog to a specific AI pass. Multiple passes can cover the same shots. [Storage and recovery](../../docs/local-data.md) |
| Pose, ball, and racket features for prototyping | [Stroke feature pilot](2026-11-25-stroke-feature-pilot/README.md) | Load the existing arrays, labels, masks, and clip IDs together. The pilot uses only training recordings. |

## Local experiment evidence

| Question | Entry point |
| --- | --- |
| Where did the backhand predictions come from? | `outputs/backhand-diagnosis-20261117/report.json` and the adjacent score traces and overlays |
| How do the recovery windows compare? | `outputs/recovery-comparison-20261117/comparison-report.json` |
| Where can I inspect the ball and racket tracking probes? | `outputs/ball-probe-20261120/visual-audit.json` and `outputs/racket-probe-20261119/summary.json` |
| How close are the labels to the apparent contact times? | `outputs/label-timing-check-20261124/timing-review.json` and its adjacent frame stills |
| Where is the recognition cleanup comparison? | `outputs/runs/recognition-cleanup-97352ea2/summary.json` with its sibling `identity.json` and per-source traces |

## Archived experiment reports

| Evidence | Purpose and status |
| --- | --- |
| [Decision log](DECISIONS.md) | Classifier selection, provenance, limitations, and retired approaches. |
| [Classifier selection](2026-11-15-classifier-selection/) | Archived predictions and browser verification from the classifier trials. Historical alternatives are no longer executable options. |
| [Original browser baseline](2026-11-15-browser-regression-baseline.json) | Historical baseline; do not adopt its embedded scoring assumptions as current policy. |
| [Positive-policy baseline](2026-11-15-browser-regression-positives-baseline.json) | Browser evidence for the forehand/backhand positive policy on the starter corpus. |
| [Preprocessing benchmark](2026-11-15-preprocessing-benchmark.json) | Historical timing experiment; not a performance guarantee for the current application or other hardware. |
| [Fast-reader promotion](2026-11-16-fast-default-report.json) | Recorded paired correctness checks for the default-reader promotion on 20 clips and both complete sources. |

The browser regression reports describe a retired check. Current model evaluations use [held-out windows and continuous test passages](../training/README.md#training-runs).

## Evidence outside this checkout

The promotion's raw traces, frozen source/model/lock bytes, checker, and lifecycle
evidence are recorded under
`experiments/sequential-decode/promotion-20261116/`.
This is a machine-local location, not an artifact supplied by cloning this repo.
Preserve that evidence before removing its worktree. The committed promotion
report summarizes the run but does not replace its raw evidence.

## Record a new experiment

Give the experiment a dated name such as `2026-11-25-stroke-feature-pilot`.
Use it for a short `model/experiments/<name>/README.md` in Git and a fresh
`outputs/runs/<name>/` directory locally. For a repeat, give the new run a
distinct name and link both runs from the experiment note.

1. State the question and comparison. Identify the input manifest by path and
   SHA-256, the split used, and any parent run or feature file. A new selection
   of source labels belongs in its own dataset version.
2. Record the command, code revision, model identities, and settings that
   affect the result. Link existing run metadata when it already captures them.
3. Name the file another experiment should consume and show how to read it.
   Include the result, its units, and what the evidence supports.
4. Link the note from this index. Record a resulting classifier or release
   decision in the [decision log](DECISIONS.md). Back up local evidence using
   the [recovery guide](../../docs/local-data.md).

[Pretrained Tennis RNN versus the trained GRUs on the v2 test split](2026-11-28-pretrained-gru-test/README.md) compares all 300 labeled strokes and reports tracking coverage on the human subset.

[GRU training on stroke classifier v3](2026-11-29-stroke-gru-v3/README.md) records the expanded selection and the matched joints-only and joints, ball and racket training run.

The [Stroke GRU no-shot pilot](2026-11-30-no-shot-pilot/README.md) compares joints-only and fused checkpoints trained with a `no_shot` class on centered windows and continuous video.

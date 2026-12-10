# First GRU training run

The exporter uses the stroke feature pilot's trackers for all training and
validation events in the supplied manifest. It defaults to the current selection documented in the [local data reference](../../../.agents/skills/tennis-data-inventory/local-data.md#current-classifier-selection). Each feature window is saved
individually, so rerunning the export with the same code, weights, manifest,
device, and output folder resumes from the last completed window. The export
keeps original annotation times. Boundary windows can shift slightly to
accommodate source frames and TrackNet pre-roll.

From the repository root, use the local tennis-highlights Python environment.
Choose a new output folder for a different manifest or different extractors.
When training from an existing export, pass the manifest whose SHA-256 matches
`export.json`. For the original v2 exports this is
`outputs/dataset-layout-history/before-match-folders/datasets/stroke-classifier-v2/manifest.json`.

```sh
../tennis-highlights/.venv/bin/python -B \
  -m model.training.stroke_gru_v1.export \
  --legacy ../tennis-highlights \
  --output outputs/runs/stroke-gru-v1-new
../tennis-highlights/.venv/bin/python -B \
  -m model.training.stroke_gru_v1.train outputs/runs/stroke-gru-v1-new
```

The trainer uses the same windows, seeded initialization, minibatch order, and
32-unit GRU for both models. The joints baseline zeros the ball and racket
channels. The combined model consumes those channels and their observation
masks. Class weights are computed from training labels. Validation macro-F1
selects the checkpoint, with validation loss breaking ties. The results include
the confusion matrix, per-class metrics, checkpoint epoch, and runtime.
The human test recordings are reserved for the later evaluation step.

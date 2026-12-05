# Stroke feature pilot · 2026-11-25

Can the same shot windows support a pose-only trial and a trial that also
uses ball and racket tracks? This run extracted one forehand, one backhand,
and one serve from each of four training recordings. It measures feature
coverage. Classifier accuracy and held-out performance remain unmeasured.

## Reuse the features

Run from the repository root in a Python environment with NumPy.

```python
from pathlib import Path
import numpy as np

run = Path("outputs/runs/stroke-feature-pilot-mps-2026-11-25")
with np.load(run / "features.npz", allow_pickle=False) as data:
    pose = data["joints"]                               # (12, 60, 68)
    fused = np.concatenate([pose, data["objects"]], axis=-1)  # (12, 60, 75)
    labels = data["classes"][data["labels"]]
    clip_ids = data["clip_ids"]
```

Both inputs share the same clip and time axes. Use the stored validity,
detection, and flow channels when interpreting zero values. Each clip ID
maps to a per-clip JSON file and MP4 overlay in the run directory.
The [extractor guide](../../training/stroke_feature_pilot/README.md) gives
the channel definitions, dependencies, and commands for a fresh extraction.

## Inputs and evidence

| Artifact | Identity or use |
| --- | --- |
| `datasets/stroke-classifier-v1/manifest.json` | SHA-256 `63aa285fe877af0598f37d092da0f26c085e3d7c96ec5eefb4c86acd5d13eaa2` |
| `run.json` in the local run directory | Selected events, source and extractor identities, model hashes, and sampling settings |
| `features.npz` in the same directory | SHA-256 `adf4b13953a2adb6fe476f9299e04fff24d1a474183b85561fc66c28a738a407` |
| `coverage.csv` and `REPORT.md` | Per-clip counts, visual observations, and breakdown by recording |

The run report records usable pose at 707 of 720 sampled time steps, a ball
detection at 456, and a racket estimate at 276. All three were present at
197 steps. Those steps include repeated source frames. The pilot has no
frame-level object ground truth, and the report flags a ball detection on
court lettering. The saved overlays support inspecting those estimates
before reusing the object channels.

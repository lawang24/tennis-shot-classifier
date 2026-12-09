# Model status

What ships, what is being tested against it, and whether each generation got more accurate or faster. Every row is scored on the same two fixed benchmarks, so rows are directly comparable.

- **Frozen windows:** 740 two-second windows centered on labeled strokes (307 forehand, 237 backhand, 180 serve, 16 no shot) from seven reserved recordings. Measures classification. [Window benchmark](../../datasets/window_benchmarks/README.md)
- **USTA Night:** 35:00–40:00 of one reserved match, scored continuously through rallies and dead time. 14 reference strokes (5 forehand, 5 backhand, 4 serve), 295.5 reviewed seconds. Measures detection: misses, false calls and speed. [Continuous benchmark](../../datasets/continuous_benchmarks/README.md)

## Released

**December 6 GridTrackNet Stroke GRU** (checkpoint `2925ecaf204b…`) with YOLO26s pose, GridTrackNet ball and YOLO26n racket trackers. GridTrackNet reads five consecutive native frames per call; groups tile the video from frame 0. Decoder: 0.95 confidence, 1.5-second minimum gap. [Release manifest](../stroke_gru/browser-assets/manifest.json)

## Results

| Model | Status | Frozen windows correct / 740 | Frozen tracking failures | USTA correct / 14 | USTA false positives | USTA false calls / reviewed min | USTA speed (Apple M3) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GridTrackNet retrain (2026-12-06) | **Released** | **707** | 1 | **11** | 13 | 2.64 | not measured separately |
| Dec 3 fused GRU, TrackNet | Retired | 706 | 1 | 10 | 14 | 2.84 | 0.147× real time |
| No-shot pilot, fused (2026-11-30) | Retired | 622 | 1 | — | — | — | — |
| Antoine Tennis RNN (pretrained) | Retired | 254 | 327 | — | — | — | — |

Frozen-window accuracy counts tracking failures as misses. On USTA Night, a wrong-class call counts as both a miss and a false positive. Speed is processing time divided into video time, Python with MPS trackers and CPU GRU; 0.147× means five minutes of video took 34 minutes.

### Current release vs previous release, by class

| Model | Frozen forehand errors / 307 | Frozen backhand errors / 237 | Frozen serve errors / 180 | Frozen background false calls / 16 | USTA forehands missed / 5 | USTA backhands missed / 5 | USTA serves missed / 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GridTrackNet retrain | 15 | 12 | 3 | 2 | 1 | 2 | 0 |
| Dec 3 fused GRU, TrackNet | 10 | 11 | 8 | 4 | 2 | 2 | 0 |

The GridTrackNet release trades five more forehand errors for five fewer serve errors on the frozen windows. On USTA Night it gains one forehand and makes one fewer false call. Both differences are small for a single five-minute passage. [Experiment note](2026-12-06-gridtracknet-retrain.md)

## Adding a result

1. Select checkpoints and decoder settings on validation recordings only. Never tune on either benchmark.
2. Score both benchmarks with the commands in their READMEs (linked above). Frozen windows: `python3 -m model.training.locked_benchmark score <predictions.json>`. USTA Night with the released detector: `uv run python -m model.training.run_continuous_benchmark > run.json`. Save the submission, score and runtime report under `outputs/runs/<name>/`.
3. Add a row to **Results** with the checkpoint and the measured numbers. If it is the active candidate, replace the by-class rows and keep one short dated note (`YYYY-MM-DD-<name>.md`) beside this file with the training recipe, hashes and links to `outputs/runs/<name>/`.
4. When a candidate is released or dropped, update its status and delete its note. Git history keeps the old write-ups.

For changes meant to keep results identical (decoding, preprocessing, runtime speedups), follow the [optimization validation procedure](../../AGENTS.md#optimization-regression-instructions) and add a speed row only after outputs match.

# Model performance

How accurate the Stroke GRU is, and how fast the Python pipeline runs. Browser numbers are in the [demo performance page](../demo/PERFORMANCE.md).

## Benchmarks

Every generation is scored on the same two fixed benchmarks, so rows are directly comparable. Their recording groups, including later cuts and re-encodes, are reserved for evaluation. Checkpoints and decoder settings are chosen on separate validation recordings.

- **Frozen windows** measure classification: 740 two-second windows centered on labeled strokes (307 forehand, 237 backhand, 180 serve, 16 `no_shot`) from seven reserved recordings. The model's top class is compared with the label, and a window that can't be tracked counts as a miss.
- **USTA Night** measures detection on uninterrupted play: 35:00–40:00 of a USTA 4.5 singles match, through rallies, ball retrieval and a change of ends. An independent review found 14 near-player strokes (5 forehand, 5 backhand, 4 serve) in 295.5 reviewed seconds. A detection matches a reference stroke within 1.25 s. A wrong-class call counts as both a miss and a false positive.

The released scores below come from the December 6 experiment's own feature extractor (PyTorch trackers, FFmpeg decoding). The shipped ONNX pipeline reproduces the experiment's predictions on the 8 frozen windows it was spot-checked on, but has not been scored on either full benchmark.

## Classification accuracy

| Model | Status | Correct / 740 | Accuracy | Tracking failures |
| --- | --- | ---: | ---: | ---: |
| December 6 GridTrackNet GRU | **Released** | **707** | **95.5%** | 1 |
| December 3 fused GRU, TrackNet | Retired | 706 | 95.4% | 1 |
| No-shot pilot, fused (2026-11-30) | Retired | 622 | 84.1% | 1 |
| Antoine Tennis RNN (pretrained) | Retired | 254 | 34.3% | 327 |

Errors by class, current and previous release:

| Model | Forehand errors / 307 | Backhand errors / 237 | Serve errors / 180 | Background false calls / 16 |
| --- | ---: | ---: | ---: | ---: |
| December 6 GridTrackNet GRU | 15 | 12 | 3 | 2 |
| December 3 fused GRU, TrackNet | 10 | 11 | 8 | 4 |

The December 6 release trades five more forehand errors for five fewer serve errors.

## Detection on continuous play

| Model | Correct / 14 | Missed | False positives | Precision | Recall | False calls / reviewed min | Misses without tracking |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| December 6 GridTrackNet GRU | **11** | 3 | **13** | **45.8%** | **78.6%** | **2.64** | 0 |
| December 3 fused GRU, TrackNet | 10 | 4 | 14 | 41.7% | 71.4% | 2.84 | 0 |

Missed strokes by class: the release missed 1 of 5 forehands, 2 of 5 backhands and no serves; the December 3 model missed 2 forehands, 2 backhands and no serves. Most false positives are extra calls between points, not wrong classes: the release made 1 wrong-class call and 12 extra calls. With 14 reference strokes in one passage, a difference of one stroke is within noise. Older generations were not scored on USTA Night.

[Experiment note with confusion matrices](experiments/2026-12-06-gridtracknet-retrain.md)

## Speed

The Python CLI runs the four ONNX models with ONNX Runtime on the CPU. Speed is video time divided by processing time, so 0.15× means a minute of video takes about 6.7 minutes.

| Model and pipeline | Hardware | Video | Time | Speed |
| --- | --- | ---: | ---: | ---: |
| December 6 GridTrackNet release, ONNX on CPU | — | — | not measured | — |
| December 3 release, ONNX on CPU | Intel i7-9750H, 6 cores | 20 s | 15 min 43 s | 0.021× |
| December 3 release, PyTorch trackers on Apple MPS, CPU classifier | Apple M3, 8 GiB | 302 s (USTA Night) | 34 min 13 s | 0.147× |

The Intel time includes loading the models and is the mean of three runs on a thermally throttled laptop. The M3 time excludes model loading. An unmerged branch, `claude/perf-python-lossless-4687f7`, makes the ONNX pipeline about 3% faster with bit-identical outputs.

## Where the time goes

The Python pipeline has no measured stage profile yet. The 20-second Intel run spent about 1.5 s per frame, almost all of it inside the three tracking models, and removing tens of milliseconds of resizing and decoding per frame changed the total by under 1%. Per-model times were not recorded. The browser profile of the same release models, on the same Intel laptop, is the best current guide: pose tracking 36%, racket tracking 26%, ball tracking 15%, and the stroke classifier under 1%. [Browser profile](../demo/PERFORMANCE.md#where-the-time-goes)

## Adding a result

1. Select checkpoints and decoder settings on validation recordings only. Never tune on either benchmark.
2. Score both benchmarks. Frozen windows: `python3 -m model.training.locked_benchmark score <predictions.json>`. USTA Night with the released detector: `uv run python -m model.training.run_continuous_benchmark > run.json`. Save the submission, score and runtime report under `outputs/runs/<name>/`.
3. Add a row to each table above, with the hardware and runtime for any speed row. For an active candidate, replace the by-class rows and add a dated note in [`experiments/`](experiments/README.md). When a candidate is released or dropped, update its status here and delete its note.
4. For changes meant to leave results unchanged, such as decoding or runtime speedups, follow the [validation procedure for inference changes](../AGENTS.md#optimization-regression-instructions) and add a speed row only after outputs match.

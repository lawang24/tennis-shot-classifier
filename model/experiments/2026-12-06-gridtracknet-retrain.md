# GridTrackNet retraining of the December 3 four-class Stroke GRU

The retrained GRU with GridTrackNet classified **707 of 740 frozen windows** correctly, one more than the release. On the five-minute USTA Night passage it correctly called **11 of 14 strokes** and made **13 false calls**, compared with 10 correct and 14 false calls for the release. The retrained checkpoint also found 11 strokes with the original TrackNet features, with 12 false calls. The net gain came from a forehand at 36:36.4 that the release misclassified. The retrained pair also recovered one backhand and missed a different backhand that the release had called correctly.

[Published experimental checkpoint](../../trained-models/gridtracknet-four-class-20261206/joints_ball_racket.pt) · [Verified comparison and confusion matrices](../../outputs/runs/gridtracknet-four-class-20261206/comparison.json) · [Continuous event ledgers](../../outputs/runs/gridtracknet-four-class-20261206/usta-night/comparison.json)

## Centered classification

The experiment scored both checkpoints on both feature sets. The error columns below count frozen windows whose reference stroke failed to receive its correct class, including calls of another stroke. Background false calls count tracked `no_shot` windows classified as a stroke.

| Checkpoint | Ball features | Validation correct / 658 | Frozen correct / 740 | Forehand errors / 307 | Backhand errors / 237 | Serve errors / 180 | Background false calls / 16 | Frozen tracking failures |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | TrackNet | 631 | 706 | 10 | 11 | 8 | 4 | 1 |
| Release | GridTrackNet | 631 | 707 | 9 | 12 | 6 | 5 | 1 |
| Retrained | TrackNet | 631 | 701 | 21 | 12 | 4 | 1 | 1 |
| Retrained | GridTrackNet | 634 | 707 | 15 | 12 | 3 | 2 | 1 |

Relative to the release pair, the retrained GridTrackNet pair recovered five more serves and correctly rejected two more background windows. It classified five fewer forehands and one fewer backhand correctly. The same background window lacked valid tracking in all four comparisons. All 658 validation windows had tracking. [Frozen predictions and matrices](../../outputs/runs/gridtracknet-four-class-20261206/frozen-740/test-comparison.json) · [Validation matrices](../../outputs/runs/gridtracknet-four-class-20261206/validation-comparison.json)

## Continuous detection on USTA Night

The passage covers 35:00–40:00, with 295.534 reviewed seconds after uncertain intervals are excluded. All four runs used confidence 0.95 and a 1.5-second minimum gap. A wrong-class call counts as a missed reference stroke and a false positive. Tracking failures count missed references without a valid classification center within 0.5 seconds.

| Checkpoint | Ball features | Correct / 14 | Forehands missed / 5 | Backhands missed / 5 | Serves missed / 4 | False positives | False calls / reviewed min | Tracking failures |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | TrackNet | 10 | 2 | 2 | 0 | 14 | 2.84 | 0 |
| Release | GridTrackNet | 10 | 2 | 2 | 0 | 13 | 2.64 | 0 |
| Retrained | TrackNet | 11 | 1 | 2 | 0 | 12 | 2.44 | 0 |
| Retrained | GridTrackNet | 11 | 1 | 2 | 0 | 13 | 2.64 | 0 |

The release pair made three wrong-class calls and 11 extra calls. The retrained GridTrackNet pair made one wrong-class call and 12 extra calls. Its precision was 45.8% and recall was 78.6%, compared with 41.7% and 71.4% for the release. Both feature streams gave the retrained GRU the same class-level recall on this single passage. The release replay reproduced the archived event times, event labels and valid window centers. [Benchmark rules and reference](../../datasets/continuous_benchmarks/README.md)

## Training and verification

The saved December 3 selection supplied 4,533 training and 658 validation windows. The original eligibility filter retained 4,479 training windows and all 658 validation windows. The holdout-isolation check passed before fitting. Both trainers used the same ordered examples, four labels, 75-input GRU, seed 1234, batch size 32, AdamW settings and two CPU threads. Validation macro-F1 selected epoch 23 for GridTrackNet (0.9553) and epoch 25 for the release (0.9354). The initial experimental fit used seven CPU threads after pose extraction. Refitting with the release's two threads produced a byte-identical checkpoint, and all evaluations were repeated. [Training record](../../outputs/runs/gridtracknet-four-class-20261206/gru/results.json)

The MPS extractor used five consecutive BGR frames as a float32 `[1,15,432,768]` tensor and a 0.5 grid-confidence cutoff. It reproduced all 15 decoded WebGPU reference positions across three batches. Across all 5,931 centered windows, the feature audit verified the original poses, normalization masks, racket channels, labels and timestamps. On the frozen set, GridTrackNet supplied normalized ball features at 35,626 of 42,217 valid player samples, compared with 32,512 for TrackNet. These counts measure availability, including repeated samples across windows. [Feature recipe and hashes](../../outputs/runs/gridtracknet-four-class-20261206/feature-recipe.json) · [WebGPU parity](../../outputs/runs/gridtracknet-four-class-20261206/browser-parity.json)

Independent verification recomputed the eight centered confusion matrices from saved scores, rescored all four continuous submissions, and checked the published checkpoint against the run copy. The continuous comparison took 2,528.9 seconds in the combined four-way replay on the local Apple M3, using MPS trackers and CPU classification.

| Artifact | SHA-256 |
| --- | --- |
| Release checkpoint | `0a778d72185d40eaed45ffbc781c4a2e0bb07aac9a2aae1bc7fc87436f1f920a` |
| Experimental checkpoint | `2925ecaf204bf5022d43270b47885dcc9f357d57b044986d699541488d81ccab` |
| Training manifest | `06f2768c08f09de0833cca492bab95383b6799eb226ae924ca9f9d2852d91ff4` |

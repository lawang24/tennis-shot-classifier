# Stroke GRU no-shot pilot

Two GRUs learned a fourth output, `no_shot`, alongside forehand, backhand and serve. The training data combines v3 stroke windows with reviewed background windows. The experiment uses the v3 feature extractor, recording splits and training code. The continuous decoder skips a window when `no_shot` wins. The checkpoint determines class order. [Run directory](../../../outputs/runs/no-shot-pilot-20261130/) · [Dataset manifest](../../../datasets/dataset-manifests/archive-no-shot-pilot/manifest.json) · [Checkpoints and training history](../../../outputs/runs/no-shot-pilot-20261130/candidate/gru/)

## Training examples

Three GPT-6.2 Sol reviewers at medium reasoning inspected original footage with surrounding context. Reviewers recorded the observable reason for each accepted window without seeing the model scores. A positive requires a near-player groundstroke after a bounce or a serve that starts a point. The first review of 386 disjoint candidate windows found 116 clear negatives, 42 with stroke overlap, 200 unresolved and 28 with tracking failures. A second pass through footage added 152 clear negatives. All 268 training candidates came from five v3 training recordings. A separate review supplied 21 validation negatives from two validation recordings. These labels are AI reviews. [Window evidence and verdicts](../../../outputs/runs/no-shot-pilot-20261130/review/) · [Accepted labels and provenance](../../../datasets/dataset-manifests/archive-no-shot-pilot/no-shot-reviews.json)

Of the 268 training candidates, 10 overlapped an existing labeled contact and 70 more had fewer than 30 of 60 frames with valid normalized poses. The remaining 188 entered training. Six of those 188 had drawn a stroke score above 98% from at least one v3 checkpoint. The pilot therefore contains relatively few examples of the high-confidence false alarms it was intended to address. Two additional recordings were excluded after the tracker followed a nonplayer. [Selection audit](../../../outputs/runs/no-shot-pilot-20261130/negative-selection.json) · [Tracking evidence](../../../outputs/runs/no-shot-pilot-20261130/tracking/)

| Split | Forehand | Backhand | Serve | No shot |
| --- | ---: | ---: | ---: | ---: |
| Train | 584 | 436 | 233 | 188 |
| Validation | 177 | 105 | 67 | 21 |
| Centered test | 142 | 123 | 40 | 0 |

Both checkpoints trained with seed 1234 and class-weighted cross entropy on 1,441 windows. Each window contains 60 samples at 30 Hz. The joints-only GRU receives 68 pose features with the seven object features zeroed. The fused GRU also receives ball and racket features. The run reuses 1,602 v3 train and validation positive feature files by hard link. Checkpoint selection used four-class validation macro-F1 on 370 windows, breaking ties with validation loss. The same 21 validation negatives come from the passages used to tune the decoder. [Feature recipe and hashes](../../../outputs/runs/no-shot-pilot-20261130/candidate/export.json) · [Training code](../../../outputs/runs/stroke-gru-v3-20261129/snapshot/training/stroke_gru_v1/train.py)

## Centered-window evaluation

| Checkpoint | Validation macro-F1 | Reviewed validation negatives recognized | Correct on 305 held-out strokes | Wrong stroke | Predicted no shot |
| --- | ---: | ---: | ---: | ---: | ---: |
| V3 joints | — | — | 263 | 42 | — |
| Four-class joints | 0.892 | 19/21 | 243 | 50 | 12 |
| V3 joints, ball and racket | — | — | 258 | 47 | — |
| Four-class joints, ball and racket | 0.861 | 17/21 | 242 | 48 | 15 |

All 305 held-out windows had usable tracking. Each window was centered on an AI-labeled stroke and scored by its highest-probability class. The joints checkpoint trained in 9.2 seconds, and the fused checkpoint trained in 6.1 seconds. [Held-out window predictions](../../../outputs/runs/no-shot-pilot-20261130/centered-held-out.json) · [Validation confusion matrices](../../../outputs/runs/no-shot-pilot-20261130/candidate/gru/results.json)

## Six-minute demo

The existing visual review of `long_demo_36-42.mov` counted 18 forehands and 19 backhands. Replaying the continuous pose trace reproduced the saved v3 scores. The table compares the two fused checkpoints at identical decoder settings. A contact can match one prediction within 1.25 seconds. “Extra” means an unmatched prediction outside a visually inconclusive interval. The demo motivated the experiment and serves as a diagnostic clip. [Equal-setting controls](../../../outputs/runs/no-shot-pilot-20261130/long-demo-equal-settings.json) · [Matches for all models at their validation-selected settings](../../../outputs/runs/no-shot-pilot-20261130/long-demo-diagnostic.json)

| Fused checkpoint, two-second gap | Forehands found / 18 | Backhands found / 19 | Wrong class | Extra | Unscored calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| V3, 98% | 10 | 0 | 0 | 0 | 0 |
| Four-class, 98% | 0 | 12 | 0 | 0 | 0 |
| V3, 95% | 18 | 7 | 2 | 27 | 2 |
| Four-class, 95% | 18 | 19 | 0 | 7 | 1 |
| Pretrained Antoine, stock 98% | 18 | 14 | 1 | 9 | 1 |

At 95% the four-class fused checkpoint emitted 26 forehands and 19 backhands. All eight calls beyond the visually confirmed 37 were forehands. The model with the fourth class still overcounts forehands on this recording.

## Held-out continuous video

Reviewers marked 19 strokes in three validation passages totaling 103 seconds. For each GRU, a grid search selected the threshold and suppression gap maximizing the lower of forehand and backhand recall, then the sum of those recalls, then minimizing false calls per reviewed minute. Further ties favored serve recall, a higher threshold and a longer gap. Antoine used its pretrained model and stock settings. The settings file was written before scoring the test references. [Locked settings and weight hashes](../../../outputs/runs/no-shot-pilot-20261130/validation-settings.json) · [Validation sweep](../../../outputs/runs/no-shot-pilot-20261130/validation-sweep.json)

Two passages from separate test matches contained 14 visually confirmed strokes over 82 seconds of footage. Excluding inconclusive intervals left 70.3 seconds for counting false calls. The scorer matched predicted events to contacts by time, one to one, with a 1.25-second tolerance. A wrong-class event contributes one false call and misses the correct stroke. Tracking coverage counts a classified window within half a second of the reference contact. [Event-level outcomes](../../../outputs/runs/no-shot-pilot-20261130/held-out-events.json) · [Scores and window times](../../../outputs/runs/no-shot-pilot-20261130/passages/scores/)

| Checkpoint | Threshold / gap | FH / 5 | BH / 6 | Serve / 3 | Missed, tracking present | Missed, no tracking | Wrong class | Extra | False calls/min |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pretrained Antoine | 98% / 2 s | 2 | 1 | 3 | 4 | 4 | 0 | 0 | 0.00 |
| V3 joints | 95% / 0.65 s | 5 | 6 | 3 | 0 | 0 | 0 | 16 | 13.66 |
| Four-class joints | 70% / 1.5 s | 5 | 3 | 3 | 1 | 0 | 2 | 6 | 6.83 |
| V3 fused | 80% / 2 s | 4 | 3 | 3 | 3 | 0 | 1 | 9 | 8.53 |
| Four-class fused | 95% / 2 s | 4 | 5 | 3 | 2 | 0 | 0 | 1 | 0.85 |

At a common 95% threshold and two-second gap, v3 fused found 8/14 with one wrong class and three extra calls. Four-class fused found 12/14 with one extra call. At the original 98% and two-second gap, v3 fused found 2/14 and four-class fused found 4/14. Neither emitted a scored extra call at 98%. The small number of test events limits how precisely these rates can be estimated. [Matched 95% controls](../../../outputs/runs/no-shot-pilot-20261130/held-out-equal-95.json) · [Matched 98% controls](../../../outputs/runs/no-shot-pilot-20261130/held-out-events.json)

## Human-reviewed frozen clips

The shared `forehand-backhand-positives-v1` scorer evaluated all 20 clips, with a fresh tracking sequence for each. Human `unsure` and `no_shot` count as negatives. Each detected positive class counts on a mixed clip. The evaluation used a zero-miss criterion for forehands and backhands. The browser baseline used headless Chrome. The candidate GRUs and native pretrained Antoine ran locally in Python. [Browser output and identity](../../../outputs/runs/no-shot-pilot-20261130/browser-frozen.json)

| Checkpoint | FH / 5 | BH / 2 | FH false positives | BH false positives | Exact clip labels / 20 | Zero-window clips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Browser baseline | 5 | 2 | 0 | 0 | 20 | 6 |
| Pretrained Antoine, native | 5 | 1 | 0 | 0 | 19 | 6 |
| V3 joints | 5 | 2 | 6 | 3 | 12 | 3 |
| Four-class joints | 5 | 2 | 5 | 5 | 14 | 3 |
| V3 fused | 4 | 2 | 2 | 8 | 9 | 3 |
| Four-class fused | 3 | 2 | 0 | 1 | 17 | 3 |

Four-class fused missed two forehands, each with 61 classified windows. On `clip-016`, the highest forehand score was 93.57%, below the locked 95% threshold. On `clip-019`, forehand peaked at 62.45% and `no_shot` reached 97.46%. The single false positive was a backhand on `clip-002` at 95.14%. Any-groundstroke recall was 5/7, with 100% forehand precision and 67% backhand precision. Four-class joints retained all seven positives with 50% forehand precision and 29% backhand precision. Its ten false-positive class detections spanned six clips. [Fused confusion matrix and clip IDs](../../../outputs/runs/no-shot-pilot-20261130/frozen-four_joints_ball_racket-metrics.json) · [Joints-only confusion matrix and clip IDs](../../../outputs/runs/no-shot-pilot-20261130/frozen-four_joints-metrics.json)

The GRUs produced zero classified windows on three negative clips. Two lacked usable pose tracking (`clip-008`, `clip-012`). The third (`clip-017`) contained 58 frames, shorter than a 60-frame GRU input. All three remained in the denominator.

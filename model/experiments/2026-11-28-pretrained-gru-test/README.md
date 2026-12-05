# Pretrained Tennis RNN on the stroke-classifier-v2 test set

With a required stroke peak above 98%, the pretrained detector identified the correct stroke in 3 of 97 human-labeled clips and 107 of 203 AI-labeled clips. The earlier test that averaged window probabilities and always chose a stroke when tracking succeeded got 21 and 148 correct, respectively.

| Model | Human correct / 97 | Human macro-F1 | AI correct / 203 | AI macro-F1 | All correct / 300 | All macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pretrained Tennis RNN, detector peak >98% | 3 | .045 | 107 | .670 | 110 | .505 |
| Trained joints | 38 | .314 | 166 | .816 | 204 | .656 |
| Trained joints + ball + racket | 40 | .327 | 160 | .794 | 200 | .646 |

Of the 97 human clips, 56 lacked a fully tracked window, 37 had tracking but no qualifying stroke, and 4 produced a detection. Of those 4, the detector got 2 forehands and 1 backhand right and called 1 forehand a backhand. Across all 300 clips, 19 detections had the wrong stroke class, 89 had tracking but no qualifying stroke, and 82 lacked a fully tracked window.

The 97 human annotations come from two Turin recordings. The remaining 203 annotations come from Tennis RNN proposals with AI spot review, so agreement with them partly measures agreement with the proposal generator. Every test clip contains a labeled stroke. Measuring false alarms during background play requires footage labeled for that purpose. The two trained models use their original three-way clip decisions and always pick a stroke.

## Method

The prior [held-out result](../../../outputs/runs/stroke-gru-v2-20261125/held-out/results.json) and the [original v2 manifest](../../../outputs/dataset-layout-history/before-match-folders/datasets/stroke-classifier-v2/manifest.json) share SHA-256 manifest identity `626873f518f6e81d1185cbf06ec523cf46c8ecb5353f0cc275191cfc48b48c48`. We verified clip identities, source video hashes, both pretrained weights and decoded frame timestamps. We recomputed the trained models' reported accuracies and macro-F1 from their saved predictions.

The pretrained run used the Python MoveNet tracker and Tennis RNN at revision `fc7b383`, default right handedness, unmirrored native-resolution frames and minimum player height 0.2. Tracking restarted for each 60-frame example. Using the saved source frame times, the GRU scored every fully tracked 30-frame subwindow.

We replayed the saved full-precision scores through the [video event decoder](../../../demo/events/events.py). A window qualifies when forehand, backhand or serve wins with a probability strictly greater than 0.98. The decoder keeps the strongest peak within its two-second gap. All window centers in a clip lie within one second, so each clip can produce at most one detection. For this three-stroke comparison, the decoder's serve-like `unknown` event counts as a serve prediction. All clips, including those with zero detections, stay in the denominator.

Two clips had different stroke classes cross 98%. In both cases forehand crossed first and matched the label, but a later backhand or serve scored higher. Taking the first qualifying window within each clip gives 4/97 human and 108/203 AI correct (112/300 overall).

## Local evidence

From the repository root, reproduce the peak results using the saved scores.

```sh
PYTHONPATH=. .venv/bin/python model/experiments/2026-11-28-pretrained-gru-test/score_detector.py
```

The [detector results](../../../outputs/runs/pretrained-gru-v2-test-20261128/detector-peak-98.json) contain the emitted event and clip-relative time, predicted and expected class, and summary metrics by recording and label origin. The [original inference script](../../../outputs/runs/pretrained-gru-v2-test-20261128/evaluate.py) produced the [raw window scores](../../../outputs/runs/pretrained-gru-v2-test-20261128/predictions.json). The [earlier comparison](../../../outputs/runs/pretrained-gru-v2-test-20261128/comparison.json) records the averaged-window results.

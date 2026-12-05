# Validating inference changes

Use the held-out classifier windows and reviewed continuous passages for model evaluation. Record the manifest hash, checkpoint hashes, input footage, runtime, and settings for each run. Select thresholds and suppression gaps on validation data before scoring test passages. Report the centered-window confusion matrix and tracking coverage. For continuous video, report missed strokes by class and false calls per reviewed minute. [Training and held-out evaluation](../model/training/README.md#training-runs)

For comparisons across generations, use the same frozen membership of the [permanent AI test set](../datasets/frozen_benchmark/README.md) for both models. Its frozen window and passage definitions can be scored independently of the current training dataset.

## Equivalent optimizations

1. Work in an isolated checkout. Record the actual baseline source, including local edits, dependency lock, and model weights. Run the baseline and candidate with identical settings and inputs.
2. For changes intended to preserve inference, compare sampled times, full input tensor hashes, poses, crops, tracking validity, complete score vectors, and emitted events. Exercise continuous video so crop and sequence state carry across windows. For decoder work, identify which decoder handled each input and check fallback and cancellation.
3. Measure speed separately after verifying correctness. Use the same machine and runtime, warm up both versions, and alternate their order. Record the tested footage, runtime and limitations.

Preserve versioned data, raw labels and previous run outputs. Merging or deploying an optimization requires explicit authorization.

# Demo performance

How accurate and how fast the browser demo is. Model accuracy on the benchmarks, and Python speed, are on the [model performance page](../model/PERFORMANCE.md).

## Accuracy

The browser runs the released model, so its expected accuracy is the model's: 707 of 740 frozen windows (95.5%), and on USTA Night 11 of 14 strokes with 13 false positives (45.8% precision, 78.6% recall). The browser itself has not been scored on either benchmark.

What has been checked is how closely the browser matches Python:

| Check | Result |
| --- | --- |
| Classifier: ONNX scores vs the training PyTorch scores, on 658 validation and 740 frozen windows | Largest difference 1.8 × 10⁻⁶; same top class on every window |
| GridTrackNet on WebGPU vs reference outputs, on saved inputs | Largest difference 2.5 × 10⁻⁶ |
| Ball positions on a 35-second clip, browser vs Python (1,055 samples) | Browser found the ball in 501 samples, Python in 544. Where both found it (455 samples), the median distance was 2 px; 29 differed by more than 50 px. |
| Detected strokes on the same 35-second clip | Browser 5, Python 6. All 5 browser strokes match a Python stroke of the same class within 0.43 s. Python's extra backhand scored 0.9513, just over the 0.95 threshold. |

The ball and stroke differences come from decoding, not the models: the clip is HDR, and WebCodecs and OpenCV turn it into slightly different pixels. Strokes whose top score sits near the 0.95 threshold can therefore appear in one runtime and not the other. These checks are summarized in the release commit (`a3965a9`); the full report is local, at `outputs/runs/gridtracknet-default-20261208/REPORT.md`.

## Speed

| Build | Hardware and browser | Video | Time | Speed |
| --- | --- | ---: | ---: | ---: |
| December 6 GridTrackNet release (December 8 run) | Intel i7-9750H MacBook Pro, AMD Radeon GPU (WebGPU), Claude desktop browser pane | 30 s | 3 min 51 s | 0.13× |
| December 3 release, TrackNet (December 5 run) | Apple M3, 8 GiB, embedded Chromium 158 | 30 s | 7 min 19 s | 0.068× |

Speed is video time divided by processing time, so 0.13× means a minute of video takes about 7.7 minutes. Both are single runs on the same 30-second, 1080p, 30 fps clip. The December 8 run was in a hidden browser pane, which can be throttled, so treat its total as provisional. The two rows use different hardware and are not directly comparable.

## Where the time goes

Stage times from the December 8 run, measured with timers inside the worker:

| Stage | Time | Share | Median per call |
| --- | ---: | ---: | ---: |
| Near-player pose (960-pixel letterbox, every frame) | 82.2 s | 35.6% | 91.8 ms |
| Racket detection and segmentation (640-pixel crop) | 60.1 s | 26.0% | 66.7 ms |
| Ball tracking (GridTrackNet, once per five frames) | 34.6 s | 15.0% | 187.1 ms |
| Reading canvas pixels and resizing frames | 30.9 s | 13.4% | 31.6 ms |
| Copying GridTrackNet inputs and sample frames | 10.6 s | 4.6% | 11.4 ms |
| Racket gap recovery (optical flow) | 5.3 s | 2.3% | — |
| Grayscale frames | 3.6 s | 1.6% | 4.1 ms |
| Starting the worker and model sessions | 2.0 s | 0.9% | — |
| Stroke windows and classifier | 0.4 s | 0.2% | 0.3 ms per classifier call |

Model calls take 65% of the time. The other 35% is CPU work on the worker thread, which currently runs one step at a time between model calls. Pose and racket tracking together take 62%, so they are where speedups matter most. Even if ball tracking cost nothing, the run would still take about 6.5 times as long as the video.

In the December 3 build, the TrackNet ball tracker took 76% of the time, and a WebGPU bug in the stable ONNX Runtime Web release left the ball detected in only 6 of 900 frames. The pinned development build of ONNX Runtime Web fixed the bug, and GridTrackNet, which runs once per five frames, cut ball tracking to 15% of the time. [Runtime pin](README.md#how-the-browser-runs-the-model)

## Measuring

The profiling harness is local, under the Git-ignored `experiments/browser-profile/`. It runs the production **Analyze video** flow on the first 900 frames of `inputs/small-clip-normalized.mp4`, with and without stage timers. Record the hardware, browser and whether the page was visible with each run. Before changing decoding, tracking, preprocessing or the runtime, follow the [validation procedure for inference changes](../AGENTS.md#optimization-regression-instructions).

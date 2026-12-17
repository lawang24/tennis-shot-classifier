# Browser demo

The [demo](https://tennisshots.net/) finds the near player's forehands, backhands and serves in a video you open. The video stays on your device; tracking and classification run in a Web Worker in the page. The demo uses the same released model as the Python CLI. How the model was built and evaluated is in the [model guide](../model/README.md).

## Use the demo

1. **Choose the near player's racket hand.** For left-handed players, the demo reflects the classifier input so that it matches the right-handed training data. The overlay and timeline still show the original footage.
2. **Tick Mirrored video** only if the recording itself is horizontally flipped. This setting is separate from the racket hand.
3. **Open a video.** Analysis starts right away. The stroke counts and the window probability chart update as each part of the video is processed. **Cancel** stops the analysis.
4. **Review the strokes.** Each detected stroke is listed with its time; click one to jump to it in the video. **Show features** draws the tracked pose, ball and racket over the video.
5. **Download results** saves a JSON report, described [below](#results-file).

The demo works best with footage filmed from behind the near player. The model only counts the near player's groundstrokes after the bounce and the serves that start points; volleys, overheads and the far player's shots are out of scope.

## How the browser runs the model

The browser and the Python CLI run the same pipeline: sample frames at 30 per second, track the player, ball and racket, classify each two-second window, and turn the scores into strokes. They load the same four ONNX files and read the window format from the [model spec](../tennis_shot_classifier/_inference/spec.json) and the classes and settings from the [release manifest](../tennis_shot_classifier/assets/manifest.json). Only the video decoder and the inference libraries differ.

1. **Decode.** Mediabunny reads the file and WebCodecs decodes it. If the browser can't decode the track, the demo falls back to seeking a `<video>` element to each native frame. Frames are resampled onto a 30-per-second grid, so a lower frame rate repeats frames. [source.js](pipeline/fused/source.js)
2. **Track.** The worker scales each frame to 1920×1080. YOLO26s pose finds the near player in a 960-pixel letterbox. GridTrackNet locates the ball once per group of five native frames. YOLO26n segmentation finds the racket in a 640-pixel crop around the player; OpenCV.js optical flow fills racket gaps of 2–9 samples. [worker.js](pipeline/fused/worker.js) · [vision.js](pipeline/fused/vision.js) · [racket.js](pipeline/fused/racket.js) · [flow.js](pipeline/fused/flow.js)
3. **Classify.** Each 60-sample window is packed into 60 × 75 values, reflected for a left-handed player, and scored by the Stroke GRU. The score is timestamped at the window center. Windows without pose tracking are skipped. [window.js](pipeline/fused/window.js)
4. **Detect strokes.** The [event detector](events/README.md) keeps one peak per confident run and merges peaks less than 1.5 s apart.

The trackers run on WebGPU through ONNX Runtime Web when the browser supports it, and fall back to WebAssembly. The small classifier always runs on WebAssembly. [runtime.js](pipeline/fused/runtime.js)

`onnxruntime-web` is pinned to the development build `1.33.0-dev.20261112-74f861c52`. Stable releases up to 1.31.1 misread GridTrackNet's 15-channel input on WebGPU (fixed in [microsoft/onnxruntime#33432](https://github.com/microsoft/onnxruntime/issues/33432)), which leaves the ball almost entirely undetected. Keep the pin until a stable 1.32.0 or later is on npm.

### Differences from the Python CLI

| | Browser | Python CLI |
| --- | --- | --- |
| Video decoding | WebCodecs, with `<video>` seeking as a fallback | OpenCV |
| Inference | ONNX Runtime Web: WebGPU or WebAssembly for the trackers, WebAssembly for the classifier | ONNX Runtime on CPU |
| Racket post-processing | OpenCV.js | OpenCV |
| Left-handed players | Racket-hand option | Not available |
| Output | Strokes plus every window's probabilities and tracking | Strokes; `--save` adds probabilities and tracking |

Decoded pixels and tracker outputs can differ slightly between the two, so the window probabilities for a video can differ too. Given the same probabilities, both return the same strokes at the same times. [Python pipeline](../tennis_shot_classifier/_inference/video.py) · [CLI output](../model/README.md#run-the-model-on-a-video)

## Results file

**Download results** saves `<video name>-predictions.json`.

| Field | Meaning |
| --- | --- |
| `source` | File name of the analyzed video |
| `leftHanded`, `mirrored` | The options used for the run |
| `model`, `checkpoint`, `classes` | Model name, released checkpoint SHA-256 and class order, from the release manifest |
| `duration` | Video duration analyzed, in seconds |
| `classifiedWindows` | Number of windows with pose tracking that received a score |
| `samples` | Every scored window: center `time` and `scores` in `classes` order |
| `poses` | One row per sample at 30 per second: `time` and the tracked `joints`, `ball` and `racket` |
| `events` | Detected strokes: `time`, `stroke`, `score`, and the playback interval `start`–`end` |

## Speed

The demo runs slower than real time: in one provisional December 8 run, a 30-second clip took 3 min 51 s on an Intel MacBook Pro. Pose and racket tracking take most of the time. The [demo performance page](PERFORMANCE.md) has the stage profile, the checks that the browser matches Python, and how to measure.

## Build and run locally

Run these commands from the repository root. You need Node.js and npm for the demo, and Python 3.10 or newer with uv for the model and the Python tests.

```sh
uv sync --locked
npm ci
npm run setup
npm run test:all
npm run build
```

`npm run setup` verifies the four ONNX files against the release manifest and stages them in `demo/public/runtime/stroke-gru/`, with the worker, OpenCV.js and ONNX Runtime Web. `npm run dev` and `npm run build` run setup automatically; the build copies the staged runtime into `dist/` for static hosting. `npm run preview` serves the production build. [Setup script](scripts/prepare-browser.mjs)

Pushes to `main` build the demo, run the browser tests and publish `dist/` to GitHub Pages. [Pages workflow](../.github/workflows/pages.yml)

The model files are produced by the [release step](../model/README.md#6-release) of the model guide.

## Code map

| Path | Contents |
| --- | --- |
| [`index.html`](index.html), [`app/`](app/) | Page, controls, overlay, live counts and results file |
| [`pipeline/fused/`](pipeline/fused/) | Browser pipeline: decoding, worker, trackers, window packing and runtime |
| [`events/`](events/README.md) | Event detection, shared by the browser and Python |
| [`pipeline/stroke_gru.py`](pipeline/stroke_gru.py), [`cli.py`](cli.py) | Python runner for research checkpoints. The released Python pipeline is in [`tennis_shot_classifier/`](../tennis_shot_classifier/). |
| [`scripts/`](scripts/) | Stages the model files and runtime for the browser; [`runtime-files.mjs`](scripts/runtime-files.mjs) is shared with the npm package |
| [`../packages/web/`](../packages/web/README.md) | The npm package: a library entry around [`analyze.js`](pipeline/fused/analyze.js) and an `install-runtime` command |

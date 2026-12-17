# tennis-shot-classifier

Find the near player's forehands, backhands and serves in a tennis video, entirely in the browser. The video never leaves the device: tracking and classification run in Web Workers with ONNX Runtime Web, on WebGPU when the browser has it and WebAssembly otherwise.

This package runs the same released model as the [hosted demo](https://lawang24.github.io/tennis-shot-classifier/). It works best on footage filmed from behind the near player. It counts the near player's groundstrokes after the bounce and the serves that start points; volleys, overheads and the far player's shots are out of scope.

## Install

```sh
npm install tennis-shot-classifier
npx tennis-shot-classifier install-runtime public/tennis-runtime
```

`install-runtime` copies the worker, OpenCV.js and ONNX Runtime Web into the folder, and downloads the five ONNX models (about 125 MB) from the commit that released them. Two of the models are [AGPL-3.0](#license). Each model is checked against the release manifest's SHA-256. Rerunning it skips models that are already installed and verified. Use `--models-dir <dir>` to copy the models from a local folder, or `--models-url <url>` to download them from your own host.

Serve that folder from the same origin as your page. Browsers only start workers from same-origin scripts. With Vite, a folder in `public/` works as is. Add it to `.gitignore` if you don't want the models in your repository.

## Use

```js
import {analyzeVideo} from 'tennis-shot-classifier';

const result = await analyzeVideo(file, {
  runtimeUrl: '/tennis-runtime/',
  leftHanded: false,
  onProgress: ({percent, message}) => console.log(Math.round(percent), message),
});

for (const {time, stroke, score} of result.events) console.log(time, stroke, score);
```

`analyzeVideo(video, options)` takes a `File` or `Blob` and must run on a page's main thread.

| Option | Meaning |
| --- | --- |
| `runtimeUrl` | Required. URL of the folder `install-runtime` filled |
| `leftHanded` | Reflect the classifier input for a left-handed near player. The results stay in the original footage's coordinates |
| `mirrored` | The recording itself is horizontally flipped. Separate from `leftHanded` |
| `signal` | An `AbortSignal` that cancels the analysis |
| `onProgress` | Called with `{message, percent, time, duration, samples, poses}` as the video is processed. `samples` and `poses` are the live arrays so far |
| `onFrame` | Called with each decoded `ImageBitmap` and its time. The bitmap is transferred right after the callback returns, so draw or copy it synchronously |
| `keepWarm` | Load fresh workers in the background after the run, so the next run starts at once. Default `false` |

Each run uses new workers, so no tracking state carries over between videos. `preloadRuntime({runtimeUrl})` starts loading the models before a video is chosen; the next `analyzeVideo` with the same `runtimeUrl` uses those workers. `releaseRuntime()` stops preloaded workers and frees their memory.

`detectStrokes(samples, duration, {threshold, minGap})` turns window scores into strokes again, so you can try other settings without re-analyzing. `model` holds the model name, checkpoint, class order and default settings.

## Results

The result has the same fields as the demo's **Download results** file.

| Field | Meaning |
| --- | --- |
| `source` | File name, when the input is a `File` |
| `leftHanded`, `mirrored` | The options used for the run |
| `model`, `checkpoint`, `classes` | Model name, released checkpoint SHA-256 and class order |
| `duration` | Video duration analyzed, in seconds |
| `classifiedWindows` | Number of windows with pose tracking that received a score |
| `samples` | Every scored two-second window: center `time` and `scores` in `classes` order |
| `poses` | One row per sample at 30 per second: `time`, `joints` (17 COCO keypoints as flat x, y, confidence), `ball` and `racket`, in 1920×1080 coordinates |
| `events` | Detected strokes: `id`, `time`, `stroke`, `score`, and the playback interval `start`–`end` |

TypeScript definitions are included.

## Speed and browser support

Analysis is slower than real time; a 30-second clip took a few minutes on a laptop in the demo's measurements. Pose and racket tracking take most of the time. [Browser performance](https://github.com/lawang24/tennis-shot-classifier/blob/main/demo/PERFORMANCE.md)

The library needs Web Workers, `OffscreenCanvas` and a browser that can decode the video. It uses WebCodecs when available and falls back to seeking a `<video>` element. It does not run in Node.js.

ONNX Runtime Web is vendored at the development build `1.33.0-dev.20261112-74f861c52`, because stable releases up to 1.31.1 misread the ball tracker's input on WebGPU.

## License

This package's code and the stroke classifier are MIT. `install-runtime` also downloads models made by others: the pose and racket models (`pose.onnx`, `pose-strip.onnx`, `racket.onnx`) are Ultralytics YOLO26 models under AGPL-3.0, and the ball tracker (`grid.onnx`) is GridTrackNet under MIT. The AGPL requires you to offer your source under the AGPL if you distribute an app built on those models or let people use a modified version over a network. Ultralytics sells a commercial license, or you can replace those models. This is a summary, not legal advice; see `THIRD_PARTY_NOTICES.md` and `LICENSES/AGPL-3.0.txt` in this package.

The runtime folder also includes OpenCV.js (Apache-2.0) and ONNX Runtime Web (MIT). [Source and model guide](https://github.com/lawang24/tennis-shot-classifier)

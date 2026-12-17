# Tennis Shot Classifier

Extract and classify your tennis shots from footage. 

This is intended to work on camera angle from behind the player, not requiring a fixed broadcast or camera angle (aerial, corner of court, etc.) Currently detects forehands, backhands, and serves. This can be used for further processing / applications built on top without retraining a model. 

[Try it here.](https://tennisshots.net/) All local, private, and free in the browser. No sign in or download required.


### Court Level
![The stroke counter records Fonseca’s serve and both forehands.](demo/media/alcaraz-fonseca-three-shots-readme.gif)

### Off-center
![The stroke counter records Nadal’s left-handed serve and his first forehand after the return.](demo/media/nadal-rune-readme.gif)

### Aerial View
![The overlay tracks the near player through two consecutive backhands.](demo/media/tiafoe-dimitrov-readme.gif)

**Original videos** · [Alcaraz vs. Fonseca](https://www.youtube.com/watch?v=5gj4iLvsQOo) (Tennis TV) · [Nadal vs. Rune](https://www.youtube.com/watch?v=bOW5C-0a5QQ) (Tennis Section) · [Tiafoe vs. Dimitrov](https://commons.wikimedia.org/wiki/File:2024_US_Open._Grigor_Dimitrov_vs._Frances_Tiafoe.webm) (Oleg Yunakov, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), cropped and trimmed with tracking overlay).

## Use it in your project

The Python package gives you each shot and the tracking behind it: the near player's joints, the ball and the racket in every frame. The models are included, and two of them are [AGPL-3.0](#license).

```sh
pip install "tennis-shot-classifier @ git+https://github.com/lawang24/tennis-shot-classifier@v0.1.0"
```

This needs Python 3.10 or later and Git, and runs on the CPU. The install takes about 370 MB, including dependencies. [Release notes](https://github.com/lawang24/tennis-shot-classifier/releases)

```python
from tennis_shot_classifier import analyze

result = analyze("match.mp4")
for shot in result.shots:
    print(shot.time, shot.stroke, shot.score)
```

Analysis is much slower than real time, so save the result and work from the file:

```python
from tennis_shot_classifier import Analysis

result.save("match.json")
result = Analysis.load("match.json")

more = result.find_shots(threshold=0.8)        # detect again without running the models
joints = result.frames[0].joints               # by name, or None if no player was found
arrays = result.to_numpy()                     # tracking as NumPy arrays
serve_probability = result.scores["serve"]     # one value per scored window
```

| | Contents |
| --- | --- |
| `result.shots` | `time`, `start`, `end`, `stroke` and `score` of each shot |
| `result.frames` | 30 per second: `time`, `source_frame`, `joints`, `player_box`, `ball`, `racket` |
| `result.scores` | `times`, `classes` and `probabilities` of every two-second window |
| `result.video`, `result.model` | Size, frame rate and duration; model name, checkpoint and recommended settings |

- **Positions** are pixels in the original video, measured from the top left. Anything not found is `None`. A racket position with `estimated=True` was filled in between detections.
- **Several videos:** create one `Analyzer()` and call `analyzer.analyze(path)` for each, so the models load once.
- **Options:** `mirrored=True` for horizontally flipped footage, `limit=30` for the first 30 seconds, and `on_progress=callback` for a fraction from 0 to 1.
- **Limits:** only the near player is tracked, and only forehands, backhands and serves are recognized. There is no court position, bounce detection or live camera support. Later models may add stroke types, so handle names you don't know.

Examples: [cut a clip of every shot](examples/highlights.py) · [compare wrist speed between swings](examples/wrist_speed.py)

### Command line

```sh
tennis-shot-classifier predict match.mp4 > predictions.json
tennis-shot-classifier predict match.mp4 --save match.json > predictions.json   # also keep the tracking
```

From a clone, run `uv sync --locked` first and put `uv run` before each command. [Output fields](model/README.md#run-the-model-on-a-video)

To run a different GRU checkpoint, work from a clone and use the Python environment containing its PyTorch and YOLO tracker dependencies. Pass the checkpoint and the matching tracker directory from its training run:

```sh
/path/to/tracker-env/bin/python -m demo.cli predict match.mp4 \
  --checkpoint trained-models/<run>/joints_ball_racket.pt \
  --trackers outputs/runs/<run>/trackers \
  --threshold 0.95 --min-gap 1.5 > predictions.json
```

A winning `no_shot` ends a stroke run. The threshold and minimum gap determine which peaks become events. [Event detection](demo/events/README.md) · [Accuracy and speed](model/PERFORMANCE.md)

### In a web page

The `tennis-shot-classifier` npm package runs the same models in the browser. The video stays on the device.

```sh
npm install tennis-shot-classifier
npx tennis-shot-classifier install-runtime public/tennis-runtime
```

```js
import {analyzeVideo} from 'tennis-shot-classifier';

const result = await analyzeVideo(file, {runtimeUrl: '/tennis-runtime/'});
for (const event of result.events) console.log(event.time, event.stroke, event.score);
```

`install-runtime` downloads and verifies the models (about 125 MB), including the two AGPL-3.0 ones. Serve the folder from your page's origin. [Package guide](packages/web/README.md)

## How it works

The documentation is split in two:

- **[Model](model/README.md):** how a video becomes strokes, and how the model was labeled, trained, evaluated and released. Also the full Python CLI reference. [Accuracy and Python speed](model/PERFORMANCE.md)
- **[Browser demo](demo/README.md):** how the demo runs the model in your browser, what the results file contains, current speed, and how to build and run it locally. [Browser accuracy checks and speed](demo/PERFORMANCE.md)

## License

This project's own code and stroke classifier are under the [MIT License](LICENSE). **The bundled pose and racket models are Ultralytics YOLO26, under [AGPL-3.0](LICENSES/AGPL-3.0.txt)**, which can require you to share your source code if you distribute software built on them. Check this before using the package in a closed-source product. The ball tracker, GridTrackNet, is MIT. [Details and notices](THIRD_PARTY_NOTICES.md)

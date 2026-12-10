# Tennis Shot Classifier

Extract and classify your tennis shots from footage. 

This is intended to work on camera angle from behind the player, not requiring a fixed broadcast or camera angle (aerial, corner of court, etc.) Currently detects forehands, backhands, and serves. This can be used for further processing / applications built on top without retraining a model. 

[Try it here.](https://lawang24.github.io/tennis-shot-classifier/) All local, private, and free in the browser. No sign in or download required.


### Court Level
![The stroke counter records Fonseca’s serve and both forehands.](demo/media/alcaraz-fonseca-three-shots-readme.gif)

### Off-center
![The stroke counter records Nadal’s left-handed serve and his first forehand after the return.](demo/media/nadal-rune-readme.gif)

### Aerial View
![The overlay tracks the near player through two consecutive backhands.](demo/media/tiafoe-dimitrov-readme.gif)

**Original videos** · [Alcaraz vs. Fonseca](https://www.youtube.com/watch?v=5gj4iLvsQOo) (Tennis TV) · [Nadal vs. Rune](https://www.youtube.com/watch?v=bOW5C-0a5QQ) (Tennis Section) · [Tiafoe vs. Dimitrov](https://commons.wikimedia.org/wiki/File:2024_US_Open._Grigor_Dimitrov_vs._Frances_Tiafoe.webm) (Oleg Yunakov, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), cropped and trimmed with tracking overlay).

## Run from Python

```sh
uv sync --locked
uv run tennis-shot-classifier setup
uv run tennis-shot-classifier predict /path/to/match.mp4 > predictions.json
```

The CLI and browser use the same bundled fused Stroke GRU and pose, ball, and racket trackers. Setup verifies their checksums. Prediction prints JSON with the model identity, analyzed duration, number of classified windows, and timestamped forehands, backhands, and serves. Use `--mirrored` for horizontally flipped footage. [Output fields](model/README.md#run-the-model-on-a-video)

```python
from demo.pipeline import recognize_video

result = recognize_video("match.mp4")
for event in result["events"]:
    print(event["time"], event["stroke"], event["score"])
```

To run a different GRU checkpoint, use the Python environment containing its PyTorch and YOLO tracker dependencies. Pass the checkpoint and the matching tracker directory from its training run:

```sh
/path/to/tracker-env/bin/python -m demo.cli predict match.mp4 \
  --checkpoint trained-models/<run>/joints_ball_racket.pt \
  --trackers outputs/runs/<run>/trackers \
  --threshold 0.95 --min-gap 1.5 > predictions.json
```

A winning `no_shot` ends a stroke run. The threshold and minimum gap determine which peaks become events. [Event detection](demo/events/README.md) · [Accuracy and speed](model/PERFORMANCE.md)

## How it works

The documentation is split in two:

- **[Model](model/README.md):** how a video becomes strokes, and how the model was labeled, trained, evaluated and released. Also the full Python CLI reference. [Accuracy and Python speed](model/PERFORMANCE.md)
- **[Browser demo](demo/README.md):** how the demo runs the model in your browser, what the results file contains, current speed, and how to build and run it locally. [Browser accuracy checks and speed](demo/PERFORMANCE.md)

## License

The project's original source code is available under the [MIT License](LICENSE). Third-party dependencies and model weights are subject to their respective owners' terms.

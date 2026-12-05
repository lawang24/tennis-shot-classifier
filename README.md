# Tennis Shot Classifier

Extract and classify your tennis shots from raw footage.

Unlike other packages that require a fixed angle, this should work on any courtside camera angle (iphone recording etc.).

Analyze court-level tennis footage locally in your browser or with the Python CLI. [Open the live demo](https://lawang24.github.io/tennis-shot-classifier/)


## Run from Python

```sh
uv sync --locked
uv run tennis-shot-classifier setup
uv run tennis-shot-classifier predict /path/to/match.mp4 > predictions.json
```

Setup downloads and verifies the pinned weights. Prediction prints JSON with the analyzed duration, model, number of classified windows, and timestamped events. A zero window count means tracking yielded too little input to classify. Use `--handedness left` for the baseline's left-handed feature transform or `--mirrored` for horizontally flipped footage. The released baseline reports a serve-like event as `unknown`. [Output fields](docs/model.md)

```python
from demo.pipeline import recognize_video

result = recognize_video("match.mp4")
for event in result["events"]:
    print(event["time"], event["stroke"], event["score"])
```

To run a trained GRU, use the Python environment containing its PyTorch and YOLO tracker dependencies. Pass the checkpoint and the matching tracker directory from the training run. For example, from a checkout with the Stroke GRU no-shot pilot artifacts:

```sh
/path/to/tracker-env/bin/python -m demo.cli predict match.mp4 \
  --checkpoint outputs/runs/no-shot-pilot-20261130/candidate/gru/joints_ball_racket.pt \
  --trackers outputs/runs/stroke-gru-v3-20261129/snapshot/trackers \
  --threshold 0.95 --min-gap 2 > predictions.json
```

Choose `joints.pt` to run the pose tracker alone. To review either checkpoint in the browser, choose the same video and open `predictions.json` under **View saved CLI predictions**. A winning `neutral` or `no_shot` ends a stroke run. For the three-class models, every scored window assigns all its probability to stroke classes. The threshold and minimum gap determine which peaks become events. [Stroke GRU no-shot pilot and evaluated settings](model/experiments/2026-11-30-no-shot-pilot/README.md)

## License

The project's original source code is available under the [MIT License](LICENSE). Third-party dependencies and model weights are subject to their respective owners' terms.

"""Export the December 3 fused GRU and its three pinned trackers for the static demo."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

import torch
from torch import nn
from ultralytics import YOLO

from model.stroke_gru.classifier import Checkpoint
from tennis_shot_classifier._inference.release import ASSET_DIR

SELECTION = "06f2768c08f09de0833cca492bab95383b6799eb226ae924ca9f9d2852d91ff4"
CHECKPOINT = "0a778d72185d40eaed45ffbc781c4a2e0bb07aac9a2aae1bc7fc87436f1f920a"
DEFAULT_RUN = Path("outputs/runs/fused-four-retrain-20261130/selections") / SELECTION
DEFAULT_TRACKERS = Path("outputs/runs/fused-four-retrain-regression-20261130/baseline-source/trackers")
DEST = ASSET_DIR


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Scores(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, window):
        return self.network(window).softmax(dim=-1)


class BallMask(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, images):
        # track_ball.postprocess multiplies class indices by 255, casts to
        # uint8, then thresholds at 127. Exactly indices 1..128 survive.
        indices = self.network(images).argmax(dim=1)
        return ((indices > 0) & (indices <= 128)).to(torch.uint8) * 255


def export(model, shape, path):
    torch.onnx.export(model.eval(), torch.zeros(shape), path, dynamo=False, opset_version=17,
                      input_names=["input"], output_names=["output"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--trackers", type=Path, default=DEFAULT_TRACKERS)
    args = parser.parse_args()
    checkpoint = args.run / "gru/joints_ball_racket.pt"
    settings = json.loads((args.run / "validation-settings.json").read_text())
    recipe = json.loads((args.run / "feature-recipe.json").read_text())
    if digest(checkpoint) != CHECKPOINT or settings["checkpoint_sha256"]["candidate"] != CHECKPOINT:
        raise ValueError("Checkpoint differs from the December 3 selection")
    for name, expected in recipe["trackers"].items():
        if digest(args.trackers / name) != expected:
            raise ValueError(f"Tracker mismatch for {name}")
    DEST.mkdir(exist_ok=True)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        model = Checkpoint(checkpoint)
        export(Scores(model.network), (1, 60, 75), tmp / "classifier.onnx")
        sys.path.insert(0, str(args.trackers.resolve()))
        from track_ball import load_model
        ball = load_model(args.trackers / "weights/tracknet_ball.pt", "cpu")
        export(BallMask(ball), (1, 9, 360, 640), tmp / "ball.onnx")
        for name, source, size, dynamic in [
            ("pose", "yolo26s-pose.pt", (544, 960), False),
            ("racket", "experiments/small_clip_3d_reconstruction/hmr/segmentation/yolo26n-seg.pt", (640, 640), True),
        ]:
            weights = tmp / (name + ".pt")
            copyfile(args.trackers / source, weights)
            YOLO(weights).export(format="onnx", imgsz=size, opset=17, simplify=False, dynamic=dynamic, device="cpu")
        assets = {path.name: digest(path) for path in sorted(tmp.glob("*.onnx"))}
        for name in assets:
            copyfile(tmp / name, DEST / name)
        threshold, min_gap = settings["models"]["candidate"]
        manifest = dict(model="Stroke GRU · Dec 3 fused", checkpoint_sha256=CHECKPOINT,
                        selection_sha256=SELECTION, classes=model.classes, threshold=threshold,
                        minGap=min_gap, trackers=recipe["trackers"], assets=assets)
        (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

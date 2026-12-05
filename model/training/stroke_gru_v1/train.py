"""Fit matched joints-only and fused GRUs on the pinned recording splits."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from torch import nn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from model.stroke_gru import classifier
from model.stroke_gru.classifier import CHANNELS, FRAMES, HIDDEN, JOINT_CHANNELS, StrokeGRU
from model.training.build_dataset import DEFAULT_MANIFEST, file_sha256, load_manifest, manifest_hashes
from model.training.checkpoints import publish_checkpoint

SEED = 1234
BATCH_SIZE = 32
MAX_EPOCHS = 50
PATIENCE = 10
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.001


def metrics(expected, predicted, classes):
    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(confusion, (expected, predicted), 1)
    summary = {}
    for index, name in enumerate(classes):
        correct = confusion[index, index]
        support = int(confusion[index].sum())
        positives = int(confusion[:, index].sum())
        summary[name] = {
            "support": support,
            "precision": float(correct / max(1, positives)),
            "recall": float(correct / max(1, support)),
            "f1": float(2 * correct / max(1, support + positives)),
        }
    return {
        "macro_f1": sum(row["f1"] for row in summary.values()) / len(classes),
        "accuracy": float(np.trace(confusion) / len(expected)),
        "per_class": summary, "confusion_matrix": confusion.tolist(),
    }


def load_features(folder, manifest):
    classes = manifest["classes"]
    data = {}
    for split in ("train", "validation"):
        features, labels, clips = [], [], []
        for event in manifest["splits"][split]["events"]:
            clip = f"{event['source_id']}-{event['annotation_index']:04}"
            with np.load(folder / "windows" / f"{clip}.npz", allow_pickle=False) as item:
                if (item["clip"].item(), item["split"].item(), item["label"].item()) != (
                    clip, split, event["label"],
                ):
                    raise ValueError(f"Feature identity mismatch for {clip}")
                window = np.concatenate((item["joints"], item["objects"]), axis=-1)
                if window.shape != (FRAMES, CHANNELS) or not np.isfinite(window).all():
                    raise ValueError(f"Invalid feature array for {clip}")
                features.append(window)
                labels.append(classes.index(event["label"]))
                clips.append(clip)
        data[split] = (torch.tensor(np.stack(features)), torch.tensor(labels), clips)
    return data


def fit(data, classes, *, fused, max_epochs=MAX_EPOCHS):
    started = time.monotonic()
    torch.manual_seed(SEED)
    order = torch.Generator().manual_seed(SEED)
    train_x, train_y, _ = data["train"]
    valid_x, valid_y, _ = data["validation"]
    if not fused:
        train_x, valid_x = train_x.clone(), valid_x.clone()
        train_x[..., JOINT_CHANNELS:] = 0
        valid_x[..., JOINT_CHANNELS:] = 0
    model = StrokeGRU(train_x.shape[-1], len(classes))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    counts = torch.bincount(train_y, minlength=len(classes)).float()
    if (counts == 0).any():
        raise ValueError("Every class must occur in the training split.")
    loss = nn.CrossEntropyLoss(weight=len(train_y) / (len(classes) * counts))

    history = []
    best, weights, predictions = None, None, None
    for epoch in range(1, max_epochs + 1):
        model.train()
        for indices in torch.randperm(len(train_x), generator=order).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss(model(train_x[indices]), train_y[indices]).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            logits = model(valid_x)
            predicted = logits.argmax(dim=1).numpy()
            result = {
                "epoch": epoch, "validation_loss": float(loss(logits, valid_y)),
                **metrics(valid_y.numpy(), predicted, classes),
            }
        history.append(result)
        score = (result["macro_f1"], -result["validation_loss"])
        if best is None or score > (best["macro_f1"], -best["validation_loss"]):
            best, predictions = result, predicted.tolist()
            weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch - best["epoch"] >= PATIENCE:
            break
    return weights, {
        "best": best, "epochs": history, "validation_predictions": predictions,
        "seconds": time.monotonic() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    export = json.loads((args.export / "export.json").read_text())
    manifest = load_manifest(args.manifest)
    for key, digest in manifest_hashes(args.manifest, manifest).items():
        if export.get(key) != digest:
            raise ValueError(f"Exported features use a different manifest ({key}).")
    classes = manifest["classes"]
    if export["classes"] != classes:
        raise ValueError("Class order does not match exported features.")
    data = load_features(args.export, manifest)
    run = args.export / "gru"
    run.mkdir(exist_ok=True)
    report = {
        "export": export,
        "training_code_sha256": file_sha256(Path(__file__)),
        "classifier_sha256": file_sha256(Path(classifier.__file__)),
        "spec_sha256": file_sha256(Path(classifier.__file__).with_name("spec.json")),
        "seed": SEED, "hidden_size": HIDDEN, "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE, "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
        "validation_clips": data["validation"][2],
        "train_windows": len(data["train"][0]), "validation_windows": len(data["validation"][0]),
        "classes": classes, "models": {},
    }
    with (run / ".training.lock").open("a") as lock, TemporaryDirectory(dir=run) as scratch:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, fused in (("joints", False), ("joints_ball_racket", True)):
            weights, result = fit(data, classes, fused=fused)
            checkpoint = run / f"{name}.pt"
            staged = Path(scratch) / checkpoint.name
            torch.save({"state_dict": weights, "classes": classes, "fused": fused}, staged)
            staged.replace(checkpoint)
            published = publish_checkpoint(args.export, checkpoint)
            report["models"][name] = result
            print(f"{name}: validation macro-F1 {result['best']['macro_f1']:.3f}, "
                  f"{result['seconds']:.1f}s, checkpoint {published}", flush=True)
        results = Path(scratch) / "results.json"
        results.write_text(json.dumps(report, indent=2) + "\n")
        results.replace(run / results.name)


if __name__ == "__main__":
    main()

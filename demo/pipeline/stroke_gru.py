"""Run a research stroke GRU checkpoint on video with the PyTorch trackers from its training run."""
from contextlib import redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from tennis_shot_classifier._inference.events import detect_events
from tennis_shot_classifier._inference.features import Trackers
# Local scripts import the shared video functions from here.
from tennis_shot_classifier._inference.video import *  # noqa: F401,F403
from tennis_shot_classifier._inference.video import open_source, sampled_frames, score_video


def recognize_checkpoint(video, checkpoint_path, tracker_dir, *, mirrored=False, limit=None,
                         threshold=.98, min_gap=2.0):
    import torch
    from model.stroke_gru.classifier import Checkpoint

    source = open_source(video, limit)
    checkpoint = Checkpoint(checkpoint_path)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    frames = sampled_frames(source.path, source.fps, source.frames, source.duration, mirrored,
                            fused=checkpoint.fused)
    with TemporaryDirectory() as scratch:
        with redirect_stdout(sys.stderr):
            trackers = Trackers(Path(tracker_dir).resolve(), Path(scratch), device, fused=checkpoint.fused)
        times, scores = score_video(checkpoint, trackers, frames)
    events = detect_events(times, scores, source.duration, checkpoint.classes, threshold=threshold, min_gap=min_gap)
    return {"source": source.path.name, "model": checkpoint.variant, "checkpoint": str(checkpoint_path),
            "classes": checkpoint.classes, "runtime": "python", "duration": source.duration,
            "classifiedWindows": len(times), "events": events}

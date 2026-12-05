"""Python video demo for Tennis RNN and locally trained stroke GRU checkpoints."""

import math
from pathlib import Path
from types import SimpleNamespace

import cv2

from demo.events.events import DEFAULT_MIN_GAP, DEFAULT_THRESHOLD, decode_scores
from model.tennis_rnn.assets import MODEL_VERSION
from .tennis_rnn import collect_scores

__all__ = ["recognize_video"]


def recognize_video(
    video, *, model_dir=None, handedness="right", mirrored=False, limit=None,
    checkpoint=None, trackers=None, threshold=DEFAULT_THRESHOLD, min_gap=DEFAULT_MIN_GAP,
):
    """Run the selected classifier and return source-time shot events."""
    if handedness not in {"left", "right"} or not isinstance(mirrored, bool):
        raise ValueError("Choose left or right handedness and a boolean mirroring flag")
    if limit is not None and (not math.isfinite(limit) or limit <= 0):
        raise ValueError("Video limit must be a finite positive number")
    if not 0 < threshold <= 1 or not math.isfinite(min_gap) or min_gap <= 0:
        raise ValueError("Choose a threshold in (0, 1] and a positive minimum gap")
    if (checkpoint is None) != (trackers is None):
        raise ValueError("Supply both a stroke GRU checkpoint and its tracker directory")
    if checkpoint is not None and (model_dir is not None or handedness != "right"):
        raise ValueError("The model directory and handedness transform apply only to Tennis RNN")
    source = Path(video).expanduser().resolve()
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or frames <= 0:
            raise ValueError("Video has invalid frame rate or no frames")
    finally:
        capture.release()
    duration = frames / fps
    analyzed_duration = min(duration, limit) if limit is not None else duration
    if checkpoint is not None:
        try:
            from .stroke_gru import recognize_checkpoint
        except ModuleNotFoundError as exc:
            raise ValueError("Run stroke GRU inference in the tracker environment described in the README") from exc
        return recognize_checkpoint(source, checkpoint, trackers, fps, frames, analyzed_duration, mirrored,
                                    threshold, min_gap)
    settings = SimpleNamespace(
        limit=limit, mirrored=mirrored, handedness=handedness, player="near", min_player_height=.2
    )
    times, scores = collect_scores(
        source, {"fps": fps, "frames": frames, "duration": duration}, settings, model_dir=model_dir
    )
    return {
        "model": MODEL_VERSION,
        "runtime": "python",
        "duration": analyzed_duration,
        "classifiedWindows": len(times),
        "events": decode_scores(times, scores, analyzed_duration, threshold=threshold, min_gap=min_gap),
    }

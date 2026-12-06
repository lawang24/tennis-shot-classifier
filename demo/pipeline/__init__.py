"""Python video inference with the released fused Stroke GRU or a research checkpoint."""
import math
from pathlib import Path

import cv2

from model.stroke_gru.release import MANIFEST, asset_directory
from .stroke_gru import recognize_checkpoint, recognize_release

__all__ = ["recognize_video"]


def recognize_video(
    video, *, model_dir=None, mirrored=False, limit=None, checkpoint=None, trackers=None,
    threshold=None, min_gap=None,
):
    """Classify a video and return source-time shot events."""
    if not isinstance(mirrored, bool):
        raise ValueError("Mirroring must be a boolean")
    if limit is not None and (not math.isfinite(limit) or limit <= 0):
        raise ValueError("Video limit must be a finite positive number")
    if (checkpoint is None) != (trackers is None):
        raise ValueError("Supply both a stroke GRU checkpoint and its tracker directory")
    if checkpoint is not None and model_dir is not None:
        raise ValueError("Choose either a released ONNX model directory or a research checkpoint")
    # Existing research checkpoints retain their original decoder defaults.
    if threshold is None:
        threshold = MANIFEST["threshold"] if checkpoint is None else .98
    if min_gap is None:
        min_gap = MANIFEST["minGap"] if checkpoint is None else 2.0
    if not 0 < threshold <= 1 or not math.isfinite(min_gap) or min_gap <= 0:
        raise ValueError("Choose a threshold in (0, 1] and a positive minimum gap")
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
    if limit is not None:
        duration = min(duration, limit)
    if checkpoint is None:
        return recognize_release(source, asset_directory(model_dir), fps, frames, duration, mirrored, threshold, min_gap)
    try:
        return recognize_checkpoint(source, checkpoint, trackers, fps, frames, duration, mirrored, threshold, min_gap)
    except ModuleNotFoundError as exc:
        raise ValueError(f"Run research checkpoints in the tracker environment described in the README ({exc})") from exc

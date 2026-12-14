"""Read a video, track the near player, ball and racket, and score every two-second window."""
from collections import deque
from dataclasses import dataclass
from itertools import groupby, repeat
import math
from pathlib import Path

import cv2
import numpy as np

from . import FRAMES
from .features import FPS, JOINTS, JOINT_CONFIDENCE, RASTER, rackets_with_flow
from .window import pack_window


GRID_FRAMES = 5
GRID_SIZE = (768, 432)


@dataclass(frozen=True)
class Source:
    path: Path
    fps: float
    frames: int
    width: int
    height: int
    duration: float


def open_source(video, limit=None):
    """Read a video's properties. `duration` is the part to analyze, in seconds."""
    if limit is not None and (not math.isfinite(limit) or limit <= 0):
        raise ValueError("Video limit must be a finite positive number")
    path = Path(video).expanduser().resolve()
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or frames <= 0:
            raise ValueError("Video has invalid frame rate or no frames")
        # The decoded frame has any rotation metadata applied; the size properties may not.
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Could not decode video: {path}")
        height, width = frame.shape[:2]
    finally:
        capture.release()
    duration = frames / fps
    return Source(path, fps, frames, width, height, duration if limit is None else min(duration, limit))


@dataclass
class FrameSample:
    source_index: int
    image: np.ndarray
    preroll: tuple
    repetitions: int
    # GridTrackNet: (first source index, five 768x432 BGR frames) of the group holding this frame.
    ball_group: tuple = None


def sampled_frames(path, fps, count, duration, mirrored, *, fused, grid=False):
    """Yield each selected source frame once, with its native ball-tracker inputs.

    TrackNet reads the two preceding native frames. GridTrackNet reads the five-frame group
    that contains the sample. Groups tile the source from frame 0; past the end of the video
    the last group repeats the final decoded frame.
    """
    indices = (min(count - 1, int(step * fps / FPS + .5)) for step in range(round(duration * FPS)))
    if fused and grid:
        yield from _grid_samples(path, indices, mirrored)
        return
    capture = cv2.VideoCapture(str(path))
    decoded = -1
    history = deque(maxlen=3 if fused else 1)
    try:
        for target, group in groupby(indices):
            while decoded < target:
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Video decoding stopped at frame {decoded + 1}")
                decoded += 1
                if decoded > target - history.maxlen:
                    image = frame if frame.shape[:2][::-1] == RASTER else cv2.resize(frame, RASTER)
                    history.append(cv2.flip(image, 1) if mirrored else image)
            yield FrameSample(target, history[-1], tuple(history)[:-1], sum(1 for _ in group))
    finally:
        capture.release()


def _grid_samples(path, indices, mirrored):
    capture = cv2.VideoCapture(str(path))
    decoded, start, images, group = -1, None, {}, ()
    try:
        for target, repeats in groupby(indices):
            if start is None or target >= start + GRID_FRAMES:
                start, images, small = target - target % GRID_FRAMES, {}, []
                while decoded < start + GRID_FRAMES - 1:
                    ok, frame = capture.read()
                    if not ok:
                        if decoded < target:
                            raise ValueError(f"Video decoding stopped at frame {decoded + 1}")
                        break
                    decoded += 1
                    if decoded >= start:
                        image = frame if frame.shape[:2][::-1] == RASTER else cv2.resize(frame, RASTER)
                        images[decoded] = cv2.flip(image, 1) if mirrored else image
                        small.append(cv2.resize(images[decoded], GRID_SIZE, interpolation=cv2.INTER_LINEAR))
                group = (start, tuple(small + small[-1:] * (GRID_FRAMES - len(small))))
            yield FrameSample(target, images[target], (), sum(1 for _ in repeats), group)
    finally:
        capture.release()


def observations(frames, trackers):
    previous_pose, previous_ball = None, (None, None)
    last_source_index = -1
    grid_start, grid_balls = None, ()
    small_frames = deque(maxlen=10)
    pending = deque()
    last_racket = None
    for index, sample in enumerate(frames):
        frame = sample.image
        pose, previous_pose = trackers.track_pose(frame, previous_pose)
        row = {"source_frame": sample.source_index, "box": None if pose is None else pose["box"],
               "joints": None if pose is None else pose["keypoints"], "ball": None, "racket": None}
        if not trackers.fused:
            yield from repeat(row, sample.repetitions)
            continue

        if sample.ball_group is not None:
            start, group = sample.ball_group
            if start != grid_start:
                grid_start, grid_balls = start, trackers.track_ball_group(group)
            ball = grid_balls[sample.source_index - start]
            if ball is not None:
                row["ball"] = {"xy": ball}
        elif len(sample.preroll) == 2:
            if sample.source_index != last_source_index + 1:
                previous_ball = (None, None)
            previous_ball = trackers.track_ball(
                frame, sample.preroll[-1], sample.preroll[-2], previous_ball)
            if previous_ball[0] is not None:
                row["ball"] = {"xy": previous_ball}
        last_source_index = sample.source_index
        racket = trackers.track_racket(frame, pose)
        small_frames.append(cv2.resize(frame, (960, 540)))
        pending.append((row, sample.repetitions))
        if racket is not None:
            row["racket"] = {"xy": racket["ellipse"]["center_xy"], "status": racket["status"],
                             "confidence": racket["confidence"]}
            if last_racket is not None:
                last_index, previous = last_racket
                gap = index - last_index
                if 2 <= gap <= 9:
                    filled = rackets_with_flow([previous] + [None] * (gap - 1) + [racket],
                                               list(small_frames)[-gap-1:], trackers.flow_predict)
                    for offset, tracked in enumerate(filled[1:-1], 1):
                        if tracked is not None:
                            target_row, _ = pending[-gap-1+offset]
                            target_row["racket"] = {
                                "xy": tracked["ellipse"]["center_xy"], "status": tracked["status"],
                                "confidence": None}
            last_racket = index, racket
        # Wait for the far anchor of the longest permitted optical-flow gap.
        if len(pending) == 10:
            yield from repeat(*pending.popleft())
    for row, repetitions in pending:
        yield from repeat(row, repetitions)


def score_video(checkpoint, trackers, frames):
    return score_rows(checkpoint, observations(frames, trackers))


def score_rows(checkpoint, rows):
    """Return the center time and class probabilities of every window with a tracked player."""
    window = deque(maxlen=FRAMES)
    times, scores, batch = [], [], []
    for index, row in enumerate(rows):
        window.append(row)
        if len(window) < FRAMES:
            continue
        joints, objects, valid = pack_window(window, len(JOINTS), JOINT_CONFIDENCE)
        if valid.any():
            times.append((index + 1 - FRAMES // 2) / FPS)
            batch.append(np.column_stack((joints, objects)))
        if len(batch) == 128:
            scores.extend(checkpoint.predict_proba(np.stack(batch)))
            batch.clear()
    if batch:
        scores.extend(checkpoint.predict_proba(np.stack(batch)))
    return times, np.asarray(scores).reshape(-1, len(checkpoint.classes))

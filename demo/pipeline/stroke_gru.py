"""Run a local stroke GRU checkpoint on video with its matching tracking recipe."""
from collections import deque
from contextlib import redirect_stdout
from dataclasses import dataclass
from itertools import groupby, repeat
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from demo.events.events import detect_events
from demo.features.gru_window import pack_window
from demo.features.stroke_gru import FPS, JOINTS, JOINT_CONFIDENCE, RASTER, Trackers, rackets_with_flow
from model.stroke_gru import FRAMES
from model.stroke_gru.release import MANIFEST, verify_assets


GRID_FRAMES = 5
GRID_SIZE = (768, 432)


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
        row = {"joints": None if pose is None else pose["keypoints"], "ball": None, "racket": None}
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
            row["racket"] = {"xy": racket["ellipse"]["center_xy"], "status": racket["status"]}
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
                                "xy": tracked["ellipse"]["center_xy"], "status": tracked["status"]}
            last_racket = index, racket
        # Wait for the far anchor of the longest permitted optical-flow gap.
        if len(pending) == 10:
            yield from repeat(*pending.popleft())
    for row, repetitions in pending:
        yield from repeat(row, repetitions)


def score_video(checkpoint, trackers, frames):
    window = deque(maxlen=FRAMES)
    times, scores, batch = [], [], []
    for index, row in enumerate(observations(frames, trackers)):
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


def recognize_checkpoint(source, checkpoint_path, tracker_dir, fps, count, duration, mirrored,
                         threshold, min_gap):
    import torch
    from model.stroke_gru.classifier import Checkpoint

    checkpoint = Checkpoint(checkpoint_path)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    frames = sampled_frames(source, fps, count, duration, mirrored, fused=checkpoint.fused)
    with TemporaryDirectory() as scratch:
        with redirect_stdout(sys.stderr):
            trackers = Trackers(Path(tracker_dir).resolve(), Path(scratch), device, fused=checkpoint.fused)
        return predictions(source, checkpoint, trackers, frames, duration, threshold, min_gap,
                           checkpoint.variant, str(checkpoint_path))


def recognize_release(source, directory, fps, count, duration, mirrored, threshold, min_gap):
    from .onnx_fused import ReleasedClassifier, ReleasedTrackers

    assets = verify_assets(directory)
    frames = sampled_frames(source, fps, count, duration, mirrored, fused=True, grid=True)
    return predictions(source, ReleasedClassifier(assets), ReleasedTrackers(assets), frames, duration,
                       threshold, min_gap, MANIFEST["model"], MANIFEST["checkpoint_sha256"])


def predictions(source, checkpoint, trackers, frames, duration, threshold, min_gap, model_name, identity):
    times, scores = score_video(checkpoint, trackers, frames)
    events = detect_events(times, scores, duration, checkpoint.classes, threshold=threshold, min_gap=min_gap)
    return {"source": source.name, "model": model_name, "checkpoint": identity, "classes": checkpoint.classes,
            "runtime": "python", "duration": duration, "classifiedWindows": len(times), "events": events}

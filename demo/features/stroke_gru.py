"""Frame selection, tracking and feature normalization for the trained GRUs."""
import importlib.util
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from model.stroke_gru import SPEC

FPS = SPEC["fps"]
STEPS = SPEC["frames"]
JOINTS = SPEC["joints"]
JOINT_CONFIDENCE = 0.3
CORE_JOINTS = [5, 6, 7, 8, 9, 10, 11, 12]
CORE_MINIMUM = 6
RASTER = (1920, 1080)
RACKET_SOURCE = Path("experiments/small_clip_3d_reconstruction/track_racket.py")
POSE_WEIGHT = Path("yolo26s-pose.pt")
BALL_WEIGHT = Path("weights/tracknet_ball.pt")
RACKET_WEIGHT = RACKET_SOURCE.parent / "hmr/segmentation/yolo26n-seg.pt"


def read_window(path, anchor):
    camera = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        native_fps = camera.get(cv2.CAP_PROP_FPS)
        if not camera.isOpened() or native_fps <= 0:
            raise RuntimeError(f"Cannot open {path}")
        grid = anchor + (np.arange(STEPS) - STEPS // 2) / FPS
        indices = np.floor(grid * native_fps + 0.5).astype(int)
        first = indices[0] - 2
        if first < 0 or not camera.set(cv2.CAP_PROP_POS_FRAMES, int(first)):
            raise RuntimeError(f"Cannot seek to source frame {first} in {path}")
        frames, times = [], []
        for index in range(first, indices[-1] + 1):
            ok, frame = camera.read()
            seconds = camera.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not ok or abs(seconds - index / native_fps) > 0.002:
                raise RuntimeError(f"Unexpected source timestamp {seconds} at frame {index} in {path}")
            if frame.shape[:2][::-1] != RASTER:
                raise RuntimeError(f"The reused rim-flow tracker requires {RASTER}: {path}")
            frames.append(frame)
            times.append(seconds)
        return frames, first, indices, np.asarray(times)[indices - first], grid
    finally:
        camera.release()


def near_pose(result, extract_poses, previous):
    return select_near_pose(extract_poses(result, 12), previous)


def select_near_pose(poses, previous):
    best, score = None, -np.inf
    for pose in poses:
        x0, y0, x1, y1 = pose["box"]
        height = y1 - y0
        if y1 < RASTER[1] * 0.57 or height < RASTER[1] * 0.085:
            continue
        center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        priority = y1 + 0.45 * height + 40 * pose["score"]
        if previous is not None:
            priority -= min(250, np.linalg.norm(previous - center))
        if priority > score:
            best, score = (pose, center), priority
    return best or (None, None)


def racket_observation(model, pose, frame, ellipse_from_mask, device):
    def detections(crop):
        result = model.predict(crop, imgsz=640, conf=0.2, classes=[38], device=device, verbose=False)[0]
        if result.masks is not None:
            for polygon, score in zip(result.masks.xy, result.boxes.conf.cpu().numpy()):
                yield [polygon], score

    return select_racket(pose, frame, detections, ellipse_from_mask)


def select_racket(pose, frame, detections, ellipse_from_mask):
    """Select a plausible racket head from the wrist-centered segmentation crop."""
    if pose is None:
        return None
    wrists = pose["keypoints"][[9, 10]]
    wrists = wrists[wrists[:, 2] >= JOINT_CONFIDENCE, :2]
    if len(wrists) == 0:
        return None
    x0, y0, x1, y1 = pose["box"]
    height = y1 - y0
    padding = 0.65 * height
    low = np.maximum(0, np.floor([x0 - padding, y0 - padding])).astype(int)
    high = np.minimum(RASTER, np.ceil([x1 + padding, y1 + padding])).astype(int)
    crop = frame[low[1]:high[1], low[0]:high[0]]
    candidates = []
    for contours, score in detections(crop):
        contours = [points + low for points in contours]
        polygon = np.concatenate(contours)
        origin = np.maximum(0, np.floor(polygon.min(axis=0) - 2)).astype(int)
        limit = np.minimum(RASTER, np.ceil(polygon.max(axis=0) + 3)).astype(int)
        width, depth = limit - origin
        mask = np.zeros((depth, width), np.uint8)
        cv2.fillPoly(mask, [np.rint(points - origin).astype(np.int32) for points in contours], 255)
        ellipse = ellipse_from_mask(mask, origin)
        if ellipse is None:
            continue
        center = np.asarray(ellipse["center_xy"])
        distance = np.min(np.linalg.norm(wrists - center, axis=1))
        major = np.linalg.norm(np.diff(ellipse["major_endpoints"], axis=0))
        minor = np.linalg.norm(np.diff(ellipse["minor_endpoints"], axis=0))
        if not max(10, height * 0.08) <= major <= max(65, height * 0.42):
            continue
        if distance > height * 0.65 or (minor / major < 0.2 and distance < height * 0.13):
            continue
        candidates.append((float(score) - distance / height * 0.2, float(score), ellipse))
    if not candidates:
        return None
    _, confidence, ellipse = max(candidates, key=lambda row: row[0])
    return {"status": "detected", "confidence": confidence, "ellipse": ellipse}


def rackets_with_flow(rackets, frames, flow_predict):
    """Fill short interior gaps only when both observed rim tracks agree."""
    gray = [cv2.cvtColor(cv2.resize(frame, (960, 540)), cv2.COLOR_BGR2GRAY) for frame in frames]
    anchors = [index for index, racket in enumerate(rackets) if racket is not None]
    for left, right in zip(anchors, anchors[1:]):
        if not 2 <= right - left <= 9:
            continue
        tracks = []
        for start, end, step in ((left, right, 1), (right, left, -1)):
            ellipse = rackets[start]["ellipse"]
            track = {}
            for index in range(start + step, end + step, step):
                proposal = flow_predict(gray, index - step, index, np.array(ellipse["center_xy"]), ellipse)
                if proposal is None:
                    break
                head, ellipse, support = proposal
                track[index] = (head, support)
            if end not in track or np.linalg.norm(
                track[end][0] - rackets[end]["ellipse"]["center_xy"]
            ) > 22:
                break
            tracks.append(track)
        if len(tracks) != 2:
            continue
        for index in range(left + 1, right):
            forward, backward = (track[index] for track in tracks)
            if np.linalg.norm(forward[0] - backward[0]) > 22:
                continue
            weight = (index - left) / (right - left)
            center = (1 - weight) * forward[0] + weight * backward[0]
            rackets[index] = {
                "status": "flow_tracked",
                "confidence": None,
                "flow_inlier_fraction": min(forward[1], backward[1]),
                "ellipse": {"center_xy": center.tolist()},
            }
    return rackets


class Trackers:
    def __init__(self, legacy, output, device, *, fused=True):
        config = output / "ultralytics"
        config.mkdir()
        os.environ["YOLO_CONFIG_DIR"] = str(config)
        sys.path.insert(0, str(legacy))
        import pose_pipeline
        import torch
        from ultralytics import __version__ as yolo_version

        self.pose = pose_pipeline.load_yolo(str(legacy / POSE_WEIGHT))
        self.pose_helpers = pose_pipeline
        self.fused = fused
        if fused:
            import track_ball
            spec = importlib.util.spec_from_file_location("legacy_racket", legacy / RACKET_SOURCE)
            racket = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(racket)
            self.segmentation = pose_pipeline.load_yolo(str(legacy / RACKET_WEIGHT))
            self.ball = track_ball.load_model(legacy / BALL_WEIGHT, device)
            self.ball_helpers = track_ball
            self.racket_helpers = racket
        self.device = device
        self.versions = {"torch": torch.__version__, "opencv": cv2.__version__, "ultralytics": yolo_version}

    def track_pose(self, frame, previous):
        result = self.pose.predict(frame, imgsz=960, conf=0.25, device=self.device, verbose=False)[0]
        return near_pose(result, self.pose_helpers.extract_pose_detections, previous)

    def track_ball(self, frame, previous, oldest, last_xy):
        return self.ball_helpers.detect_ball(self.ball, frame, previous, oldest, last_xy, self.device, 60)

    def track_racket(self, frame, pose):
        return racket_observation(self.segmentation, pose, frame, self.racket_helpers.ellipse_from_mask, self.device)

    @property
    def flow_predict(self):
        return self.racket_helpers.flow_predict

    def extract(self, frames, first, indices, times, grid):
        """Collect the joint and object observations for an offline training window."""
        views = [frames[index - first] for index in indices]
        unique = list(dict.fromkeys(indices))
        native_views = [frames[index - first] for index in unique]
        previous_pose, previous_ball, previous_index = None, (None, None), None
        picks = {}
        for index, frame in zip(unique, native_views):
            pose, previous_pose = self.track_pose(frame, previous_pose)
            if not self.fused:
                picks[index] = (pose, (None, None), None)
                continue
            offset = index - first
            if previous_index != index - 1:
                previous_ball = (None, None)
            ball = self.track_ball(frame, frames[offset - 1], frames[offset - 2], previous_ball)
            previous_ball, previous_index = ball, index
            racket = self.track_racket(frame, pose)
            picks[index] = (pose, ball, racket)
        rackets = {}
        if self.fused:
            rackets = dict(zip(unique, rackets_with_flow(
                [picks[index][2] for index in unique], native_views, self.flow_predict
            )))
        rows = []
        for index, time, sample in zip(indices, times, grid):
            pose, ball, _ = picks[index]
            joints = None if pose is None else pose["keypoints"].tolist()
            racket = rackets.get(index)
            if racket is not None:
                racket = {**racket, "xy": racket["ellipse"]["center_xy"]}
            rows.append({
                "source_frame": int(index),
                "source_seconds": float(time),
                "sample_seconds": float(sample),
                "offset_seconds": float(sample - grid[STEPS // 2]),
                "joints": joints,
                "pose_usable": bool(pose is not None and np.count_nonzero(
                    pose["keypoints"][CORE_JOINTS, 2] >= JOINT_CONFIDENCE
                ) >= CORE_MINIMUM),
                "ball": None if ball[0] is None else {
                    "xy": [float(value) for value in ball], "status": "detected", "confidence": None,
                },
                "racket": racket,
            })
        return rows, views

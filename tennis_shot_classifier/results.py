"""What an analysis returns: shots, per-frame tracking and class probabilities."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ._inference import SPEC
from ._inference.events import detect_events

JOINT_NAMES = tuple(SPEC["joints"])
FORMAT = "tennis-shot-classifier/1"


class Point(NamedTuple):
    """A position in the original video, in pixels from the top left."""
    x: float
    y: float


class Joint(NamedTuple):
    """A body joint in video pixels. Low-confidence joints are often hidden or outside the picture."""
    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class Racket:
    """The racket head's center. `estimated` positions were filled in by optical flow between detections."""
    x: float
    y: float
    confidence: float | None
    estimated: bool


@dataclass(frozen=True)
class Frame:
    """Tracking for one moment. Anything that was not found is None.

    Frames are evenly spaced at 30 per second. A source video with a lower frame rate repeats
    `source_frame`, the zero-based index of the video frame that was tracked.
    """
    time: float
    source_frame: int
    joints: dict[str, Joint] | None
    player_box: tuple[float, float, float, float] | None  # left, top, right, bottom
    ball: Point | None
    racket: Racket | None


@dataclass(frozen=True)
class Shot:
    """A detected stroke. `start` and `end` bound a clip around its center `time`, in seconds.

    `stroke` is "forehand", "backhand" or "serve" today. Later models may add others.
    """
    time: float
    start: float
    end: float
    stroke: str
    score: float


@dataclass(frozen=True, eq=False)
class Scores:
    """Class probabilities of every two-second window, one row per window center in `times`.

    Windows without a tracked player are left out, so `times` can have gaps.
    """
    times: np.ndarray
    classes: tuple[str, ...]
    probabilities: np.ndarray

    def __len__(self):
        return len(self.times)

    def __getitem__(self, stroke):
        """Return one class's probability over time, for example `scores["serve"]`."""
        if stroke not in self.classes:
            raise KeyError(stroke)
        return self.probabilities[:, self.classes.index(stroke)]


@dataclass(frozen=True)
class VideoInfo:
    """The analyzed video. `duration` is the analyzed part, in seconds."""
    name: str
    fps: float
    width: int
    height: int
    duration: float
    mirrored: bool


@dataclass(frozen=True)
class ModelInfo:
    """The model that produced a result and its recommended detection settings."""
    name: str
    checkpoint: str
    threshold: float
    min_gap: float


@dataclass(frozen=True, eq=False)
class Analysis:
    """Everything found in one video."""
    video: VideoInfo
    model: ModelInfo
    frames: list[Frame]
    scores: Scores
    shots: list[Shot]

    def find_shots(self, *, threshold=None, min_gap=None):
        """Detect shots again with other settings, without running the models.

        A lower `threshold` finds more strokes and more false ones. Peaks closer than `min_gap`
        seconds count as one shot. Omitted settings use the model's recommended values.
        """
        return find_shots(self.scores, self.model, self.video.duration, threshold, min_gap)

    def to_numpy(self):
        """Return the tracking as arrays with one row per frame. Missing values are NaN.

        Keys: `times` (N), `source_frames` (N), `joints` (N, 17, 3: x, y, confidence in
        `JOINT_NAMES` order), `player_box` (N, 4), `ball` (N, 2), `racket` (N, 2) and
        `racket_estimated` (N).
        """
        count = len(self.frames)
        arrays = {
            "times": np.array([frame.time for frame in self.frames], float),
            "source_frames": np.array([frame.source_frame for frame in self.frames], int),
            "joints": np.full((count, len(JOINT_NAMES), 3), np.nan),
            "player_box": np.full((count, 4), np.nan),
            "ball": np.full((count, 2), np.nan),
            "racket": np.full((count, 2), np.nan),
            "racket_estimated": np.zeros(count, bool),
        }
        for index, frame in enumerate(self.frames):
            if frame.joints is not None:
                arrays["joints"][index] = [frame.joints[name] for name in JOINT_NAMES]
            if frame.player_box is not None:
                arrays["player_box"][index] = frame.player_box
            if frame.ball is not None:
                arrays["ball"][index] = frame.ball
            if frame.racket is not None:
                arrays["racket"][index] = frame.racket.x, frame.racket.y
                arrays["racket_estimated"][index] = frame.racket.estimated
        return arrays

    def save(self, path):
        """Write the whole analysis to a JSON file that `Analysis.load` can read."""
        data = {
            "format": FORMAT,
            "video": asdict(self.video),
            "model": asdict(self.model),
            "shots": [asdict(shot) for shot in self.shots],
            "joint_names": JOINT_NAMES,
            "frames": [{
                **vars(frame),
                "joints": None if frame.joints is None else [frame.joints[name] for name in JOINT_NAMES],
                "racket": None if frame.racket is None else asdict(frame.racket),
            } for frame in self.frames],
            "scores": {"times": self.scores.times.tolist(), "classes": self.scores.classes,
                       "probabilities": self.scores.probabilities.tolist()},
        }
        Path(path).expanduser().write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        """Read an analysis written by `save`."""
        data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError(f"Not a saved analysis this version can read: {path}")
        names, scores = data["joint_names"], data["scores"]
        frames = [Frame(
            time=row["time"], source_frame=row["source_frame"],
            joints=None if row["joints"] is None else {
                name: Joint(*joint) for name, joint in zip(names, row["joints"])},
            player_box=None if row["player_box"] is None else tuple(row["player_box"]),
            ball=None if row["ball"] is None else Point(*row["ball"]),
            racket=None if row["racket"] is None else Racket(**row["racket"]),
        ) for row in data["frames"]]
        classes = tuple(scores["classes"])
        return cls(
            video=VideoInfo(**data["video"]), model=ModelInfo(**data["model"]), frames=frames,
            scores=Scores(np.array(scores["times"], float), classes,
                          np.array(scores["probabilities"], np.float32).reshape(-1, len(classes))),
            shots=[Shot(**shot) for shot in data["shots"]],
        )


def find_shots(scores, model, duration, threshold=None, min_gap=None):
    events = detect_events(
        scores.times, scores.probabilities, duration, scores.classes,
        threshold=model.threshold if threshold is None else threshold,
        min_gap=model.min_gap if min_gap is None else min_gap,
    )
    return [Shot(event["time"], event["start"], event["end"], event["stroke"], event["score"]) for event in events]

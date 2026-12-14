"""Run the released model on videos."""
import numpy as np

from ._inference.features import FPS, RASTER
from ._inference.release import MANIFEST, verify_assets
from ._inference.video import observations, open_source, sampled_frames, score_rows
from .results import JOINT_NAMES, Analysis, Frame, Joint, ModelInfo, Point, Racket, Scores, VideoInfo, find_shots


class Analyzer:
    """The released model, loaded once and reusable for any number of videos.

    `model_dir` is an optional folder holding a copy of the released ONNX files.
    """

    def __init__(self, *, model_dir=None):
        from ._inference.onnx_models import ReleasedClassifier, ReleasedTrackers

        assets = verify_assets(model_dir)
        self._classifier = ReleasedClassifier(assets)
        self._trackers = ReleasedTrackers(assets)
        self.model = ModelInfo(MANIFEST["model"], MANIFEST["checkpoint_sha256"],
                               MANIFEST["threshold"], MANIFEST["minGap"])

    def analyze(self, video, *, mirrored=False, limit=None, on_progress=None):
        """Track the near player and classify their strokes in a video file.

        Set `mirrored` if the recording is horizontally flipped. Positions still refer to the
        video as stored. `limit` analyzes only the first seconds. `on_progress` is called with
        the finished fraction, from 0 to 1; an exception it raises stops the analysis.
        """
        if not isinstance(mirrored, bool):
            raise ValueError("Mirroring must be a boolean")
        source = open_source(video, limit)
        total = round(source.duration * FPS)
        frames = []

        def collect(rows):
            for row in rows:
                frames.append(_frame(len(frames), row, source, mirrored))
                yield row
                if on_progress is not None:
                    on_progress(len(frames) / total)

        samples = sampled_frames(source.path, source.fps, source.frames, source.duration, mirrored,
                                 fused=True, grid=True)
        try:
            times, probabilities = score_rows(self._classifier, collect(observations(samples, self._trackers)))
        finally:
            samples.close()
        scores = Scores(np.asarray(times, float), tuple(self._classifier.classes), probabilities)
        return Analysis(
            video=VideoInfo(source.path.name, source.fps, source.width, source.height, source.duration, mirrored),
            model=self.model, frames=frames, scores=scores,
            shots=find_shots(scores, self.model, source.duration),
        )


def analyze(video, *, model_dir=None, mirrored=False, limit=None, on_progress=None):
    """Analyze one video. To analyze several, create an `Analyzer` so the models load only once."""
    return Analyzer(model_dir=model_dir).analyze(video, mirrored=mirrored, limit=limit, on_progress=on_progress)


def _frame(index, row, source, mirrored):
    """Convert tracker output on the flipped, resized raster to pixels of the stored video."""
    width, height = RASTER

    def point(x, y):
        if mirrored:
            x = width - 1 - x
        return round(float(x) * source.width / width, 2), round(float(y) * source.height / height, 2)

    joints = box = ball = racket = None
    if row["joints"] is not None:
        joints = {name: Joint(*point(x, y), round(float(confidence), 4))
                  for name, (x, y, confidence) in zip(JOINT_NAMES, row["joints"])}
        (x0, y0), (x1, y1) = point(*row["box"][:2]), point(*row["box"][2:])
        box = min(x0, x1), y0, max(x0, x1), y1
    if row["ball"] is not None:
        ball = Point(*point(*row["ball"]["xy"]))
    if row["racket"] is not None:
        confidence = row["racket"]["confidence"]
        racket = Racket(*point(*row["racket"]["xy"]), None if confidence is None else round(float(confidence), 4),
                        estimated=row["racket"]["status"] != "detected")
    return Frame(index / FPS, row["source_frame"], joints, box, ball, racket)

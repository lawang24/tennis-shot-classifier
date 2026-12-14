from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tennis_shot_classifier import (
    JOINT_NAMES, Analysis, Analyzer, Frame, Joint, ModelInfo, Point, Racket, Scores, Shot, VideoInfo,
)
from tennis_shot_classifier._inference.release import MANIFEST


def example_analysis():
    joints = {name: Joint(index, index + .5, .9) for index, name in enumerate(JOINT_NAMES)}
    frames = [
        Frame(0.0, 0, None, None, None, None),
        Frame(1 / 30, 2, joints, (0.0, 1.0, 20.0, 30.0), Point(4.0, 5.0), Racket(6.0, 7.0, .8, False)),
        Frame(2 / 30, 4, joints, (0.0, 1.0, 20.0, 30.0), None, Racket(8.0, 9.0, None, True)),
    ]
    scores = Scores(np.array([2, 2 + 1/30, 4, 4 + 1/30, 6]), tuple(MANIFEST["classes"]), np.array([
        [.98, .01, .005, .005], [.96, .02, .01, .01], [.1, .1, .7, .1], [.2, .1, .6, .1], [.1, .1, .1, .7],
    ], np.float32))
    model = ModelInfo(MANIFEST["model"], MANIFEST["checkpoint_sha256"], MANIFEST["threshold"], MANIFEST["minGap"])
    return Analysis(VideoInfo("match.mp4", 60.0, 1280, 720, 10.0, False), model, frames, scores,
                    [Shot(2.0, .8, 2.9, "forehand", .98)])


def write_video(path, size, frames=45, fps=30):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.zeros((size[1], size[0], 3), np.uint8))
    writer.release()


class FakeTrackers:
    """Put every object at a known place on the 1920x1080 raster. The racket is missing on odd frames."""
    fused = True

    def __init__(self, assets):
        self.frames = 0

    def track_pose(self, frame, previous):
        joints = np.tile(np.array([480, 270, .75], np.float32), (len(JOINT_NAMES), 1))
        joints[11:13, 1] = 540  # Hips below the shoulders, so the pose can be normalized.
        return {"box": np.array([384, 216, 576, 864], np.float32), "keypoints": joints}, (480, 540)

    def track_ball_group(self, frames):
        return [(960, 540)] * 5

    def track_racket(self, frame, pose):
        self.frames += 1
        if self.frames % 2 == 0:
            return None
        return {"status": "detected", "confidence": np.float32(.5), "ellipse": {"center_xy": (192, 108)}}

    def flow_predict(self, gray, previous, current, head, ellipse):
        return np.asarray(head, float), ellipse, 1.0


class FakeClassifier:
    classes = MANIFEST["classes"]

    def __init__(self, assets):
        pass

    def predict_proba(self, windows):
        return np.tile(np.array([.97, .01, .01, .01], np.float32), (len(windows), 1))


class ResultTests(unittest.TestCase):
    def test_find_shots_uses_release_settings_unless_overridden(self):
        analysis = example_analysis()
        self.assertEqual(analysis.find_shots(), analysis.shots)
        self.assertEqual([(shot.time, shot.stroke) for shot in analysis.find_shots(threshold=.5)],
                         [(2, "forehand"), (4, "serve")])
        self.assertEqual(len(analysis.find_shots(threshold=.5, min_gap=3)), 1)
        with self.assertRaises(ValueError):
            analysis.find_shots(threshold=0)

    def test_scores_are_available_by_class(self):
        scores = example_analysis().scores
        np.testing.assert_array_equal(scores["serve"], scores.probabilities[:, 2])
        with self.assertRaises(KeyError):
            scores["volley"]

    def test_numpy_marks_missing_tracking(self):
        arrays = example_analysis().to_numpy()
        self.assertEqual(arrays["joints"].shape, (3, 17, 3))
        self.assertTrue(np.isnan(arrays["joints"][0]).all())
        np.testing.assert_allclose(arrays["joints"][1, 10], [10, 10.5, .9])
        np.testing.assert_array_equal(np.isnan(arrays["ball"][:, 0]), [True, False, True])
        np.testing.assert_array_equal(arrays["racket_estimated"], [False, False, True])
        np.testing.assert_array_equal(arrays["source_frames"], [0, 2, 4])

    def test_saved_analysis_round_trips(self):
        original = example_analysis()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "match.json"
            original.save(path)
            loaded = Analysis.load(path)
        for field in ("video", "model", "frames", "shots"):
            self.assertEqual(getattr(loaded, field), getattr(original, field))
        self.assertEqual(loaded.scores.classes, original.scores.classes)
        np.testing.assert_array_equal(loaded.scores.times, original.scores.times)
        np.testing.assert_array_equal(loaded.scores.probabilities, original.scores.probabilities)
        self.assertEqual(loaded.find_shots(threshold=.5), original.find_shots(threshold=.5))

    def test_load_rejects_other_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "other.json"
            path.write_text('{"events": []}')
            with self.assertRaisesRegex(ValueError, "Not a saved analysis"):
                Analysis.load(path)


class AnalyzerTests(unittest.TestCase):
    def analyzer(self):
        with patch("tennis_shot_classifier._inference.onnx_models.ReleasedTrackers", FakeTrackers), \
             patch("tennis_shot_classifier._inference.onnx_models.ReleasedClassifier", FakeClassifier):
            return Analyzer()

    def test_positions_are_in_stored_video_pixels(self):
        analyzer = self.analyzer()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "small.avi"
            write_video(path, (640, 360), frames=90)
            progress = []
            plain = analyzer.analyze(path, on_progress=progress.append)
            mirrored = analyzer.analyze(path, mirrored=True)
        self.assertEqual((plain.video.width, plain.video.height, plain.video.duration), (640, 360, 3))
        self.assertEqual(len(plain.frames), 90)
        frame = plain.frames[0]
        self.assertEqual(frame.joints["right_wrist"], (160, 90, .75))
        self.assertEqual(frame.player_box, (128, 72, 192, 288))
        self.assertEqual(frame.ball, (320, 180))
        self.assertEqual(frame.racket, Racket(64, 36, .5, False))
        self.assertEqual(plain.frames[1].racket, Racket(64, 36, None, True))
        flipped = mirrored.frames[0]
        self.assertEqual(flipped.joints["right_wrist"], (round((1919 - 480) / 3, 2), 90, .75))
        self.assertLess(flipped.player_box[0], flipped.player_box[2])
        self.assertEqual(progress, sorted(progress))
        self.assertEqual((len(progress), progress[-1]), (90, 1))
        self.assertEqual([frame.source_frame for frame in plain.frames], list(range(90)))
        self.assertEqual([shot.stroke for shot in plain.shots], ["forehand"])
        self.assertEqual(len(plain.scores), 31)

    def test_progress_callback_can_stop_the_analysis(self):
        class Stop(Exception):
            pass

        def stop(fraction):
            raise Stop

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "small.avi"
            write_video(path, (64, 64))
            with self.assertRaises(Stop):
                self.analyzer().analyze(path, on_progress=stop)

    def test_released_models_run_on_video_without_a_player(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty-court.avi"
            write_video(path, (64, 64), frames=2, fps=1)
            result = Analyzer().analyze(path)
            saved = Path(tmp) / "empty.json"
            result.save(saved)
            loaded = Analysis.load(saved)
        self.assertEqual(result.model.checkpoint, MANIFEST["checkpoint_sha256"])
        self.assertEqual(result.video.duration, 2)
        self.assertEqual((len(result.frames), len(result.scores), result.shots), (60, 0, []))
        self.assertTrue(all(frame.joints is None for frame in result.frames))
        self.assertEqual(loaded.scores.probabilities.shape, (0, 4))
        self.assertEqual(loaded.find_shots(), [])

    def test_invalid_input_is_rejected(self):
        analyzer = self.analyzer()
        with self.assertRaisesRegex(ValueError, "Could not open video"):
            analyzer.analyze("missing.mp4")
        for limit in (0, -1, float("nan")):
            with self.assertRaisesRegex(ValueError, "limit"):
                analyzer.analyze("missing.mp4", limit=limit)
        with self.assertRaisesRegex(ValueError, "boolean"):
            analyzer.analyze("missing.mp4", mirrored="yes")

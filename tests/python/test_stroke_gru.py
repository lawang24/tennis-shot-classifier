"""Checkpoint contract tests for the optional PyTorch tracker environment."""
from importlib.util import find_spec
from itertools import chain, repeat
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np


class StrokeGRUTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch"), "requires the stroke GRU environment")
    def test_existing_checkpoint_format_returns_named_probabilities(self):
        import torch
        from model.stroke_gru.classifier import CHANNELS, FRAMES, Checkpoint, StrokeGRU

        window = np.ones((FRAMES, CHANNELS), dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.pt"
            for fused in (False, True):
                for classes in (["serve", "forehand", "backhand"], ["no_shot", "serve", "forehand", "backhand"]):
                    with self.subTest(fused=fused, classes=classes):
                        network = StrokeGRU(CHANNELS, len(classes)).eval()
                        torch.save({"state_dict": network.state_dict(), "classes": classes, "fused": fused}, path)
                        checkpoint = Checkpoint(path)
                        actual = checkpoint.predict_window(window)
                        self.assertEqual(list(actual), classes)
                        x = torch.tensor(window).unsqueeze(0)
                        if not fused:
                            x[..., 68:] = 0
                        with torch.inference_mode():
                            expected = network(x).softmax(-1)[0].numpy()
                        np.testing.assert_array_equal(list(actual.values()), expected)
                        self.assertAlmostEqual(sum(actual.values()), 1, places=6)
                        self.assertTrue((window == 1).all())

    def test_joints_only_skips_all_object_tracking(self):
        from tennis_shot_classifier._inference.video import FrameSample, observations

        trackers = Mock(spec=["fused", "track_pose"])
        trackers.fused = False
        trackers.track_pose.return_value = (None, None)
        samples = [FrameSample(0, object(), (), 2), FrameSample(1, object(), (), 1)]
        rows = list(observations(samples, trackers))
        self.assertEqual(rows, [
            {"source_frame": index, "box": None, "joints": None, "ball": None, "racket": None} for index in (0, 0, 1)])
        self.assertEqual(trackers.track_pose.call_count, 2)

    def test_fused_tracks_native_triplets_and_reuses_repeated_observations(self):
        from tennis_shot_classifier._inference.video import observations, sampled_frames

        def frame_index(image):
            return int(image[0, 0, 0])

        for fps in (25, 30, 60):
            with self.subTest(fps=fps):
                capture = Mock()
                capture.read.side_effect = ((True, np.full((1, 1, 3), i, np.uint8)) for i in range(fps))
                trackers = Mock(fused=True)
                trackers.track_pose.return_value = (None, None)
                ball_calls = []

                def detect_ball(frame, prev1, prev2, previous_ball):
                    index = frame_index(frame)
                    ball_calls.append((index, frame_index(prev1), frame_index(prev2), previous_ball))
                    return (index, 0)

                trackers.track_ball.side_effect = detect_ball
                trackers.track_racket.return_value = None
                with patch("tennis_shot_classifier._inference.video.cv2.VideoCapture", return_value=capture), \
                     patch("tennis_shot_classifier._inference.video.RASTER", (1, 1)), \
                     patch("tennis_shot_classifier._inference.video.cv2.resize", side_effect=lambda image, size: image):
                    rows = list(observations(sampled_frames("video.mp4", fps, fps, 1, False, fused=True), trackers))

                grid = [min(fps - 1, int(step * fps / 30 + .5)) for step in range(30)]
                unique = list(dict.fromkeys(grid))
                self.assertEqual([frame_index(call.args[0]) for call in trackers.track_pose.call_args_list], unique)
                self.assertEqual([row["ball"] for row in rows], [
                    {"xy": (index, 0)} if index >= 2 else None for index in grid
                ])
                expected_calls = []
                for previous, current in zip(unique, unique[1:]):
                    if current >= 2:
                        previous_ball = (previous, 0) if current == previous + 1 and previous >= 2 else (None, None)
                        expected_calls.append((current, current - 1, current - 2, previous_ball))
                self.assertEqual(ball_calls, expected_calls)
                capture.release.assert_called_once()

    def test_grid_tracks_five_frame_groups_from_frame_zero(self):
        from tennis_shot_classifier._inference.video import observations, sampled_frames

        def frame_index(image):
            return int(image[0, 0, 0])

        # 28 frames at 30 fps ends inside a group, which repeats the final frame.
        for fps, frames in ((25, 25), (30, 30), (60, 60), (30, 28)):
            with self.subTest(fps=fps, frames=frames):
                capture = Mock()
                capture.read.side_effect = chain(
                    ((True, np.full((1, 1, 3), i, np.uint8)) for i in range(frames)), repeat((False, None)))
                trackers = Mock(fused=True)
                trackers.track_pose.return_value = (None, None)
                trackers.track_racket.return_value = None
                groups = []

                def detect_group(group):
                    indices = [frame_index(image) for image in group]
                    groups.append(indices)
                    return [(index, 0) if index % 3 else None for index in indices]

                trackers.track_ball_group.side_effect = detect_group
                duration = frames / fps
                with patch("tennis_shot_classifier._inference.video.cv2.VideoCapture", return_value=capture), \
                     patch("tennis_shot_classifier._inference.video.RASTER", (1, 1)), \
                     patch("tennis_shot_classifier._inference.video.cv2.resize", side_effect=lambda image, size, **_: image):
                    rows = list(observations(
                        sampled_frames("video.mp4", fps, frames, duration, False, fused=True, grid=True), trackers))

                grid = [min(frames - 1, int(step * fps / 30 + .5)) for step in range(round(duration * 30))]
                unique = list(dict.fromkeys(grid))
                self.assertEqual([frame_index(call.args[0]) for call in trackers.track_pose.call_args_list], unique)
                starts = sorted({index - index % 5 for index in unique})
                self.assertEqual(groups, [[min(frames - 1, s + k) for k in range(5)] for s in starts])
                self.assertEqual([row["ball"] for row in rows],
                                 [{"xy": (index, 0)} if index % 3 else None for index in grid])
                trackers.track_ball.assert_not_called()
                capture.release.assert_called_once()

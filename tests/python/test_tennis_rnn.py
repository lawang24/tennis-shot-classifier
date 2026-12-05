import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from demo.cli import main
from demo.events.events import decode_scores, detect_events
from demo.pipeline.tennis_rnn import collect_scores, iter_samples, pose_features


class TennisRNNTests(unittest.TestCase):
    def test_feature_order_and_left_hand_transform(self):
        points = np.arange(51, dtype=np.float32).reshape(17, 3) / 51
        points[:, 2] = 0  # Low confidence must not change the feature dimension.
        expected = points[[0, *range(5, 17)], :2]
        np.testing.assert_array_equal(pose_features(points), expected.reshape(26))
        reflected = pose_features(points, True).reshape(13, 2)
        np.testing.assert_array_equal(reflected[:, 0], expected[:, 0])
        np.testing.assert_allclose(reflected[:, 1], 1 - expected[:, 1])

    def test_neutral_serve_and_confident_runs(self):
        times = np.arange(8) / 30 + 1
        scores = np.array([[.001, .997, .001, .001], [.001, .995, .003, .001],
                           [.001, .001, .997, .001], [.001, .001, .001, .997],
                           [.001, .001, .001, .997], [.997, .001, .001, .001],
                           [.2, .3, .3, .2], [.2, .3, .3, .2]])
        events = decode_scores(times, scores, 2, min_gap=.01)
        self.assertEqual([e['stroke'] for e in events], ['forehand', 'unknown', 'backhand'])
        self.assertFalse(events[1]['include'])
        self.assertIn('serve', events[1]['reason'])
        self.assertEqual(events[0]['time'], 1)
        self.assertEqual(events[-1]['end'], 2)
        self.assertEqual(len(decode_scores(times, scores, 2, min_gap=2)), 1)

    def test_event_detector_uses_checkpoint_class_order(self):
        scores = [[.01, .97, .01, .01], [.02, .01, .01, .96]]
        events = detect_events([1, 2], scores, 3, ("backhand", "no_shot", "forehand", "serve"),
                               threshold=.8, min_gap=.5)
        self.assertEqual([event["stroke"] for event in events], ["serve"])
        events = detect_events([1], [[.02, .01, .97]], 3, ("forehand", "backhand", "serve"),
                               threshold=.8, min_gap=.5)
        self.assertEqual(events[0]["stroke"], "serve")

    def test_missing_pose_gap_splits_runs(self):
        events = decode_scores([1, 4], np.array([[.999, 0, .001, 0]] * 2), 6)
        self.assertEqual([e['time'] for e in events], [1, 4])
        self.assertEqual(decode_scores([], np.empty((0, 4)), 1), [])

    def test_sampling_is_30hz_at_low_and_high_source_fps(self):
        class Capture:
            def __init__(self): self.index, self.closed = -1, False
            def grab(self): self.index += 1; return True
            def retrieve(self): return True, self.index
            def release(self): self.closed = True
        for fps in (15, 30, 60):
            cap = Capture()
            with patch('demo.pipeline.tennis_rnn.cv2.VideoCapture', return_value=cap):
                samples = list(iter_samples('test', {'fps': fps, 'frames': fps * 2}, 2))
            self.assertEqual(len(samples), 60)
            self.assertAlmostEqual(samples[-1][0], 59 / 30)
            self.assertEqual([s[1] for s in samples], [int(i * fps / 30) for i in range(60)])
            self.assertTrue(cap.closed)

    def test_cache_rejects_different_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'video.mp4'; source.write_bytes(b'video')
            cache = Path(folder) / 'scores.npz'
            np.savez(cache, identity=json.dumps({'version': -1}))
            args = SimpleNamespace(limit=None, mirrored=False, handedness='right', player='near', min_player_height=.2)
            with self.assertRaisesRegex(ValueError, 'cache settings/input differ'):
                collect_scores(source, {'duration': 2, 'fps': 30}, args, cache)

    def test_cli_returns_versioned_json_and_forwards_video_settings(self):
        result = {"model": "tennis-rnn-v1", "events": [{"time": 1, "stroke": "forehand"}]}
        with patch("demo.cli.recognize_video", return_value=result) as recognize:
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                main(["predict", "video.mp4", "--handedness", "left", "--mirrored", "--limit", "4"])
            self.assertEqual(json.loads(stdout.getvalue()), result)
            recognize.assert_called_once_with(
                Path("video.mp4"), model_dir=None, handedness="left", mirrored=True, limit=4, checkpoint=None, trackers=None,
                threshold=.98, min_gap=2.0
            )

    def test_cli_rejects_unsupported_settings(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["predict", "video.mp4", "--handedness", "unknown"])


if __name__ == '__main__': unittest.main()

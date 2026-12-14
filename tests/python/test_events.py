import unittest

import numpy as np

from tennis_shot_classifier._inference.events import decode_scores, detect_events


class EventTests(unittest.TestCase):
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

import unittest

from tennis_shot_classifier._inference.video import FrameSample
from model.training.run_continuous_benchmark import passage_samples


class ContinuousSamplingTest(unittest.TestCase):
    def test_slice_preserves_partial_repeated_frames_and_native_indices(self):
        frames = [FrameSample(i, None, (), n) for i, n in enumerate([3, 2, 3, 1])]
        samples = list(passage_samples(frames, 2, 7))
        self.assertEqual([(s.source_index, s.repetitions) for s in samples], [(0, 1), (1, 2), (2, 2)])
        self.assertEqual(frames[0].repetitions, 3)

    def test_short_source_cannot_score_as_missing_strokes(self):
        with self.assertRaisesRegex(ValueError, "Recording ended"):
            list(passage_samples([FrameSample(0, None, (), 1)], 0, 2))

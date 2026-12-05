import json
import unittest

from model.training import locked_benchmark
from model.training.score_holdout_passages import score_passages

from tests.python.benchmark_fixture import use_synthetic_benchmark


class HoldoutPassagesTest(unittest.TestCase):
    def setUp(self):
        use_synthetic_benchmark(self)
        index = json.loads((locked_benchmark.BENCHMARK_DIR / "passages/index.json").read_bytes())
        self.submission = {
            "benchmark_sha256": locked_benchmark.BENCHMARK_SHA256,
            "checkpoint_sha256": "0" * 64,
            "settings_sha256": "1" * 64,
            "passages": {
                p["id"]: {"media_sha256": p["media_sha256"], "classified_window_centers": [], "events": []}
                for p in index["passages"]
            },
        }

    def test_wrong_classes_count_as_misses_and_uncertain_extras_are_masked(self):
        passage = self.submission["passages"]["example"]
        passage["events"] = [
            {"time": 2, "label": "backhand"},  # Inclusive endpoint of an uncertain interval.
            {"time": 4.5, "label": "forehand"},  # Another candidate for the 5 contact.
            {"time": 5, "label": "backhand"},  # Timing takes precedence over class agreement.
            {"time": 9, "label": "forehand"},
        ]
        passage["classified_window_centers"] = [4.5, 5, 9, 12]
        report = score_passages(self.submission)
        self.assertEqual(report["reviewed_seconds"], 19)
        self.assertEqual({k: v["support"] for k, v in report["per_class"].items()},
                         {"forehand": 2, "backhand": 1, "serve": 1})
        self.assertEqual(report["per_class"]["forehand"]["missed"], 1)
        self.assertEqual(report["false_calls"], 2)
        self.assertAlmostEqual(report["false_calls_per_reviewed_minute"], 120 / 19)
        self.assertEqual(report["unscored_uncertain"], 1)
        self.assertEqual(report["tracking_failures"], 1)

    def test_requires_complete_predictions_and_hashed_media(self):
        bad_passage = self.submission["passages"].pop("example")
        with self.assertRaisesRegex(ValueError, "exactly"):
            score_passages(self.submission)
        bad_passage["media_sha256"] = "e" * 64
        self.submission["passages"]["example"] = bad_passage
        with self.assertRaisesRegex(ValueError, "Recording hash"):
            score_passages(self.submission)

    def test_foreign_benchmark_rejected(self):
        self.submission["benchmark_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "different benchmark"):
            score_passages(self.submission)

import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from model.training import locked_benchmark as benchmark

from tests.python.benchmark_fixture import use_synthetic_benchmark


class LockedBenchmarkTest(unittest.TestCase):
    def setUp(self):
        use_synthetic_benchmark(self)

    def test_changed_reference_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "benchmark"
            shutil.copytree(benchmark.BENCHMARK_DIR, folder)
            with patch.object(benchmark, "BENCHMARK_DIR", folder):
                with (folder / "windows.csv").open("a") as stream:
                    stream.write("\n")
                with self.assertRaisesRegex(ValueError, "windows.csv"):
                    benchmark.load_benchmark()
                (folder / "benchmark.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "benchmark.json"):
                    benchmark.load_benchmark()

    def test_predictions_must_cover_the_exact_frozen_membership(self):
        rows = [{"clip_id": row["clip_id"], "prediction": "tracking_failure"}
                for row in benchmark.centered_windows()]
        submission = {
            "benchmark_sha256": benchmark.BENCHMARK_SHA256,
            "checkpoint_sha256": "1" * 64,
            "predictions": rows,
        }
        score = benchmark.score_centered(submission)
        self.assertEqual(score["tracking_failures"], 2)
        self.assertIsNone(score["accuracy_tracked"])
        for invalid in (rows[:-1], [*rows, rows[0]], [*rows[:-1], dict(rows[-1], clip_id="other")],
                        [*rows[:-1], dict(rows[-1], prediction="unknown")]):
            with self.subTest(last=invalid[-1]), self.assertRaises(ValueError):
                benchmark.score_centered(dict(submission, predictions=invalid))
        with self.assertRaisesRegex(ValueError, "benchmark"):
            benchmark.score_centered(dict(submission, benchmark_sha256="0" * 64))

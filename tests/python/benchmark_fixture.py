"""Point benchmark consumers at small synthetic references for a single test."""

from pathlib import Path
from unittest.mock import patch

from model.training import locked_benchmark, score_holdout_passages


DIRECTORY = Path(__file__).resolve().parents[1] / "fixtures/synthetic-benchmark"
DIGEST = "8709b8af3403ba5bfb672144f5bf5e52d5bf664d63a52c00ab1fd0f410cd97b7"


def use_synthetic_benchmark(test):
    for module in (locked_benchmark, score_holdout_passages):
        overrides = patch.multiple(module, BENCHMARK_DIR=DIRECTORY, BENCHMARK_SHA256=DIGEST)
        overrides.start()
        test.addCleanup(overrides.stop)

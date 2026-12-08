"""Point benchmark consumers at small synthetic references for a single test."""

from pathlib import Path
from unittest.mock import patch

from model.training import locked_benchmark, score_holdout_passages


DIRECTORY = Path(__file__).resolve().parents[1] / "fixtures/synthetic-benchmark"
DIGEST = "52f89180670c8c65d7cb8e6f8410597a0e6f2ed36569a4199d3cfa64541c6651"


def use_synthetic_benchmark(test):
    for overrides in (
        patch.multiple(locked_benchmark, BENCHMARK_DIR=DIRECTORY, BENCHMARK_SHA256=DIGEST),
        patch.multiple(score_holdout_passages, BENCHMARK_DIR=DIRECTORY,
                       ORIGINAL_PASSAGE_SHA256="a780f612d3dc2773f7be028b425886f2c6d5e8e83bf1ff95fdadb82f74cddfd6", BENCHMARK_SHA256=DIGEST),
    ):
        overrides.start()
        test.addCleanup(overrides.stop)

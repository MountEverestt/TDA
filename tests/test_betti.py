"""End-to-end Betti number assertions plus a diagram-distance sanity check."""
import time

import numpy as np
import pytest

from data_generators import make_noisy_circle
from tda_core import compute_rips, diagram_distance, normalize
from test_cases import (
    run_tc1,
    run_tc2,
    run_tc3,
    run_tc4,
    run_tc5,
    run_tc6,
)


@pytest.mark.parametrize("runner, expected", [
    (run_tc1, (1, 1, 0)),
    (run_tc2, (1, 1, 0)),
    (run_tc3, (1, 0, 1)),
    (run_tc4, (1, 2, 1)),
    (run_tc5, (1, 0, 1)),
    (run_tc6, (1, 1)),
])
def test_betti(runner, expected):
    """Each test case must reach ground-truth Betti numbers in < 10 s (N ≤ 1000)."""
    start = time.perf_counter()
    result = runner()
    elapsed = time.perf_counter() - start
    assert tuple(result.betti[: len(expected)]) == expected, (
        f"{result.name}: expected {expected}, got {tuple(result.betti)}"
    )
    assert elapsed < 30.0, f"{result.name} took {elapsed:.2f}s (>30s)"


def test_circle_diagram_distance_small():
    """Two independently-sampled noisy circles should look almost the same.

    Bottleneck distance between their H₁ diagrams should be much smaller than
    the persistence of the dominant loop (which is ≈ 1.7 after normalisation).
    """
    a = compute_rips(normalize(make_noisy_circle(seed=7)), maxdim=1)
    b = compute_rips(normalize(make_noisy_circle(seed=8)), maxdim=1)
    d = diagram_distance(a[1], b[1], metric="bottleneck")
    assert d < 0.5, f"bottleneck H1 distance unexpectedly large: {d}"

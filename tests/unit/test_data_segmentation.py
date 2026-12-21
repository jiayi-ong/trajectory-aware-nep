"""Tests for the change-point segmentation kernels of notebook 05 (exact dynamic program and segmentation metrics)."""
import itertools

import numpy as np
import pytest

from nep_data.segmentation import (causal_partitions, matched_boundaries, median_cost_matrix, optimal_partition, pk,
                                  window_diff)


def direct_cost(values: np.ndarray) -> float:
    return float(np.abs(values - np.median(values)).sum())


def objective(locations: np.ndarray, scores: np.ndarray, cuts: tuple[int, ...], lam: float, beta: float) -> float:
    """lambda * sum of segment costs - sum of the cut scores + beta * number of cuts (run_0002 section 5.4)."""
    edges = [0, *cuts, len(locations)]
    segment_cost = sum(direct_cost(locations[a:b]) for a, b in zip(edges, edges[1:]))
    return lam * segment_cost - sum(scores[c] for c in cuts) + beta * len(cuts)


def test_median_cost_matrix_matches_direct_computation() -> None:
    locations = np.array([3.0, 10.0, 4.0, 4.0, 50.0, 51.0, 2.0])
    cost = median_cost_matrix(locations)
    for i in range(len(locations)):
        for j in range(i + 1, len(locations) + 1):
            assert cost[i, j] == pytest.approx(direct_cost(locations[i:j]))


@pytest.mark.parametrize("seed", range(6))
def test_optimal_partition_matches_brute_force(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 9))
    locations = rng.choice([0.0, 5.0, 40.0, 80.0], size=n) + rng.normal(0, 2, size=n)
    scores = rng.normal(0, 2, size=n)
    lam, beta = float(rng.uniform(0.05, 1)), float(rng.uniform(0, 3))
    best = min((objective(locations, scores, cuts, lam, beta), cuts)
               for size in range(n) for cuts in itertools.combinations(range(1, n), size))
    found = optimal_partition(median_cost_matrix(locations), scores, lam, beta)
    assert objective(locations, scores, tuple(found), lam, beta) == pytest.approx(best[0])


def test_optimal_partition_extremes() -> None:
    locations = np.array([0.0, 0.0, 100.0, 100.0])
    scores = np.zeros(4)
    assert optimal_partition(median_cost_matrix(locations), scores, lam=1.0, beta=1.0) == [2]
    assert optimal_partition(median_cost_matrix(locations), scores, lam=1.0, beta=1e6) == []
    # With no segment cost, a cut is kept exactly when its score exceeds beta (plain thresholding).
    scores = np.array([0.0, 3.0, 0.5, 2.0])
    assert optimal_partition(median_cost_matrix(locations), scores, lam=0.0, beta=1.0) == [1, 3]


def test_segmentation_metrics_on_known_cases() -> None:
    n = 10
    assert pk([5], [5], n, 2) == 0.0 and window_diff([5], [5], n, 2) == 0.0
    # Hypothesis misses the only boundary: windows (i, i+2] that contain position 5 disagree, i = 3, 4 of 8 windows.
    assert pk([5], [], n, 2) == pytest.approx(2 / 8)
    assert window_diff([5], [], n, 2) == pytest.approx(2 / 8)
    # An extra reference boundary at 4: window (2, 4] disagrees for both measures; window (3, 5] holds two
    # reference boundaries against one, which only WindowDiff counts.
    assert pk([4, 5], [5], n, 2) == pytest.approx(1 / 8)
    assert window_diff([4, 5], [5], n, 2) == pytest.approx(2 / 8)


def test_matched_boundaries_with_tolerance() -> None:
    assert matched_boundaries(reference=[3, 8], hypothesis=[4, 6], tolerance=1) == 1
    assert matched_boundaries(reference=[3, 8], hypothesis=[4, 6], tolerance=2) == 2
    # One hypothesis boundary may match only one reference boundary, and vice versa.
    assert matched_boundaries(reference=[3, 4], hypothesis=[4], tolerance=1) == 1
    assert matched_boundaries(reference=[4], hypothesis=[3, 4, 5], tolerance=1) == 1
    assert matched_boundaries(reference=[], hypothesis=[2], tolerance=1) == 0


@pytest.mark.parametrize("seed", range(4))
def test_causal_partitions_equal_the_optimum_of_each_prefix(seed: int) -> None:
    rng = np.random.default_rng(100 + seed)
    n = 9
    locations = rng.choice([0.0, 30.0, 90.0], size=n) + rng.normal(0, 3, size=n)
    scores = rng.normal(0, 2, size=n)
    lam, beta = 0.2, 1.0
    prefixes = causal_partitions(median_cost_matrix(locations), scores, lam, beta)
    assert len(prefixes) == n
    for a in range(1, n + 1):
        alone = optimal_partition(median_cost_matrix(locations[:a]), scores[:a], lam, beta)
        assert prefixes[a - 1] == alone
    assert prefixes[-1] == optimal_partition(median_cost_matrix(locations), scores, lam, beta)

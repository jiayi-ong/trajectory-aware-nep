"""Tests for the segment typology kernels of notebook 06 (percentiles, Gower distance, PAM, silhouette)."""
import itertools

import numpy as np
import pytest

from nep_data.clustering import gower_distances, pam, percentile_ranks, silhouette


def test_percentile_ranks_use_mid_ranks_and_clip() -> None:
    reference = np.array([1.0, 2.0, 2.0, 3.0])
    assert percentile_ranks(reference, np.array([0.0, 1.0, 2.0, 3.0, 4.0])).tolist() == [0.0, 0.125, 0.5, 0.875, 1.0]
    # Order of the reference does not matter.
    assert percentile_ranks(reference[::-1], np.array([2.5])).tolist() == [0.75]


def test_gower_distances_by_hand() -> None:
    a = np.array([[0.0, 1.0, 2.0], [0.5, 0.0, 1.0]])
    b = np.array([[1.0, 1.0, 2.0]])
    # Columns: numeric, 0/1 flag (numeric), category code.
    got = gower_distances(a, b, [False, False, True])
    assert got[:, 0] == pytest.approx([1.0 / 3, (0.5 + 1 + 1) / 3])
    assert gower_distances(a, a, [False, False, True]).diagonal() == pytest.approx([0.0, 0.0])


def total_cost(distances: np.ndarray, medoids: list[int]) -> float:
    return float(distances[medoids].min(axis=0).sum())


def test_pam_recovers_separated_groups() -> None:
    rng = np.random.default_rng(0)
    points = np.concatenate([rng.normal(center, 0.3, size=(20, 2)) for center in [(0, 0), (6, 0), (0, 6)]])
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    medoids, cost = pam(distances, 3)
    labels = distances[medoids].argmin(axis=0)
    assert sorted(np.bincount(labels).tolist()) == [20, 20, 20]
    assert all(len(set(labels[g * 20:(g + 1) * 20])) == 1 for g in range(3))
    assert cost == pytest.approx(total_cost(distances, list(medoids)))


@pytest.mark.parametrize("seed", range(4))
def test_pam_ends_at_a_swap_local_optimum(seed: int) -> None:
    rng = np.random.default_rng(seed)
    points = rng.uniform(0, 1, size=(25, 2))
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    medoids, cost = pam(distances, 3)
    others = [o for o in range(len(points)) if o not in medoids]
    for i, o in itertools.product(range(3), others):
        swapped = list(medoids)
        swapped[i] = o
        assert total_cost(distances, swapped) >= cost - 1e-9


def test_pam_matches_brute_force_on_small_data() -> None:
    rng = np.random.default_rng(7)
    points = rng.uniform(0, 1, size=(10, 2))
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    best = min(total_cost(distances, list(c)) for c in itertools.combinations(range(10), 2))
    assert pam(distances, 2)[1] == pytest.approx(best)


def plain_silhouette(distances: np.ndarray, labels: np.ndarray) -> float:
    values = []
    for j in range(len(labels)):
        own = [i for i in range(len(labels)) if labels[i] == labels[j] and i != j]
        if not own:
            values.append(0.0)
            continue
        a = np.mean(distances[j, own])
        b = min(np.mean(distances[j, labels == c]) for c in set(labels) if c != labels[j])
        values.append((b - a) / max(a, b))
    return float(np.mean(values))


def test_silhouette_matches_the_definition() -> None:
    rng = np.random.default_rng(3)
    points = rng.uniform(0, 1, size=(15, 2))
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    labels = np.array([0] * 6 + [1] * 8 + [2])  # cluster 2 is a singleton
    assert silhouette(distances, labels) == pytest.approx(plain_silhouette(distances, labels))

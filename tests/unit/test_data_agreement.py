"""Tests for Cohen's kappa and the cluster-bootstrap interval of nep_data.agreement."""
import numpy as np
import pandas as pd
import pytest

from nep_data.agreement import cluster_interval, cohen_kappa


def test_kappa_known_values() -> None:
    assert cohen_kappa([True, True, False, False], [True, True, False, False]) == pytest.approx(1.0)
    # p_o = 3/4; p_e = 0.5 * 0.25 + 0.5 * 0.75 = 0.5; kappa = (0.75 - 0.5) / 0.5
    assert cohen_kappa([True, True, False, False], [True, False, False, False]) == pytest.approx(0.5)
    assert np.isnan(cohen_kappa([True, True], [True, True]))  # chance agreement is 1: undefined


def test_cluster_interval_is_deterministic_and_resamples_whole_clusters() -> None:
    frame = pd.DataFrame({"cluster": np.repeat(["a", "b", "c", "d"], 5), "y": np.repeat([0.0, 1.0, 2.0, 3.0], 5)})
    first = cluster_interval(frame, "cluster", lambda f: f["y"].mean(), n_replicates=500, seed=1, confidence=0.9)
    second = cluster_interval(frame, "cluster", lambda f: f["y"].mean(), n_replicates=500, seed=1, confidence=0.9)
    assert first == second
    low, high = first
    assert 0.0 <= low < 1.5 < high <= 3.0
    # A constant statistic has a zero-width interval.
    assert cluster_interval(frame, "cluster", lambda f: 7.0, 50, 1, 0.9) == (7.0, 7.0)

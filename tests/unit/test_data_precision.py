"""Tests for the intraclass correlation and the design effect (nep_data.precision)."""
import numpy as np
import pytest

from nep_data.precision import design_effect, icc_anova


def test_icc_by_hand() -> None:
    # Group means 2 and 6, grand mean 4: MS_B = 16, MS_W = 2, n0 = 2, ICC = 14 / 18.
    assert icc_anova(np.array([1.0, 3.0, 5.0, 7.0]), np.array(["a", "a", "b", "b"])) == pytest.approx(14 / 18)


def test_icc_extremes() -> None:
    assert icc_anova(np.array([1.0, 1.0, 5.0, 5.0, 9.0, 9.0]), np.array([0, 0, 1, 1, 2, 2])) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(200), 10)
    assert abs(icc_anova(rng.normal(size=2000), groups)) < 0.05


def test_icc_recovers_a_known_value() -> None:
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(400), 8)
    values = rng.normal(0, np.sqrt(0.3), 400)[groups] + rng.normal(0, np.sqrt(0.7), len(groups))
    assert icc_anova(values, groups) == pytest.approx(0.3, abs=0.05)


def test_design_effect() -> None:
    assert design_effect(np.array([2, 2]), 0.5) == pytest.approx(1.5)
    assert design_effect(np.array([1, 3]), 0.5) == pytest.approx(1 + (10 / 4 - 1) * 0.5)  # m* = 2.5
    assert design_effect(np.array([5, 5, 5]), -0.1) == 1.0
    assert design_effect(np.array([1, 1, 1]), 0.9) == 1.0  # one anchor per cluster: no clustering


def test_effective_sample_size_with_equal_weights_is_n_over_the_design_effect():
    from nep_data.precision import effective_sample_size
    groups = np.array(["a"] * 4 + ["b"] * 2)
    weights = np.ones(6)
    expected = 6 / design_effect(np.array([4, 2]), 0.3)
    assert effective_sample_size(weights, groups, 0.3) == pytest.approx(expected)


def test_effective_sample_size_without_clustering_is_kish():
    from nep_data.precision import effective_sample_size
    weights = np.array([1.0, 1.0, 2.0, 4.0])
    assert effective_sample_size(weights, np.array(["a", "a", "b", "c"]), 0.0) == pytest.approx(8.0 ** 2 / 22.0)


def test_effective_sample_size_with_full_clustering_counts_group_totals():
    from nep_data.precision import effective_sample_size
    weights = np.array([1.0, 1.0, 2.0, 4.0])
    assert effective_sample_size(weights, np.array(["a", "a", "b", "c"]), 1.0) == pytest.approx(8.0 ** 2 / (4 + 4 + 16))


def test_a_negative_icc_counts_as_zero():
    from nep_data.precision import effective_sample_size
    weights, groups = np.ones(4), np.array(["a", "a", "b", "b"])
    assert effective_sample_size(weights, groups, -0.2) == pytest.approx(4.0)

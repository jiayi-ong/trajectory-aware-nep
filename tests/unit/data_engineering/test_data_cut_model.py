"""Tests for nep_data.cut_model: the penalised logistic fit, grouped folds, average precision and rate thresholds."""
import numpy as np
import pytest

from nep_data.cut_model import average_precision, fit_ridge_logistic, grouped_folds, rate_threshold
from nep_traj_analysis.discrimination import fit_logistic


def _data(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    p = 1 / (1 + np.exp(-(-1.0 + 1.5 * x[:, 0] - 0.5 * x[:, 1])))
    return x, (rng.random(n) < p).astype(float)


def test_a_tiny_penalty_gives_the_maximum_likelihood_fit():
    x, y = _data()
    expected, _ = fit_logistic(x, y)
    assert np.allclose(fit_ridge_logistic(x, y, lam=1e-9), expected, atol=1e-5)


def test_a_larger_penalty_shrinks_the_slopes():
    x, y = _data()
    small, large = fit_ridge_logistic(x, y, lam=1.0), fit_ridge_logistic(x, y, lam=100.0)
    assert np.all(np.abs(large[1:]) < np.abs(small[1:]))


def test_the_intercept_is_not_penalised():
    x, y = _data()
    coef = fit_ridge_logistic(x, y, lam=1e9)
    assert np.allclose(coef[1:], 0, atol=1e-6)
    assert coef[0] == pytest.approx(np.log(y.mean() / (1 - y.mean())), abs=1e-6)


def test_perfectly_separated_data_still_give_finite_coefficients():
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    assert np.all(np.isfinite(fit_ridge_logistic(x, y, lam=1.0)))


def test_grouped_folds_keep_each_group_in_one_fold():
    groups = np.array(["a", "a", "b", "c", "c", "c", "d", "e", "f", "f"])
    folds = grouped_folds(groups, n_folds=3, seed=1)
    for group in np.unique(groups):
        assert len(set(folds[groups == group])) == 1
    assert set(folds) == {0, 1, 2}
    assert np.array_equal(folds, grouped_folds(groups, n_folds=3, seed=1))


def test_average_precision_of_a_known_ranking():
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    positive = np.array([True, False, True, False])
    assert average_precision(scores, positive) == pytest.approx((1 / 1 + 2 / 3) / 2)


def test_average_precision_counts_tied_scores_as_one_threshold():
    scores = np.array([0.5, 0.5, 0.1])
    positive = np.array([True, False, False])
    assert average_precision(scores, positive) == pytest.approx(0.5)


def test_rate_threshold_matches_the_weighted_rate():
    scores = np.arange(1, 11) / 10
    assert rate_threshold(scores, np.ones(10), rate=0.3) == pytest.approx(0.8)
    weights = np.ones(10)
    weights[-1] = 7.0  # the top score alone carries 7 / 16 of the weight
    assert rate_threshold(scores, weights, rate=0.4) == pytest.approx(1.0)

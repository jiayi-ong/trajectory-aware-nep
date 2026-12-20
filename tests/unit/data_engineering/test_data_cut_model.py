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


def test_standardize_uses_the_training_rows_only():
    from nep_data.cut_model import standardize
    train = np.array([[0.0, 5.0], [2.0, 5.0]])
    other = np.array([[4.0, 7.0]])
    scaled_train, scaled_other = standardize(train, other)
    assert np.allclose(scaled_train[:, 0], [-1, 1])
    assert scaled_other[0, 0] == pytest.approx(3.0)
    assert np.allclose(scaled_train[:, 1], 0) and scaled_other[0, 1] == pytest.approx(2.0)  # a constant column keeps scale 1


def test_log_loss_of_known_predictions():
    from nep_data.cut_model import log_loss
    assert log_loss(np.array([0.5, 0.5]), np.array([0.0, 1.0])) == pytest.approx(np.log(2))


def test_nested_predictions_cover_every_row_with_a_lambda_from_the_grid():
    from nep_data.cut_model import nested_predictions
    x, y = _data(300, seed=3)
    groups = np.repeat(np.arange(30), 10)
    predictions, chosen = nested_predictions(x, y, groups, lambdas=[0.1, 10.0], n_folds=5, seed=7)
    assert predictions.shape == (300,) and np.all((predictions > 0) & (predictions < 1))
    assert len(chosen) == 5 and set(chosen) <= {0.1, 10.0}
    again, _ = nested_predictions(x, y, groups, lambdas=[0.1, 10.0], n_folds=5, seed=7)
    assert np.array_equal(predictions, again)


def test_out_of_fold_predictions_never_see_their_own_group():
    from nep_data.cut_model import out_of_fold_predictions
    # Each group has its own indicator column and its own label, so a model can predict a row's label only by
    # having seen that row's group. Out of fold, it never has: the prediction stays far from the label.
    groups = np.repeat(np.arange(10), 20)
    y = (groups % 2).astype(float)
    x = np.eye(10)[groups]
    folds = grouped_folds(groups, n_folds=5, seed=0)
    predictions = out_of_fold_predictions(x, y, folds, lam=1e-3)
    assert np.all(np.abs(predictions - y) > 0.2)


def test_a_tree_finds_a_clean_split():
    from nep_data.cut_model import fit_tree, predict_tree
    x = np.array([[0.1], [0.2], [0.3], [0.4], [0.6], [0.7], [0.8], [0.9]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
    tree = fit_tree(x, y, depth=1, min_leaf=2)
    p = predict_tree(tree, np.array([[0.15], [0.85]]))
    assert p[0] < 0.25 and p[1] > 0.75


def test_a_tree_of_depth_zero_predicts_the_smoothed_base_rate():
    from nep_data.cut_model import fit_tree, predict_tree
    x, y = np.zeros((10, 1)), np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    assert predict_tree(fit_tree(x, y, depth=0, min_leaf=1), x[:1])[0] == pytest.approx((2 + 1) / (10 + 2))


def test_a_tree_never_makes_a_leaf_smaller_than_min_leaf():
    from nep_data.cut_model import fit_tree
    x = np.arange(10, dtype=float)[:, None]
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)  # the best split would isolate row 0
    tree = fit_tree(x, y, depth=3, min_leaf=3)
    def leaf_sizes(node: dict) -> list[int]:
        return [node["n"]] if "feature" not in node else leaf_sizes(node["left"]) + leaf_sizes(node["right"])
    assert min(leaf_sizes(tree)) >= 3

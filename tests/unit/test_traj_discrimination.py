"""Tests for the boundary discrimination helpers. Expected values are derived by hand or from closed forms."""
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import mannwhitneyu

from nep_eval.analysis.bootstrap import cluster_bootstrap
from nep_traj_analysis.discrimination import (
    auc, auc_gain_spec, auc_spec, fit_logistic, holm, leave_one_cluster_out, predict_logistic,
)


def test_auc_counts_ties_as_half() -> None:
    """Positives [3, 2] against negatives [1, 2]: pairs 3>1, 3>2, 2>1 win and 2=2 ties, so (3 + 0.5) / 4."""
    assert auc(np.array([3, 2, 1, 2]), np.array([True, True, False, False])) == 0.875


def test_auc_of_a_constant_feature_is_one_half() -> None:
    """Every pair ties, so every pair counts half."""
    assert auc(np.array([5.0, 5.0, 5.0]), np.array([True, False, False])) == 0.5


def test_auc_equals_mann_whitney_u_over_pairs() -> None:
    """AUC = U / (n_pos * n_neg), with scipy's U for the positive sample; integers make ties likely."""
    rng = np.random.default_rng(1)
    scores = rng.integers(0, 6, size=40)
    positive = rng.random(40) < 0.3
    u = mannwhitneyu(scores[positive], scores[~positive]).statistic
    assert auc(scores, positive) == pytest.approx(u / (positive.sum() * (~positive).sum()))


def test_auc_needs_both_classes_and_no_missing_values() -> None:
    """There is no AUC without a positive and a negative, and a missing score is an error, not a guess."""
    with pytest.raises(ValueError, match="both"):
        auc(np.array([1.0, 2.0]), np.array([True, True]))
    with pytest.raises(ValueError, match="missing"):
        auc(np.array([1.0, np.nan]), np.array([True, False]))


def test_holm_textbook_example() -> None:
    """Sorted 0.01, 0.03, 0.04 times 3, 2, 1 give 0.03, 0.06, 0.04; the running maximum makes the last 0.06."""
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_holm_skips_missing_p_values_and_caps_at_one() -> None:
    """A missing p-value stays missing and is not counted in the family size."""
    adjusted = holm([0.01, float("nan"), 0.6])
    assert adjusted[0] == pytest.approx(0.02) and math.isnan(adjusted[1]) and adjusted[2] == 0.6
    assert holm([0.7, 0.8]) == pytest.approx([1.0, 1.0])


def test_fit_logistic_with_one_binary_covariate_matches_log_odds() -> None:
    """x = 0: 1 of 4 positive; x = 1: 3 of 4 positive. The MLE reproduces both shares exactly."""
    x = np.array([[0.0]] * 4 + [[1.0]] * 4)
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    coef, log_likelihood = fit_logistic(x, y)
    assert coef[0] == pytest.approx(math.log(1 / 3))           # logit(1/4)
    assert coef[1] == pytest.approx(2 * math.log(3))           # logit(3/4) - logit(1/4)
    assert log_likelihood == pytest.approx(2 * (math.log(1 / 4) + 3 * math.log(3 / 4)))
    assert predict_logistic(coef, np.array([[0.0], [1.0]])) == pytest.approx([0.25, 0.75])


def test_fit_logistic_without_covariates_is_the_positive_share() -> None:
    """An intercept-only model predicts the share of positives, 2 of 5."""
    coef, _ = fit_logistic(np.empty((5, 0)), np.array([1, 1, 0, 0, 0]))
    assert coef == pytest.approx([math.log(2 / 3)])


def test_fit_logistic_refuses_perfect_separation() -> None:
    """When x separates the classes, the coefficients grow without limit, so there is no estimate."""
    with pytest.raises(ValueError, match="converge"):
        fit_logistic(np.array([[0.0], [0.0], [1.0], [1.0]]), np.array([0, 0, 1, 1]))


def test_leave_one_cluster_out_predicts_from_the_other_clusters() -> None:
    """Intercept only: each cluster gets the positive share of the other clusters' rows."""
    clusters = np.array(["a", "a", "b", "b", "b", "c"])
    y = np.array([1, 1, 0, 0, 1, 0])
    predictions = leave_one_cluster_out(np.empty((6, 0)), y, clusters)
    # a: b and c have 1 of 4; b: a and c have 2 of 3; c: a and b have 3 of 5.
    assert predictions == pytest.approx([1 / 4, 1 / 4, 2 / 3, 2 / 3, 2 / 3, 3 / 5])


def frame(rows: list[tuple[str, float, float, bool]]) -> pd.DataFrame:
    """Rows of (group_id, pair score, single score, is_boundary)."""
    return pd.DataFrame(rows, columns=["group_id", "pair", "single", "is_boundary"])


def test_auc_spec_in_the_cluster_bootstrap() -> None:
    """Identical clusters give the estimate in every replicate; a one-class replicate is undefined."""
    same = frame([(g, s, 0.0, s == 1.0) for g in ("g1", "g2", "g3") for s in (1.0, 0.0)])
    spec = auc_spec("auc", "pair", "is_boundary")
    interval = cluster_bootstrap(same, "group_id", spec, [["g1", "g2", "g3"], ["g3", "g3", "g1"]], 0.95, 0.0)["auc"]
    assert (interval.estimate, interval.lower, interval.upper, interval.n_undefined) == (1.0, 1.0, 1.0, 0)

    split = frame([("g1", 1.0, 0.0, True), ("g2", 0.0, 0.0, False)])
    interval = cluster_bootstrap(split, "group_id", spec, [["g1", "g2"], ["g1", "g1"], ["g2", "g2"]], 0.95, 1.0)["auc"]
    assert interval.estimate == 1.0 and interval.n_undefined == 2


def test_auc_gain_spec_is_the_difference_of_two_aucs() -> None:
    """The pair score separates perfectly (AUC 1); the constant single score gives 0.5; the gain is 0.5."""
    data = frame([("g1", 1.0, 0.0, True), ("g1", 0.0, 0.0, False), ("g2", 0.9, 0.0, True), ("g2", 0.1, 0.0, False)])
    gain = auc_gain_spec("gain", "pair", "single", "is_boundary").fn(data)["gain"]
    assert gain.value == 0.5 and gain.reason is None
    empty = auc_gain_spec("gain", "pair", "single", "is_boundary").fn(data.iloc[[]])["gain"]
    assert empty.value is None and "both" in empty.reason

"""How well numeric features separate the LLM's boundary labels (report parts 6 and 7).

The report compares "boundary" transitions (the positives) with "none"
transitions (the negatives). Three tools are used:

- AUC, the probability that a random positive scores higher than a random
  negative, ties counting half: AUC = U / (n_pos * n_neg), where U is the
  Mann-Whitney statistic of the positives. 0.5 means no separation; 1 means
  every positive scores higher; 0 means every positive scores lower.
- Logistic regression, P(positive) = 1 / (1 + exp(-(b0 + b . x))), fitted by
  maximum likelihood with Newton-Raphson, to combine two features into one
  score. Leave-one-cluster-out predictions give an out-of-sample AUC, so a
  model with more features is not favored just because it fits its own data.
- Holm's step-down adjustment for a family of p-values.

Transitions of one trajectory are not independent. Intervals therefore come
from nep_eval.analysis.bootstrap.cluster_bootstrap, which resamples whole
trajectories; auc_spec and auc_gain_spec adapt the AUC to its MetricSpec
interface. An AUC is a ratio of pair counts, so it fits PooledValue exactly:
numerator U, denominator n_pos * n_neg.
"""
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata

from nep_eval.analysis.specs import MetricSpec
from nep_eval.metrics.common import PooledValue, ratio

NO_PAIRS = "needs both a boundary and a non-boundary transition"
MAX_ITERATIONS = 100
STEP_TOLERANCE = 1e-10


def pairs_won(scores: np.ndarray, positive: np.ndarray) -> tuple[float, int, int]:
    """Counts the (positive, negative) pairs in which the positive scores higher, ties counting half.

    U = (sum of the positives' average ranks) - n_pos * (n_pos + 1) / 2.

    Returns:
        (U, n_pos, n_neg).

    Raises:
        ValueError: If a score is missing.
    """
    scores = np.asarray(scores, dtype=float)
    positive = np.asarray(positive, dtype=bool)
    if np.isnan(scores).any():
        raise ValueError("scores have missing values; drop those rows first")
    n_pos = int(positive.sum())
    ranks = rankdata(scores)
    u = float(ranks[positive].sum() - n_pos * (n_pos + 1) / 2)
    return u, n_pos, len(scores) - n_pos


def auc(scores: np.ndarray, positive: np.ndarray) -> float:
    """AUC = U / (n_pos * n_neg); see pairs_won.

    Raises:
        ValueError: If either class is absent or a score is missing.
    """
    u, n_pos, n_neg = pairs_won(scores, positive)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"AUC {NO_PAIRS}")
    return u / (n_pos * n_neg)


def auc_spec(key: str, score_column: str, label_column: str) -> MetricSpec:
    """The AUC of one score column as a MetricSpec, for nep_eval's cluster_bootstrap.

    A replicate without both classes has no AUC: its value is None with a reason.
    """
    def pooled(frame: pd.DataFrame) -> dict[str, PooledValue]:
        u, n_pos, n_neg = pairs_won(frame[score_column], frame[label_column])
        return {key: ratio(u, n_pos * n_neg, len(frame), NO_PAIRS)}
    return MetricSpec(key, pooled, "scheduled")


def auc_gain_spec(key: str, pair_column: str, single_column: str, label_column: str) -> MetricSpec:
    """AUC(pair_column) - AUC(single_column) on the same rows, as a MetricSpec.

    Both AUCs share the denominator n_pos * n_neg, so the gain is
    (U_pair - U_single) / (n_pos * n_neg). Computing both on the rows of one
    replicate keeps the comparison paired.
    """
    def pooled(frame: pd.DataFrame) -> dict[str, PooledValue]:
        u_pair, n_pos, n_neg = pairs_won(frame[pair_column], frame[label_column])
        u_single, _, _ = pairs_won(frame[single_column], frame[label_column])
        return {key: ratio(u_pair - u_single, n_pos * n_neg, len(frame), NO_PAIRS)}
    return MetricSpec(key, pooled, "scheduled")


def holm(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values: the i-th smallest of m is multiplied by (m - i + 1), then made non-decreasing.

    Missing p-values (NaN) stay missing and do not count toward m. Values are capped at 1.
    """
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(p.shape, np.nan)
    present = np.flatnonzero(~np.isnan(p))
    order = present[np.argsort(p[present], kind="stable")]
    m = len(order)
    running = 0.0
    for i, index in enumerate(order):
        running = max(running, (m - i) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def predict_logistic(coef: np.ndarray, x: np.ndarray) -> np.ndarray:
    """P(positive) = expit(b0 + x @ b) for coefficients (b0, b) from fit_logistic."""
    return expit(coef[0] + np.asarray(x, dtype=float) @ coef[1:])


def fit_logistic(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Fits a logistic regression with an intercept by Newton-Raphson.

    Each step solves H d = g with gradient g = X'(y - p) and information
    H = X' diag(p (1 - p)) X, where X has a leading column of ones.

    Args:
        x: Covariates, shape (n, k); k may be 0 for an intercept-only model.
        y: Outcomes, 0 or 1, shape (n,).

    Returns:
        (coefficients (b0, b1, ..., bk), maximized log-likelihood).

    Raises:
        ValueError: If the fit does not converge within MAX_ITERATIONS steps, or
            the information matrix is singular. Both happen under perfect
            separation, where no finite estimate exists, and with exactly
            collinear covariates.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    design = np.column_stack([np.ones(len(y)), x])
    coef = np.zeros(design.shape[1])
    for _ in range(MAX_ITERATIONS):
        p = expit(design @ coef)
        gradient = design.T @ (y - p)
        information = design.T @ (design * (p * (1 - p))[:, None])
        try:
            step = np.linalg.solve(information, gradient)
        except np.linalg.LinAlgError as exc:
            raise ValueError("logistic fit did not converge: singular information matrix") from exc
        coef = coef + step
        if np.max(np.abs(step)) < STEP_TOLERANCE:
            eta = design @ coef
            # log p = -log(1 + e^-eta) and log(1 - p) = -log(1 + e^eta), written to avoid overflow.
            log_likelihood = float(-(y * np.logaddexp(0, -eta) + (1 - y) * np.logaddexp(0, eta)).sum())
            return coef, log_likelihood
    raise ValueError(f"logistic fit did not converge in {MAX_ITERATIONS} steps (perfect separation?)")


def leave_one_cluster_out(x: np.ndarray, y: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Out-of-sample probabilities: each cluster's rows are predicted by a model fitted on all other clusters.

    Raises:
        ValueError: If any of the fits fails (see fit_logistic).
    """
    x = np.asarray(x, dtype=float)
    clusters = np.asarray(clusters)
    predictions = np.full(len(y), np.nan)
    for cluster in np.unique(clusters):
        held_out = clusters == cluster
        coef, _ = fit_logistic(x[~held_out], np.asarray(y)[~held_out])
        predictions[held_out] = predict_logistic(coef, x[held_out])
    return predictions

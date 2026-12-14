"""The change-point detector's model: penalised logistic regression and its evaluation helpers (protocol DR-08).

The detector is the least complex model that the evidence supports (docs/data-engineering.md §9): a logistic
regression with an L2 (ridge) penalty, fitted by Newton's method with numpy alone. The penalty keeps the fit finite
when a feature separates the few labelled cuts perfectly, which unpenalised maximum likelihood cannot.

Fit (protocol DR-08). For rows i with features x_i (without the intercept column) and labels y_i in {0, 1}, the
fit minimises

    -sum_i [ y_i log p_i + (1 - y_i) log(1 - p_i) ] + (lam / 2) * ||beta_without_intercept||^2,
    with p_i = 1 / (1 + exp(-(b0 + x_i . beta))).

The intercept is not penalised, so a very large penalty gives the constant model p = mean(y). Features should be
standardised first, so that one penalty treats every feature alike.
"""
import numpy as np
from scipy.special import expit

__all__ = ["average_precision", "fit_ridge_logistic", "grouped_folds", "rate_threshold"]

MAX_ITERATIONS = 100
STEP_TOLERANCE = 1e-10


def fit_ridge_logistic(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Fits an L2-penalised logistic regression with an unpenalised intercept, by Newton's method.

    Each step solves H d = g, with gradient g = X'(y - p) - lam * P b and Hessian H = X' diag(p (1 - p)) X + lam * P,
    where X has a leading column of ones and P is the identity with a 0 for the intercept.

    Args:
        x: Features, shape (n, k), without an intercept column.
        y: Labels, 0 or 1, shape (n,).
        lam: The penalty, > 0.

    Returns:
        Coefficients (b0, b1, ..., bk), to use with nep_traj_analysis.discrimination.predict_logistic.

    Raises:
        ValueError: If the fit does not converge.
    """
    design = np.column_stack([np.ones(len(y)), np.asarray(x, dtype=float)])
    y = np.asarray(y, dtype=float)
    penalty = np.full(design.shape[1], float(lam))
    penalty[0] = 0.0
    coef = np.zeros(design.shape[1])
    for _ in range(MAX_ITERATIONS):
        p = expit(design @ coef)
        gradient = design.T @ (y - p) - penalty * coef
        hessian = design.T @ (design * (p * (1 - p))[:, None]) + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        coef = coef + step
        if np.max(np.abs(step)) < STEP_TOLERANCE:
            return coef
    raise ValueError(f"penalised logistic fit did not converge in {MAX_ITERATIONS} steps")


def grouped_folds(groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Assigns whole groups to folds: the groups are shuffled once by a seeded generator, then dealt in turn.

    Args:
        groups: The group of each row (for example a developer cluster).
        n_folds: Number of folds.
        seed: Seed of the shuffle.

    Returns:
        The fold (0 to n_folds - 1) of each row.
    """
    unique = np.unique(np.asarray(groups).astype(str))
    order = unique[np.random.default_rng(seed).permutation(len(unique))]
    fold_of = {group: i % n_folds for i, group in enumerate(order)}
    return np.array([fold_of[g] for g in np.asarray(groups).astype(str)])


def average_precision(scores: np.ndarray, positive: np.ndarray) -> float:
    """Average precision: the area under the precision-recall steps, one step per distinct score.

    AP = sum over distinct thresholds t (from high to low) of (R_t - R_previous) * P_t, where P_t and R_t are the
    precision and recall of "score >= t". Tied scores enter together, so the order of tied rows does not matter.

    Args:
        scores: Higher means more likely positive.
        positive: The labels, boolean.

    Returns:
        AP in [0, 1]; NaN when there is no positive.
    """
    scores, positive = np.asarray(scores, dtype=float), np.asarray(positive, dtype=bool)
    n_positive = positive.sum()
    if n_positive == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    sorted_scores, true_pos = scores[order], np.cumsum(positive[order])
    # The last row of each run of tied scores closes one threshold "score >= t".
    last_of_tie = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    true_pos, flagged = true_pos[last_of_tie], np.flatnonzero(last_of_tie) + 1
    recall = true_pos / n_positive
    return float(np.sum(np.diff(np.r_[0.0, recall]) * (true_pos / flagged)))


def rate_threshold(scores: np.ndarray, weights: np.ndarray, rate: float) -> float:
    """The highest score t whose weighted share of rows with score >= t reaches `rate`.

    Cutting every row with score >= t then flags a weighted share of rows equal to `rate`, or slightly above it
    when rows tie at t.

    Args:
        scores: The model's scores.
        weights: The weight of each row (for example 1 / inclusion probability).
        rate: The target weighted share, in (0, 1].

    Returns:
        The threshold t.
    """
    scores, weights = np.asarray(scores, dtype=float), np.asarray(weights, dtype=float)
    order = np.argsort(-scores, kind="stable")
    share = np.cumsum(weights[order]) / weights.sum()
    # The first row (from the top) at which the share reaches the rate gives t; rows tied with it are cut too.
    return float(scores[order][np.argmax(share >= rate - 1e-12)])

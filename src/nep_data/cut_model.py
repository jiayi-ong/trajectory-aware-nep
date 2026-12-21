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

from nep_traj_analysis.discrimination import predict_logistic

__all__ = ["average_precision", "fit_ridge_logistic", "fit_tree", "grouped_folds", "log_loss", "nested_predictions",
           "out_of_fold_predictions", "predict_tree", "rate_threshold", "standardize"]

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


def standardize(train: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centres and scales features by the training rows' mean and standard deviation.

    A column that is constant in the training rows keeps scale 1, so it stays constant (0) there.

    Args:
        train: The rows the scaling is fitted on, shape (n, k).
        other: Rows scaled with the same constants, shape (m, k).

    Returns:
        (scaled train, scaled other).
    """
    mean, sd = train.mean(axis=0), train.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (train - mean) / sd, (other - mean) / sd


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    """The mean negative log-likelihood of labels y under probabilities p, with p clipped away from 0 and 1."""
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def out_of_fold_predictions(x: np.ndarray, y: np.ndarray, folds: np.ndarray, lam: float) -> np.ndarray:
    """Predicts each fold with a model fitted, and standardised, on the other folds.

    Args:
        x: Features, shape (n, k).
        y: Labels, 0 or 1.
        folds: The fold of each row (grouped_folds).
        lam: The penalty of every fit.

    Returns:
        The out-of-fold probability of each row.
    """
    predictions = np.empty(len(y))
    for fold in np.unique(folds):
        held_out = folds == fold
        train, test = standardize(x[~held_out], x[held_out])
        predictions[held_out] = predict_logistic(fit_ridge_logistic(train, y[~held_out], lam), test)
    return predictions


def nested_predictions(x: np.ndarray, y: np.ndarray, groups: np.ndarray, lambdas: list[float], n_folds: int,
                       seed: int) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold predictions with the penalty chosen inside each training part (nested grouped CV).

    For each outer fold k: the other folds are split again into `n_folds` grouped inner folds (seed + 1 + k); the
    penalty with the lowest inner out-of-fold log-loss is chosen; a model with it is fitted on all the other folds
    and predicts fold k. No row's prediction depends on its own group, through either the fit or the penalty.

    Args:
        x: Features, shape (n, k).
        y: Labels, 0 or 1.
        groups: The group of each row (developer clusters).
        lambdas: The penalties to choose from.
        n_folds: Folds at both levels.
        seed: Seed of the outer folds.

    Returns:
        (out-of-fold probabilities, the penalty chosen for each outer fold).
    """
    outer = grouped_folds(groups, n_folds, seed)
    predictions, chosen = np.empty(len(y)), []
    for k in range(n_folds):
        held_out = outer == k
        inner = grouped_folds(groups[~held_out], n_folds, seed + 1 + k)
        losses = [log_loss(out_of_fold_predictions(x[~held_out], y[~held_out], inner, lam), y[~held_out])
                  for lam in lambdas]
        lam = lambdas[int(np.argmin(losses))]
        chosen.append(lam)
        train, test = standardize(x[~held_out], x[held_out])
        predictions[held_out] = predict_logistic(fit_ridge_logistic(train, y[~held_out], lam), test)
    return predictions, chosen


def _gini(positives: float, n: float) -> float:
    """Gini impurity of a node with `positives` of `n` rows positive, times n (so children can be added)."""
    if n == 0:
        return 0.0
    q = positives / n
    return n * 2 * q * (1 - q)


def fit_tree(x: np.ndarray, y: np.ndarray, depth: int, min_leaf: int) -> dict:
    """Fits a binary classification tree (CART with Gini impurity) to a fixed depth.

    The tree is only fitted when the adopted logistic rung is miscalibrated along a feature (protocol DR-08's
    trigger). At each node every feature and every split between two distinct values is tried; the split that
    lowers the summed Gini impurity most is kept, if both children hold at least `min_leaf` rows. A leaf predicts
    the smoothed rate (positives + 1) / (rows + 2), so no score is exactly 0 or 1.

    Args:
        x: Features, shape (n, k).
        y: Labels, 0 or 1.
        depth: The largest number of splits from the root to a leaf.
        min_leaf: The fewest rows a leaf may hold.

    Returns:
        A nested dict: a leaf {"n", "p"}, or a split {"n", "p", "feature", "threshold", "left", "right"} where
        rows with x[feature] <= threshold go left.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    node = {"n": len(y), "p": (y.sum() + 1) / (len(y) + 2)}
    if depth == 0 or len(y) < 2 * min_leaf or y.min() == y.max():
        return node
    best, parent = None, _gini(y.sum(), len(y))
    for feature in range(x.shape[1]):
        order = np.argsort(x[:, feature], kind="stable")
        values, labels = x[order, feature], y[order]
        positives_left = np.cumsum(labels)
        for i in range(min_leaf - 1, len(y) - min_leaf):
            if values[i] == values[i + 1]:
                continue
            n_left = i + 1
            impurity = _gini(positives_left[i], n_left) + _gini(y.sum() - positives_left[i], len(y) - n_left)
            if impurity < parent - 1e-12 and (best is None or impurity < best[0]):
                best = (impurity, feature, (values[i] + values[i + 1]) / 2)
    if best is None:
        return node
    _, feature, threshold = best
    left = x[:, feature] <= threshold
    return {**node, "feature": feature, "threshold": threshold,
            "left": fit_tree(x[left], y[left], depth - 1, min_leaf),
            "right": fit_tree(x[~left], y[~left], depth - 1, min_leaf)}


def predict_tree(tree: dict, x: np.ndarray) -> np.ndarray:
    """The leaf probability of each row of x under a tree from fit_tree."""
    out = np.empty(len(x))
    for i, row in enumerate(np.asarray(x, dtype=float)):
        node = tree
        while "feature" in node:
            node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
        out[i] = node["p"]
    return out

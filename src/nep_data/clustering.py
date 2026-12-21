"""Segment typology: percentile scaling, Gower distance, k-medoids (PAM) and the silhouette (run_0002 section 5.6).

Each continuous descriptor is replaced by its percentile rank in a reference
(train) distribution, so every descriptor lies in [0, 1] and heavy tails do not
matter. The Gower distance (Gower 1971) between two segments is the mean over
descriptors of |a - b| for numeric descriptors (percentile ranks and 0/1 flags)
and of [a != b] for categorical ones. PAM (Kaufman & Rousseeuw 1990) picks k
real segments as medoids to minimize the sum of distances to the nearest one.
"""
import numpy as np

__all__ = ["gower_distances", "pam", "percentile_ranks", "silhouette"]


def percentile_ranks(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Mid-rank percentile of each value in the reference distribution: (#ref < v + 0.5 * #ref == v) / n.

    Ties share their average rank, and values outside the reference map to 0 or 1,
    so the same sorted reference (the "percentile table") also places new segments.
    """
    ordered = np.sort(np.asarray(reference, dtype=float))
    values = np.asarray(values, dtype=float)
    below = np.searchsorted(ordered, values, side="left")
    up_to = np.searchsorted(ordered, values, side="right")
    return (below + up_to) / 2 / len(ordered)


def gower_distances(a: np.ndarray, b: np.ndarray, categorical: list[bool]) -> np.ndarray:
    """Gower distances between the rows of a (n x d) and b (m x d).

    Args:
        a: Descriptor rows; numeric columns must already lie in [0, 1].
        b: Descriptor rows in the same layout.
        categorical: For each column, whether it holds category codes (compared by equality).

    Returns:
        An n x m array of mean per-descriptor distances, in [0, 1].
    """
    assert a.shape[1] == b.shape[1] == len(categorical), "descriptor layouts differ"
    total = np.zeros((len(a), len(b)))
    for column, is_categorical in enumerate(categorical):
        left, right = a[:, column][:, None], b[:, column][None, :]
        total += (left != right) if is_categorical else np.abs(left - right)
    return total / len(categorical)


def pam(distances: np.ndarray, k: int, max_iter: int = 200) -> tuple[np.ndarray, float]:
    """k-medoids by PAM: greedy BUILD, then SWAP until no exchange of a medoid and a non-medoid lowers the cost.

    The cost is sum over points j of the distance to the nearest medoid. Each SWAP
    step evaluates every (medoid i, candidate o) exchange at once from each point's
    nearest (d1) and second-nearest (d2) medoid distance:
        change(i, o) = sum_j [min(d1_j, D_oj) - d1_j] + sum_{j nearest to i} [min(d2_j, D_oj) - min(d1_j, D_oj)],
    and applies the best one (as in FastPAM1, Schubert & Rousseeuw 2021).

    Args:
        distances: A symmetric n x n distance matrix with a zero diagonal.
        k: Number of medoids, 1 <= k < n.
        max_iter: Maximum number of SWAP steps.

    Returns:
        (medoid indices in ascending order, total cost).
    """
    n = len(distances)
    assert 1 <= k < n, f"need 1 <= k < n, got k={k}, n={n}"
    medoids = [int(np.argmin(distances.sum(axis=1)))]
    nearest = distances[medoids[0]].copy()
    for _ in range(1, k):  # BUILD: add the point that lowers the cost most
        gain = np.maximum(nearest[None, :] - distances, 0).sum(axis=1)
        gain[medoids] = -1
        medoids.append(int(np.argmax(gain)))
        nearest = np.minimum(nearest, distances[medoids[-1]])
    for _ in range(max_iter):
        to_medoids = distances[medoids]  # k x n
        order = np.argsort(to_medoids, axis=0)
        closest = order[0]
        d1 = to_medoids[closest, np.arange(n)]
        d2 = to_medoids[order[1], np.arange(n)] if k > 1 else np.full(n, np.inf)
        with_o = np.minimum(d1[None, :], distances)  # candidate o (rows) joins, nobody leaves
        change = (with_o - d1[None, :]).sum(axis=1)[:, None] + (np.minimum(d2[None, :], distances) - with_o) @ np.eye(k)[closest]
        change[medoids, :] = np.inf
        o, i = np.unravel_index(np.argmin(change), change.shape)
        if change[o, i] >= -1e-12:
            break
        medoids[i] = int(o)
    medoids = sorted(medoids)
    return np.array(medoids), float(distances[medoids].min(axis=0).sum())


def silhouette(distances: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette (Rousseeuw 1987): s_j = (b_j - a_j) / max(a_j, b_j), with a_j the mean distance to the
    other members of j's cluster and b_j the smallest mean distance to another cluster. s_j = 0 in a singleton cluster.
    """
    labels = np.asarray(labels)
    clusters = np.unique(labels)
    assert len(clusters) >= 2, "the silhouette needs at least two clusters"
    sums = np.stack([distances[:, labels == c].sum(axis=1) for c in clusters], axis=1)  # n x c
    sizes = np.array([(labels == c).sum() for c in clusters])
    own = np.searchsorted(clusters, labels)
    own_size = sizes[own]
    a = np.where(own_size > 1, sums[np.arange(len(labels)), own] / np.maximum(own_size - 1, 1), 0.0)
    means = sums / sizes[None, :]
    means[np.arange(len(labels)), own] = np.inf
    b = means.min(axis=1)
    s = np.where(own_size > 1, (b - a) / np.maximum(np.maximum(a, b), 1e-12), 0.0)
    return float(s.mean())

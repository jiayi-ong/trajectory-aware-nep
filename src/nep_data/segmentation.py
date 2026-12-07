"""Change-point segmentation of a session's edits, and measures that compare two segmentations (run_0002 section 5.4).

A session's state transitions (edits) are items 0..n-1. A cut at t (1 <= t <= n-1)
starts a new segment at item t. The segmentation minimizes

    lambda * sum over segments S of C(S)  -  sum over cuts t of s(t)  +  beta * (number of cuts),

where C(S) is the sum of absolute distances between the edit locations in S and
their median (a change-in-median cost with a Laplace likelihood), s(t) is the
boundary score of the edit at t, and beta is the price of one more cut.
"""
import bisect

import numpy as np

__all__ = ["causal_partitions", "matched_boundaries", "median_cost_matrix", "optimal_partition", "pk", "window_diff"]


def median_cost_matrix(locations: np.ndarray) -> np.ndarray:
    """Returns C[i, j] = sum over items i..j-1 of |location - median| for every segment [i, j).

    The median minimizes the sum of absolute distances, so C is the segment's
    cost under a Laplace (change-in-median) model. For each start i the
    segment grows one item at a time in a sorted list.

    Args:
        locations: One edit location per item, in order.

    Returns:
        An (n+1) x (n+1) array; entries with j <= i are 0 and unused.
    """
    n = len(locations)
    cost = np.zeros((n + 1, n + 1))
    for i in range(n):
        ordered: list[float] = []
        for j in range(i, n):
            bisect.insort(ordered, float(locations[j]))
            m = (len(ordered) - 1) // 2  # the lower median; any median gives the same sum
            median = ordered[m]
            above = sum(ordered[m + 1:]) - median * (len(ordered) - 1 - m)
            below = median * m - sum(ordered[:m])
            cost[i, j + 1] = above + below
    return cost


def _best_previous(cost: np.ndarray, cut_scores: np.ndarray, lam: float, beta: float) -> np.ndarray:
    """The dynamic program of optimal partitioning (Jackson et al. 2005).

    F(0) = 0 and F(j) = min over i < j of F(i) + lam * C[i, j] + (beta - s(i) if i > 0 else 0)
    is the best value for items 0..j-1. Returns, for every j, the minimizing i:
    the start of the last segment of the best partition of items 0..j-1.
    """
    n = len(cut_scores)
    penalty = beta - np.asarray(cut_scores, dtype=float)
    if n:
        penalty[0] = 0.0
    best = np.zeros(n + 1)
    previous = np.zeros(n + 1, dtype=int)
    for j in range(1, n + 1):
        candidates = best[:j] + lam * cost[:j, j] + penalty[:j]
        previous[j] = int(np.argmin(candidates))
        best[j] = candidates[previous[j]]
    return previous


def _follow_back(previous: np.ndarray, end: int) -> list[int]:
    """The cuts of the best partition of items 0..end-1, ascending."""
    cuts = []
    j = end
    while j > 0:
        j = int(previous[j])
        if j > 0:
            cuts.append(j)
    return sorted(cuts)


def optimal_partition(cost: np.ndarray, cut_scores: np.ndarray, lam: float, beta: float) -> list[int]:
    """Returns the cuts that minimize the objective exactly, in O(n^2) time.

    Args:
        cost: The output of median_cost_matrix for the session.
        cut_scores: s(t) for every item; s(0) is ignored (no cut before the first item).
        lam: Weight of the segment cost.
        beta: Price of one cut.

    Returns:
        The cut positions, ascending.
    """
    return _follow_back(_best_previous(cost, cut_scores, lam, beta), len(cut_scores))


def causal_partitions(cost: np.ndarray, cut_scores: np.ndarray, lam: float, beta: float) -> list[list[int]]:
    """Returns, for every prefix of items 0..a-1 (a = 1..n), the cuts that are optimal for that prefix alone.

    This is the causal variant of run_0002 section 5.4 (rule 2): at an anchor
    after item a-1, only items 0..a-1 are known. F(j) uses items before j
    only, so one pass of the dynamic program serves every prefix: following
    the stored choices back from j = a gives the prefix's optimum. The
    segment cost and the scores must themselves use no later items (true for
    C(S), and for scores built from each item and the one before it).

    Args:
        cost: The output of median_cost_matrix for the session.
        cut_scores: s(t) for every item.
        lam: Weight of the segment cost.
        beta: Price of one cut.

    Returns:
        A list of n cut lists; entry a-1 belongs to the prefix of length a.
    """
    previous = _best_previous(cost, cut_scores, lam, beta)
    return [_follow_back(previous, a) for a in range(1, len(cut_scores) + 1)]


def _boundaries_in_windows(boundaries: list[int], n: int, k: int) -> np.ndarray:
    """Number of boundaries t with i < t <= i + k, for each window start i = 0..n-k-1."""
    if not 1 <= k < n:
        raise ValueError(f"need 1 <= k < n, got k={k}, n={n}")
    marks = np.zeros(n + 1)
    marks[list(boundaries)] = 1
    cumulative = np.cumsum(marks)
    starts = np.arange(n - k)
    return cumulative[starts + k] - cumulative[starts]


def pk(reference: list[int], hypothesis: list[int], n: int, k: int) -> float:
    """Pk (Beeferman, Berger & Lafferty 1999): the share of windows (i, i+k] where the two segmentations
    disagree on whether items i and i+k are in the same segment. 0 is perfect agreement.

    k is usually half the mean length of the reference segments. There are n - k windows.
    """
    ref, hyp = _boundaries_in_windows(reference, n, k), _boundaries_in_windows(hypothesis, n, k)
    return float(np.mean((ref > 0) != (hyp > 0)))


def window_diff(reference: list[int], hypothesis: list[int], n: int, k: int) -> float:
    """WindowDiff (Pevzner & Hearst 2002): the share of windows (i, i+k] holding a different number of
    boundaries in the two segmentations. Unlike Pk, it also counts a wrong number of nearby boundaries.
    """
    return float(np.mean(_boundaries_in_windows(reference, n, k) != _boundaries_in_windows(hypothesis, n, k)))


def matched_boundaries(reference: list[int], hypothesis: list[int], tolerance: int) -> int:
    """The number of hypothesis boundaries matched to a reference boundary at most `tolerance` items away.

    Each reference boundary can be matched once. Going through the hypothesis
    in order and taking the earliest unmatched reference boundary in reach
    gives a largest matching on a line. Precision is matches / len(hypothesis)
    and recall is matches / len(reference); pooling the counts over sequences
    before dividing weights every boundary equally.
    """
    unmatched = sorted(reference)
    matched = 0
    for t in sorted(hypothesis):
        reach = [r for r in unmatched if abs(r - t) <= tolerance]
        if reach:
            unmatched.remove(reach[0])
            matched += 1
    return matched

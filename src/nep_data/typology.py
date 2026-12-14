"""Segments and their types (protocol DR-09).

A **segment** is a stretch of a stream between two cuts. Cuts come from notebook 08's detector (one of three
variants) and from continuity `ends` steps (notebook 06), which force a cut because trajectory_v3 defines a cut as
a new objective or a different file. Segments are descriptive strata: they never end persistence follow-up.

Two typologies are compared:
- the **rule strata**: a transparent five-way rule on three segment properties (`rule_strata`);
- **clusters**: k-medoids on Gower distances between segment descriptors, fitted with CLARA (`clara`) because PAM
  needs all pairwise distances, which does not fit in memory for every training segment.
The clusters are adopted only if they qualify and differ from the rule (notebook 09).
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from nep_data.clustering import gower_distances, pam

__all__ = ["best_match_agreement", "clara", "cluster_jaccards", "nearest_medoid", "rule_strata", "segment_numbers"]


def segment_numbers(stream_id: pd.Series, cut: pd.Series) -> pd.Series:
    """Numbers the segments of each stream: a step that is a cut starts the next segment.

    Args:
        stream_id: The stream of each step, with steps in stream order.
        cut: Whether each step starts a new segment.

    Returns:
        The segment number of each step: the number of cuts so far in its stream, this step included. The stream's
        first state, before any step, is in segment 0.
    """
    return cut.astype(int).groupby(stream_id.to_numpy()).cumsum().rename("segment")


def rule_strata(length: pd.Series, return_present: pd.Series, opener: pd.Series, multi_min: int) -> pd.Series:
    """The five-way rule: opener / single / single + return / multi / multi + return.

    Args:
        length: Substantive steps in each segment.
        return_present: Whether the segment holds a reversal step.
        opener: Whether the segment opens its stream or follows a pause at or above the gap valley.
        multi_min: The shortest length that counts as "multi".

    Returns:
        The stratum of each segment. An opener is "opener" whatever its other properties.
    """
    size = np.where(length.to_numpy() >= multi_min, "multi", "single")
    labelled = np.where(return_present.to_numpy(), np.char.add(size.astype(str), " + return"), size)
    return pd.Series(np.where(opener.to_numpy(), "opener", labelled), index=length.index, name="stratum")


def _nearest(points: np.ndarray, medoid_points: np.ndarray, categorical: list[bool]) -> tuple[np.ndarray, np.ndarray]:
    """Each point's nearest medoid and its Gower distance to it, computed in chunks to bound memory."""
    labels, distances = np.empty(len(points), dtype=int), np.empty(len(points))
    for start in range(0, len(points), 5000):
        block = gower_distances(points[start:start + 5000], medoid_points, categorical)
        labels[start:start + 5000] = block.argmin(axis=1)
        distances[start:start + 5000] = block.min(axis=1)
    return labels, distances


def nearest_medoid(points: np.ndarray, medoid_points: np.ndarray, categorical: list[bool]) -> np.ndarray:
    """The index (into medoid_points) of each point's nearest medoid under the Gower distance."""
    return _nearest(points, medoid_points, categorical)[0]


def clara(points: np.ndarray, categorical: list[bool], k: int, n_samples: int, sample_size: int,
          seed: int) -> tuple[np.ndarray, np.ndarray]:
    """CLARA (Kaufman & Rousseeuw 1990): PAM on several random samples, keeping the medoids that fit all points best.

    For each of `n_samples` samples of `sample_size` points (drawn by one seeded generator), PAM finds k medoids
    on the sample's Gower distances. Every point is then assigned to its nearest medoid, and the sample whose
    medoids give the smallest total distance over all points wins.

    Args:
        points: Descriptor rows, numeric columns in [0, 1].
        categorical: For each column, whether it holds category codes.
        k: Number of clusters.
        n_samples: Number of samples.
        sample_size: Points per sample (all points when there are fewer).
        seed: Seed of the sampling.

    Returns:
        (indices of the k medoids into `points`, the cluster label 0..k-1 of every point).
    """
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_samples):
        sample = np.sort(rng.choice(len(points), size=min(sample_size, len(points)), replace=False))
        medoids_in_sample, _ = pam(gower_distances(points[sample], points[sample], categorical), k)
        medoids = sample[medoids_in_sample]
        labels, distances = _nearest(points, points[medoids], categorical)
        cost = distances.sum()
        if best is None or cost < best[0]:
            best = (cost, medoids, labels)
    return best[1], best[2]


def best_match_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """The share of items on which two labelings agree after the best one-to-one matching of their labels.

    The matching maximises the matched items (the Hungarian algorithm on the contingency table). Labels left
    unmatched, when the two labelings have different numbers of labels, count as disagreement.
    """
    table = pd.crosstab(pd.Series(np.asarray(a)), pd.Series(np.asarray(b))).to_numpy()
    rows, columns = linear_sum_assignment(-table)
    return float(table[rows, columns].sum() / table.sum())


def cluster_jaccards(reference: np.ndarray, other: np.ndarray) -> np.ndarray:
    """For each reference cluster, the largest Jaccard index with any cluster of another labeling of the same items.

    The Jaccard index of two sets is |A ∩ B| / |A ∪ B|. Averaged over re-clusterings, it measures how stable each
    reference cluster is (Hennig 2007).

    Returns:
        One value per reference cluster, in the order of np.unique(reference).
    """
    reference, other = np.asarray(reference), np.asarray(other)
    out = []
    for cluster in np.unique(reference):
        members = reference == cluster
        best = 0.0
        for candidate in np.unique(other):
            in_other = other == candidate
            best = max(best, (members & in_other).sum() / (members | in_other).sum())
        out.append(best)
    return np.array(out)

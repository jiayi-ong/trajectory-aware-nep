"""Agreement between a rule and a reference label, with intervals that resample whole streams.

Used when a fixed rule (a formatting rule, the mid-edit flag, a boundary
rule) is compared with the LLM's labels. Labels within one stream are not
independent, so intervals resample streams, never single transitions.
"""
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from nep_eval.analysis.bootstrap import draw_resamples

__all__ = ["cluster_interval", "cohen_kappa"]


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Cohen's kappa of two binary ratings: (p_o - p_e) / (1 - p_e).

    p_o is the observed share of agreement and p_e the agreement expected by
    chance from the two marginal rates. 0 means chance agreement, 1 perfect
    agreement.

    Args:
        a: The first rating per item.
        b: The second rating per item.

    Returns:
        Kappa, or NaN when p_e = 1 (both ratings constant and equal).
    """
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    observed = (a == b).mean()
    expected = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((observed - expected) / (1 - expected)) if expected < 1 else float("nan")


def cluster_interval(frame: pd.DataFrame, cluster_column: str, statistic: Callable[[pd.DataFrame], float],
                     n_replicates: int, seed: int, confidence: float) -> tuple[float, float]:
    """Percentile interval of a statistic under resampling of whole clusters.

    Each replicate draws as many clusters as there are, with replacement
    (nep_eval.analysis.bootstrap.draw_resamples, so the draws depend only on
    the set of clusters and the seed), and computes the statistic on all rows
    of the drawn clusters. Undefined (NaN) replicates are ignored.

    Args:
        frame: One row per item.
        cluster_column: The column naming each row's cluster (for example a stream).
        statistic: Maps a frame to a number.
        n_replicates: Number of resamples.
        seed: Seed of the resampling.
        confidence: For example 0.95.

    Returns:
        (low, high).
    """
    labels = frame[cluster_column].astype(str).to_numpy()
    rows_of = {label: np.flatnonzero(labels == label) for label in np.unique(labels)}
    replicates = []
    for draw in draw_resamples(list(labels), n_replicates, seed):
        rows = np.concatenate([rows_of[label] for label in draw])
        replicates.append(statistic(frame.iloc[rows]))
    alpha = (1 - confidence) / 2
    return float(np.nanquantile(replicates, alpha)), float(np.nanquantile(replicates, 1 - alpha))

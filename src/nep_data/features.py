"""Boundary features over a session's sequence of states (notebook 04).

The near-return margin of run_0002 section 3.5 asks whether a new snapshot is
closer to some earlier snapshot than to the one just before it. On collapsed
states, "earlier" means the snapshots of every state before the previous one:
the previous state's other snapshots only differ from it in formatting.
"""
import numpy as np
from rapidfuzz import fuzz

__all__ = ["nearest_earlier_similarity"]


def nearest_earlier_similarity(texts: list[str], states: list[int]) -> np.ndarray:
    """For each snapshot that starts a new state, its largest similarity to an earlier state's snapshot.

    For position i with states[i] != states[i-1], the value is
    max over j with states[j] < states[i-1] of char_similarity(texts[i], texts[j]),
    where char_similarity = rapidfuzz.fuzz.ratio / 100 (nep_traj_analysis.measures).
    The near-return margin is this value minus char_similarity(texts[i], texts[i-1]).

    Args:
        texts: The snapshots of one session, in order.
        states: Their state ids, non-decreasing.

    Returns:
        One value per position; NaN where no new state starts or no earlier state exists.
    """
    assert len(texts) == len(states) and all(a <= b for a, b in zip(states, states[1:])), "states must not decrease"
    result = np.full(len(texts), np.nan)
    for i in range(1, len(texts)):
        if states[i] == states[i - 1]:
            continue
        earlier = [j for j in range(i) if states[j] < states[i - 1]]
        best = -1.0  # on fuzz.ratio's 0-100 scale
        # Recent snapshots are usually the most similar, so going backwards raises the cutoff early. With a
        # cutoff, rapidfuzz returns 0 as soon as a pair cannot reach it, which is much faster on long files;
        # a pair that can reach it gets its exact score, so the maximum is exact.
        for text in dict.fromkeys(texts[j] for j in reversed(earlier)):
            best = max(best, fuzz.ratio(texts[i], text, score_cutoff=max(best, 0.0)))
        if earlier:
            result[i] = best / 100
    return result

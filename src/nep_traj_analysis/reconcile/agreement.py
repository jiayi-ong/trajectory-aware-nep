"""Agreement measures for a label batch.

- Krippendorff's alpha, for any number of labellers with missing labels: alpha = 1 - D_o / D_e, where D_o is the
  disagreement seen within steps and D_e the disagreement expected if labels were dealt to steps at random
  (Krippendorff 2011, "Computing Krippendorff's alpha-reliability", nominal data). 1 is full agreement, 0 is chance.
- Cohen's kappa, for two labellers over the same steps: kappa = (p_o - p_e) / (1 - p_e), where p_o is the share of
  steps with the same label and p_e = sum over labels k of p_a(k) * p_b(k) (Cohen 1960).
- Intervals from a window bootstrap: whole windows are resampled, because the steps of one window are not independent.
"""
from collections.abc import Callable
from itertools import combinations

import numpy as np
import pandas as pd

from nep_eval.analysis.bootstrap import draw_resamples


def vote_counts(labels: pd.DataFrame, field: str) -> pd.DataFrame:
    """How often each label was given to each step: one row per item_id, one column per label."""
    return pd.crosstab(labels["item_id"], labels[field])


def krippendorff_alpha(counts: pd.DataFrame) -> float:
    """Krippendorff's alpha for nominal labels. Steps with fewer than two labels are left out, as alpha defines.

    Within a step u with m_u labels, n_uc of them c, the observed coincidences of two different labels c and k are
    n_uc * n_uk / (m_u - 1). With n_c the total of label c over the kept steps and n their sum, the expected ones are
    n_c * n_k / (n - 1).

    Args:
        counts: One row per step and one column per label, from vote_counts.

    Returns:
        Alpha, or nan when it is undefined: no step has two labels, or only one label was ever given.
    """
    n_uc = counts.to_numpy(dtype=float)
    n_uc = n_uc[n_uc.sum(axis=1) >= 2]
    m_u, n_c = n_uc.sum(axis=1), n_uc.sum(axis=0)
    n = n_c.sum()
    expected = (n ** 2 - (n_c ** 2).sum()) / (n - 1) if n > 0 else 0.0
    if expected == 0:
        return float("nan")
    observed = ((m_u ** 2 - (n_uc ** 2).sum(axis=1)) / (m_u - 1)).sum()
    return float(1 - observed / expected)


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa of two labellers over the same steps; nan when p_e is 1 (one label for everything from both)."""
    assert len(a) == len(b) and a, "two equal, non-empty lists of labels"
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    labels = set(a) | set(b)
    p_e = sum((a.count(k) / n) * (b.count(k) / n) for k in labels)
    return float("nan") if p_e == 1 else (p_o - p_e) / (1 - p_e)


def pairwise_agreement(labels: pd.DataFrame, field: str) -> pd.DataFrame:
    """Agreement of every pair of labellers, on the steps both labelled.

    Args:
        labels: One row per labeller and labelled step: labeller, item_id and the field.
        field: The field to compare.

    Returns:
        One row per pair: labeller_a, labeller_b, steps, agreement and kappa (nan for a pair without shared steps).
    """
    rows = []
    for a, b in combinations(sorted(labels["labeller"].unique()), 2):
        both = labels[labels["labeller"] == a].merge(labels[labels["labeller"] == b], on="item_id",
                                                      suffixes=("_a", "_b"), validate="one_to_one")
        x, y = both[f"{field}_a"].tolist(), both[f"{field}_b"].tolist()
        rows.append({"labeller_a": a, "labeller_b": b, "steps": len(both),
                     "agreement": float(np.mean([p == q for p, q in zip(x, y)])) if x else float("nan"),
                     "kappa": cohen_kappa(x, y) if x else float("nan")})
    return pd.DataFrame(rows)


def window_interval(frame: pd.DataFrame, statistic: Callable[[pd.DataFrame], float], n_boot: int,
                    seed: int) -> tuple[float, float]:
    """A 95 % percentile interval of a statistic, resampling whole windows.

    Args:
        frame: One row per step, with a window_id column. A window drawn twice contributes its rows twice, so the
            statistic must treat rows as separate steps.
        statistic: Maps such a frame to a number; resamples where it is nan are ignored.
        n_boot: The number of resamples.
        seed: Seeds the resamples.

    Returns:
        (low, high); nan when the statistic is undefined in every resample.
    """
    rows_of = {str(window): np.flatnonzero(frame["window_id"] == window) for window in frame["window_id"].unique()}
    values = [statistic(frame.iloc[np.concatenate([rows_of[window] for window in draw])])
              for draw in draw_resamples(list(rows_of), n_boot, seed)]
    if np.isnan(values).all():
        return float("nan"), float("nan")
    low, high = np.nanquantile(values, [0.025, 0.975])
    return float(low), float(high)

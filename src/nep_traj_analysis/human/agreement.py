"""Agreement measures for the human review (human labelling design, section 6).

- Cohen's kappa for two raters: kappa = (p_o - p_e) / (1 - p_e), where p_o is the share of items with the same label
  and p_e = sum over labels k of p_a(k) * p_b(k), the agreement expected from each rater's label shares alone
  (Cohen 1960).
- Pairwise agreement: every pair of raters, on the items both answered. The model can be added as one more rater.
- Shares with a cluster-bootstrap interval: whole windows are resampled, because the steps of one window are not
  independent.
"""
from itertools import combinations

import numpy as np
import pandas as pd

from nep_eval.analysis.bootstrap import draw_resamples


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa of two raters over the same items; nan when p_e is 1 (one label for everything from both)."""
    assert len(a) == len(b) and a, "two equal, non-empty lists of labels"
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    labels = set(a) | set(b)
    p_e = sum((a.count(k) / n) * (b.count(k) / n) for k in labels)
    return float("nan") if p_e == 1 else (p_o - p_e) / (1 - p_e)


def pairwise_agreement(answers: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    """Agreement of every pair of raters in every field, on the items both answered.

    Args:
        answers: One row per rater and item: labeller, item_id and the fields.
        fields: The fields to compare.

    Returns:
        One row per pair and field: labeller_a, labeller_b, field, items, agreement, kappa.
    """
    rows = []
    for a, b in combinations(sorted(answers["labeller"].unique()), 2):
        both = answers[answers["labeller"] == a].merge(answers[answers["labeller"] == b], on="item_id",
                                                        suffixes=("_a", "_b"), validate="one_to_one")
        for field in fields:
            x, y = both[f"{field}_a"].tolist(), both[f"{field}_b"].tolist()
            rows.append({"labeller_a": a, "labeller_b": b, "field": field, "items": len(both),
                         "agreement": float(np.mean([p == q for p, q in zip(x, y)])) if x else float("nan"),
                         "kappa": cohen_kappa(x, y) if x else float("nan")})
    return pd.DataFrame(rows)


def share_interval(frame: pd.DataFrame, column: str, weight: str | None, cluster: str, n_boot: int,
                   seed: int) -> dict:
    """The (weighted) share of rows where `column` is true, with a 95 % percentile interval.

    Args:
        frame: One row per item.
        column: A boolean column.
        weight: A column of weights, such as stratum_steps / stratum_items to weight a stratified draw back to its
            frame; None for equal weights.
        cluster: The column whose values are resampled whole, such as window_id.
        n_boot: The number of resamples.
        seed: Seeds the resamples.

    Returns:
        {"items", "share", "low", "high"}; nan without rows.
    """
    if frame.empty:
        return {"items": 0, "share": float("nan"), "low": float("nan"), "high": float("nan")}
    w = frame[weight] if weight else pd.Series(1.0, index=frame.index)
    values = frame[column].astype(float)
    groups = {str(c): idx for c, idx in frame.groupby(cluster).groups.items()}
    estimates = []
    for draw in draw_resamples(list(groups), n_boot, seed):
        idx = np.concatenate([groups[c] for c in draw])
        estimates.append(float((values.loc[idx] * w.loc[idx]).sum() / w.loc[idx].sum()))
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {"items": len(frame), "share": float((values * w).sum() / w.sum()), "low": float(low),
            "high": float(high)}

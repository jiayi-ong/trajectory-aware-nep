"""Clustered precision arithmetic: the intraclass correlation and the design effect (notebooks 07 and 08).

Anchors from one developer are not independent. With an intraclass correlation
rho between anchors of the same cluster, a sample of n anchors carries the
information of about n / deff independent ones, where for clusters of unequal
sizes m_g (Kish 1965)

    deff = 1 + (m* - 1) * rho,    m* = sum_g m_g^2 / sum_g m_g,

and m* is the size-weighted mean cluster size (it equals the plain mean when
all clusters have the same size).
"""
import numpy as np
import pandas as pd

__all__ = ["design_effect", "effective_sample_size", "icc_anova"]


def icc_anova(values: np.ndarray, groups: np.ndarray) -> float:
    """One-way ANOVA intraclass correlation ICC(1).

    ICC(1) = (MS_B - MS_W) / (MS_B + (n0 - 1) * MS_W), with n0 = (N - sum_g n_g^2 / N) / (G - 1)
    for G groups of sizes n_g and N values in all. It can be negative when groups
    differ less than chance would make them.

    Args:
        values: One value per observation.
        groups: The group of each observation.

    Returns:
        The estimated share of the variance that lies between groups.
    """
    frame = pd.DataFrame({"y": np.asarray(values, dtype=float), "g": np.asarray(groups)})
    assert frame["y"].notna().all(), "values must not be missing"
    stats = frame.groupby("g")["y"].agg(["size", "mean"])
    n, g = len(frame), len(stats)
    assert 2 <= g < n, "need at least two groups and more values than groups"
    ms_between = (stats["size"] * (stats["mean"] - frame["y"].mean()) ** 2).sum() / (g - 1)
    ms_within = ((frame["y"] - frame["g"].map(stats["mean"])) ** 2).sum() / (n - g)
    n0 = (n - (stats["size"] ** 2).sum() / n) / (g - 1)
    return float((ms_between - ms_within) / (ms_between + (n0 - 1) * ms_within))


def design_effect(cluster_sizes: np.ndarray, icc: float) -> float:
    """Kish's design effect 1 + (m* - 1) * rho for clusters of unequal sizes (see the module docstring).

    A negative rho is treated as 0, so the design effect is never below 1.
    """
    sizes = np.asarray(cluster_sizes, dtype=float)
    assert len(sizes) and (sizes > 0).all(), "cluster sizes must be positive"
    weighted_mean_size = (sizes ** 2).sum() / sizes.sum()
    return float(1 + (weighted_mean_size - 1) * max(icc, 0.0))


def effective_sample_size(weights: np.ndarray, groups: np.ndarray, icc: float) -> float:
    """Effective sample size of a weighted mean over clustered observations (protocol DR-11).

        n_eff = (sum_i w_i)^2 / sum_g [ (1 - rho) * sum_{i in g} w_i^2 + rho * (sum_{i in g} w_i)^2 ]

    With equal weights it is n / deff (Kish's design effect above). With rho = 0 it is Kish's effective size for
    unequal weights, (sum w)^2 / sum w^2. With rho = 1 every group counts as one observation of its total weight.
    A negative rho is treated as 0, as in design_effect.

    Args:
        weights: The weight of each observation.
        groups: The cluster of each observation.
        icc: The intraclass correlation rho.

    Returns:
        The number of independent, equally weighted observations that would give the same variance.
    """
    frame = pd.DataFrame({"w": np.asarray(weights, dtype=float), "g": np.asarray(groups)})
    assert len(frame) and (frame["w"] >= 0).all() and frame["w"].sum() > 0, "weights must be non-negative, not all 0"
    rho = max(icc, 0.0)
    by_group = frame.assign(w2=frame["w"] ** 2).groupby("g")[["w", "w2"]].sum()
    denominator = ((1 - rho) * by_group["w2"] + rho * by_group["w"] ** 2).sum()
    return float(frame["w"].sum() ** 2 / denominator)

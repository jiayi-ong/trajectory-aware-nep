"""Standard error, minimum detectable effect and its projection (design 6.7.9).

The method is explained in evaluation/methods/power_and_mde.md. The formulas
themselves (mde, power_normal, design_effect) live in nep_assess.stats.inference;
these helpers apply them to the paired replicates.
"""

import math

import numpy as np
import pandas as pd

from nep_assess.stats.inference import mde


def replicate_se(replicates: np.ndarray) -> float | None:
    """SE of an oriented difference: the standard deviation of its defined replicates.

    power_and_mde.md, section 2: SE uses the divisor B_def - 1 (ddof 1) over
    the defined replicates Delta*. With fewer than 2 defined replicates there
    is no SE.
    """
    defined = replicates[~np.isnan(replicates)]
    if len(defined) < 2:
        return None
    return float(np.std(defined, ddof=1))


def mde_row(se: float | None, alpha: float, power: float, family_size: int) -> dict:
    """The minimum detectable effect at alpha and at alpha / |F|.

    power_and_mde.md, section 2: MDE = (z_{1-alpha/2} + z_{1-beta}) * SE.
    mde_nominal uses alpha, the threshold of Holm's last step (optimistic);
    mde_bonferroni uses alpha / |F|, the threshold of Holm's first step
    (conservative). |F| is the Holm family size: the number of tests whose
    paired interval status is "ok" (paired_tests.md, section 6).

    Args:
        se: The SE from replicate_se, or None.
        alpha: The family-wise level ALPHA.
        power: The target power 1 - beta.
        family_size: |F|, at least 1.

    Returns:
        {"mde_nominal", "mde_bonferroni"}, each None when se is None.
    """
    assert family_size >= 1, f"family_size must be at least 1, got {family_size}"
    if se is None:
        return {"mde_nominal": None, "mde_bonferroni": None}
    return {"mde_nominal": mde(se, alpha, power),
            "mde_bonferroni": mde(se, alpha / family_size, power)}


def projected_mde(se: float, n_clusters: int, targets: list[int], alpha: float, power: float
                  ) -> pd.DataFrame:
    """The SE and MDE projected from n_clusters to each target number of clusters.

    power_and_mde.md, section 4: SE(n') = SE(n) * sqrt(n / n') and
    MDE(n') = (z_{1-alpha/2} + z_{1-beta}) * SE(n'). This assumes the new
    clusters come from the same population as the current ones (the same
    cluster sizes, eligibility and correlation within clusters).

    Args:
        se: The current SE, SE(n).
        n_clusters: The current number of clusters n, all clusters the weight matrix draws.
        targets: The target numbers of clusters n'.
        alpha: The level of the test.
        power: The target power 1 - beta.

    Returns:
        One row per target, with columns n_clusters (n'), se and mde.
    """
    rows = []
    for target in targets:
        projected = se * math.sqrt(n_clusters / target)
        rows.append({"n_clusters": target, "se": projected, "mde": mde(projected, alpha, power)})
    return pd.DataFrame(rows, columns=["n_clusters", "se", "mde"])

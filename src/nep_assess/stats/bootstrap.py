"""Fast cluster bootstrap for ratio-of-sums metrics.

Most pooled outputs are a ratio of sums, value = sum(numerator) / sum(denominator),
and their numerator and denominator add up across clusters. A cluster bootstrap
replicate is then a weighted sum: with w[b, c] the number of times cluster c is
drawn in replicate b,

    value_b = sum_c w[b, c] * N_c / sum_c w[b, c] * D_c,

where N_c and D_c are cluster c's own numerator and denominator. This gives
the same replicates as nep_eval.analysis.bootstrap.cluster_bootstrap (which
rebuilds the rows of every replicate) for the same draws, much faster; the
tests check this exactly. The Monte Carlo studies need it, as they run
thousands of bootstraps.

Outputs that are not ratios of sums (Kaplan-Meier survival, medians) use
`rowwise_replicates`, which rebuilds each replicate's rows like the slow path.
"""

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from nep_eval.metrics.common import PooledValue

Pool = Callable[[pd.DataFrame, Mapping[str, object]], dict[str, PooledValue]]


def is_ratio_output(output: str) -> bool:
    """True for outputs pooled as a ratio of sums; False for survival curves and medians."""
    return not (output.startswith("survival") or output.endswith("_median"))


def cluster_components(table: pd.DataFrame, pool: Pool, params: Mapping[str, object],
                       output: str, cluster: str = "developer_id") -> pd.DataFrame:
    """Each cluster's own numerator and denominator of one ratio output.

    Returns:
        Columns cluster, numerator, denominator; one row per cluster, sorted.

    Raises:
        AssertionError: If the output is not a ratio of sums, or the cluster
            parts do not add up to the full-table numerator and denominator.
    """
    assert is_ratio_output(output), f"{output} is not a ratio of sums; use rowwise_replicates"
    rows = []
    for label, part in table.groupby(cluster, sort=True):
        pooled = pool(part, params)[output]
        rows.append({"cluster": str(label), "numerator": pooled.numerator,
                     "denominator": pooled.denominator})
    components = pd.DataFrame(rows, columns=["cluster", "numerator", "denominator"])
    full = pool(table, params)[output]
    assert np.isclose(components["numerator"].sum(), full.numerator), f"{output}: not additive"
    assert np.isclose(components["denominator"].sum(), full.denominator), f"{output}: not additive"
    return components


def align_components(*components: pd.DataFrame) -> tuple[list[str], list[np.ndarray]]:
    """Puts several component tables on the union of their clusters (missing = 0).

    Returns:
        (cluster labels, [numerator, denominator, numerator, denominator, ...]).
    """
    labels = sorted(set().union(*(set(c["cluster"]) for c in components)))
    arrays: list[np.ndarray] = []
    for c in components:
        indexed = c.set_index("cluster").reindex(labels, fill_value=0.0)
        arrays.extend([indexed["numerator"].to_numpy(float),
                       indexed["denominator"].to_numpy(float)])
    return labels, arrays


def weight_matrix(n_clusters: int, n_replicates: int, rng: np.random.Generator) -> np.ndarray:
    """w[b, c]: how often cluster c is drawn in replicate b (n_clusters draws each)."""
    draws = rng.integers(0, n_clusters, size=(n_replicates, n_clusters))
    weights = np.zeros((n_replicates, n_clusters))
    for b in range(n_replicates):
        weights[b] = np.bincount(draws[b], minlength=n_clusters)
    return weights


def weights_from_resamples(resamples: Sequence[Sequence[str]], labels: Sequence[str]
                           ) -> np.ndarray:
    """The weight matrix of given label resamples (to reproduce the slow path's draws)."""
    position = {label: i for i, label in enumerate(labels)}
    weights = np.zeros((len(resamples), len(labels)))
    for b, resample in enumerate(resamples):
        for label in resample:
            weights[b, position[label]] += 1
    return weights


def ratio_replicates(numerator: np.ndarray, denominator: np.ndarray,
                     weights: np.ndarray) -> np.ndarray:
    """Replicate values; NaN where a replicate's denominator is 0 (undefined)."""
    num = weights @ numerator
    den = weights @ denominator
    out = np.full(len(weights), np.nan)
    np.divide(num, den, out=out, where=den != 0)
    return out


def rowwise_replicates(table: pd.DataFrame, pool: Pool, params: Mapping[str, object],
                       output: str, labels: Sequence[str], weights: np.ndarray,
                       cluster: str = "developer_id") -> np.ndarray:
    """Replicates of any output, by rebuilding each replicate's rows (slow, general)."""
    positions = {str(k): v for k, v in table.groupby(cluster).indices.items()}
    out = np.full(len(weights), np.nan)
    for b in range(len(weights)):
        parts = [np.repeat(positions[label], int(w)) if label in positions else np.array([], int)
                 for label, w in zip(labels, weights[b]) if w > 0]
        rows = np.sort(np.concatenate(parts)) if parts else np.array([], int)
        value = pool(table.iloc[rows], params)[output].value
        out[b] = np.nan if value is None else value
    return out


def percentile_interval(replicates: np.ndarray, confidence: float
                        ) -> tuple[float | None, float | None, float]:
    """Percentile interval of the defined replicates, and the share undefined.

    Uses np.quantile's default (linear) method, as cluster_bootstrap does.
    """
    defined = replicates[~np.isnan(replicates)]
    undefined_share = 1 - len(defined) / len(replicates)
    if len(defined) == 0:
        return None, None, undefined_share
    alpha = 1 - confidence
    lo, hi = np.quantile(defined, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), undefined_share

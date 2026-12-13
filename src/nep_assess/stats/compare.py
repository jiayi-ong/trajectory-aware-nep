"""Cluster-bootstrap replicates of one metric output.

A paired difference subtracts two runs' replicates drawn with the same weight
matrix over the same developer labels, so each replicate compares the two
arms on the same resampled developers (nep-evaluation 3 and 9).
"""

import numpy as np

from nep_assess.evaluate import MetricRun
from nep_assess.simulation.seeding import BOOT, rng_for
from nep_assess.stats.bootstrap import (
    cluster_components, ratio_replicates, rowwise_replicates, weight_matrix,
)
from nep_eval.metrics.registry import METRICS


def developer_labels(*runs: MetricRun) -> list[str]:
    """The sorted union of developer ids across runs."""
    labels: set[str] = set()
    for run in runs:
        labels |= set(run.table["developer_id"].astype(str))
    return sorted(labels)


def boot_weights(labels: list[str], n_replicates: int, seed: int, *keys: int) -> np.ndarray:
    """A weight matrix from the BOOT stream, so intervals are reproducible."""
    return weight_matrix(len(labels), n_replicates, rng_for(seed, BOOT, *keys))


def replicates(run: MetricRun, output: str, labels: list[str], weights: np.ndarray
               ) -> np.ndarray:
    """Replicate values of one output: fast for ratios of sums, row-wise otherwise."""
    pool = METRICS[run.key].pool
    try:
        components = cluster_components(run.table, pool, run.params, output)
    except AssertionError:
        return rowwise_replicates(run.table, pool, run.params, output, labels, weights)
    indexed = components.set_index("cluster").reindex(labels, fill_value=0.0)
    return ratio_replicates(indexed["numerator"].to_numpy(float),
                            indexed["denominator"].to_numpy(float), weights)

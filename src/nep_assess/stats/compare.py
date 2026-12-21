"""Cluster-bootstrap intervals of one metric output, alone or as a paired difference.

Both arms of a paired difference use the same weight matrix over the same
developer labels, so each replicate compares the two arms on the same
resampled developers (nep-evaluation 3 and 9).
"""

from dataclasses import dataclass

import numpy as np

from nep_assess.evaluate import MetricRun
from nep_assess.simulation.seeding import BOOT, rng_for
from nep_assess.stats.bootstrap import (
    cluster_components, percentile_interval, ratio_replicates, rowwise_replicates, weight_matrix,
)
from nep_eval.metrics.registry import METRICS


@dataclass(frozen=True)
class Estimate:
    """A point estimate with its percentile interval.

    Attributes:
        estimate: Full-sample value (or difference); None when undefined.
        lo: Lower bound, or None.
        hi: Upper bound, or None.
        undefined_share: Share of replicates whose value was undefined.
        replicates: The replicate values (NaN = undefined).
    """

    estimate: float | None
    lo: float | None
    hi: float | None
    undefined_share: float
    replicates: np.ndarray


def developer_labels(*runs: MetricRun) -> list[str]:
    """The sorted union of developer ids across runs."""
    labels: set[str] = set()
    for run in runs:
        labels |= set(run.table["developer_id"].astype(str))
    return sorted(labels)


def boot_weights(labels: list[str], n_replicates: int, seed: int, *keys: int) -> np.ndarray:
    """A weight matrix from the BOOT stream, so intervals are reproducible."""
    return weight_matrix(len(labels), n_replicates, rng_for(seed, BOOT, *keys))


def replicates(run: MetricRun, output: str, labels: list[str], weights: np.ndarray,
               cluster: str = "developer_id") -> np.ndarray:
    """Replicate values of one output: fast for ratios of sums, row-wise otherwise.

    cluster is the table column whose values are the labels (the resampled unit).
    """
    pool = METRICS[run.key].pool
    try:
        components = cluster_components(run.table, pool, run.params, output, cluster=cluster)
    except AssertionError:
        return rowwise_replicates(run.table, pool, run.params, output, labels, weights,
                                  cluster=cluster)
    indexed = components.set_index("cluster").reindex(labels, fill_value=0.0)
    return ratio_replicates(indexed["numerator"].to_numpy(float),
                            indexed["denominator"].to_numpy(float), weights)


def estimate(run: MetricRun, output: str, labels: list[str], weights: np.ndarray,
             confidence: float, cluster: str = "developer_id") -> Estimate:
    """The output's value with its cluster-bootstrap percentile interval."""
    values = replicates(run, output, labels, weights, cluster=cluster)
    lo, hi, undefined = percentile_interval(values, confidence)
    return Estimate(run.pooled[output].value, lo, hi, undefined, values)


def paired_estimate(run_a: MetricRun, run_b: MetricRun, output: str, labels: list[str],
                    weights: np.ndarray, confidence: float, cluster: str = "developer_id"
                    ) -> Estimate:
    """A - B with a paired interval; a replicate is undefined if either arm is."""
    a, b = run_a.pooled[output].value, run_b.pooled[output].value
    diff = None if a is None or b is None else a - b
    values = (replicates(run_a, output, labels, weights, cluster=cluster)
              - replicates(run_b, output, labels, weights, cluster=cluster))
    lo, hi, undefined = percentile_interval(values, confidence)
    return Estimate(diff, lo, hi, undefined, values)

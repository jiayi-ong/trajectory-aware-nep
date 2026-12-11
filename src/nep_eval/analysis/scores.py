"""The score table: every pooled metric of every condition, with its cluster bootstrap interval (spec 9)."""

import pandas as pd

from nep_eval.analysis.bootstrap import cluster_bootstrap
from nep_eval.analysis.specs import MetricSpec, population_counts


def score_table(
    conditions: dict[str, pd.DataFrame],
    specs: list[MetricSpec],
    cluster_unit: str,
    resamples: list[list[str]],
    confidence: float,
    max_undefined_share: float,
    n_clusters: int,
) -> pd.DataFrame:
    """Computes one row per condition and pooled metric.

    Every condition uses the same resamples, so all intervals share their
    replicates.

    Args:
        conditions: The examples table of each condition, keyed by condition_id.
        specs: The metric groups to compute.
        cluster_unit: The cluster column, e.g. "developer_id".
        resamples: Lists of cluster labels, one list per replicate.
        confidence: Interval confidence level, e.g. 0.95.
        max_undefined_share: Largest allowed share of undefined replicates.
        n_clusters: The number of clusters in the shared schedule, reported in each row.

    Returns:
        The score table: the estimate and interval of each metric, its
        n_eligible, the bootstrap bookkeeping and the condition's population counts.
    """
    score_rows: list[dict] = []
    for condition_id, examples in conditions.items():
        counts = population_counts(examples)
        for spec in specs:
            full = spec.fn(examples)
            intervals = cluster_bootstrap(examples, cluster_unit, spec, resamples, confidence,
                                          max_undefined_share)
            for name, interval in intervals.items():
                score_rows.append({
                    "condition_id": condition_id, "metric": name,
                    "estimate": interval.estimate, "lower": interval.lower,
                    "upper": interval.upper, "n_eligible": full[name].n_eligible,
                    "numerator": full[name].numerator,
                    "denominator": full[name].denominator,
                    "n_replicates": interval.n_replicates, "n_undefined": interval.n_undefined,
                    "status": interval.status, "reason": interval.reason,
                    "n_clusters": n_clusters, "cluster_unit": cluster_unit,
                    "aggregation_weighting": "pooled_counts", "confidence": confidence,
                    **counts,
                })
    return pd.DataFrame(score_rows)

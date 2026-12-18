"""Paired differences between two conditions (design 6.7.7).

The statistics are explained in evaluation/methods/paired_tests.md. In short:
for a pair of conditions (arms) A and B and a metric m, both arms are pooled
on the paired population I_m(A,B), and the oriented difference
Delta_m = s_m * (m_A - m_B) gets a cluster-bootstrap interval from one shared
weight matrix. A positive Delta_m always means A is better.
"""

import numpy as np
import pandas as pd

from nep_assess.evaluate import MetricRun
from nep_assess.stats.compare import Estimate, paired_estimate
from nep_eval.metrics.common import valid_rows
from nep_eval.metrics.registry import METRICS


def paired_ids(examples_a: pd.DataFrame, examples_b: pd.DataFrame, population: str
               ) -> tuple[list[str], dict[str, int]]:
    """The paired population I_m(A,B) of one metric, with its exclusion counts.

    paired_tests.md, section 3:
    - for a "scheduled" metric, I_m(A,B) = S, every example_id shared by both arms;
    - for a "valid" metric, I_m(A,B) = { i in S : valid_A(i) and valid_B(i) }.

    n_excluded_not_valid_a counts the shared examples that are not valid in arm A,
    and likewise for B. An example invalid in both arms is counted in both, so
    the two counts can overlap. For "scheduled" metrics both counts are 0,
    because nothing is excluded for validity.

    Args:
        examples_a: Arm A's examples table (example_id, is_valid).
        examples_b: Arm B's examples table (example_id, is_valid).
        population: The metric's registry population, "scheduled" or "valid".

    Returns:
        The sorted example_ids of I_m(A,B), and the counts n_shared,
        n_excluded_not_valid_a and n_excluded_not_valid_b.

    Raises:
        ValueError: If population is neither "scheduled" nor "valid".
    """
    if population not in ("scheduled", "valid"):
        raise ValueError(f"population {population!r} is not allowed; allowed: ['scheduled', 'valid']")
    for examples in (examples_a, examples_b):
        assert examples["example_id"].is_unique, "an examples table repeats an example_id"
    shared = set(examples_a["example_id"].astype(str)) & set(examples_b["example_id"].astype(str))
    if population == "scheduled":
        counts = {"n_shared": len(shared), "n_excluded_not_valid_a": 0, "n_excluded_not_valid_b": 0}
        return sorted(shared), counts
    # valid_rows fails fast on a null is_valid, which astype(bool) would turn into True.
    valid_a = shared & set(valid_rows(examples_a, "paired_ids")["example_id"].astype(str))
    valid_b = shared & set(valid_rows(examples_b, "paired_ids")["example_id"].astype(str))
    counts = {"n_shared": len(shared),
              "n_excluded_not_valid_a": len(shared - valid_a),
              "n_excluded_not_valid_b": len(shared - valid_b)}
    return sorted(valid_a & valid_b), counts


def direction_sign(direction: str) -> int:
    """The orientation sign s_m: +1 if higher is better, -1 if lower is better.

    paired_tests.md, section 4. Metrics with direction "descriptive" have no
    better side, so they are not tested (design 6.7.7).

    Raises:
        ValueError: For any direction other than "higher" or "lower".
    """
    if direction == "higher":
        return 1
    if direction == "lower":
        return -1
    raise ValueError(f"direction {direction!r} has no better side; only 'higher' and 'lower' "
                     f"metrics are tested (design 6.7.7)")


def oriented_paired_estimate(
    table_a: pd.DataFrame,
    table_b: pd.DataFrame,
    info: dict,
    ids: list[str],
    labels: list[str],
    weights: np.ndarray,
    confidence: float,
    cluster: str,
) -> Estimate:
    """The oriented difference Delta_m = s_m * (m_A - m_B) on ids, with its paired interval.

    paired_tests.md, sections 3 to 5. Each arm pools its own evidence rows whose
    example_id is in ids; within them, only ok rows enter, as usual. Rows that
    are unavailable because of one arm's own prediction stay arm-specific.
    Both arms use the same weights, so each replicate compares them on the
    same resampled clusters. A replicate is undefined if either arm's is.

    Under s_m = -1 the estimate and the replicates are negated, and the interval
    [L, U] of m_A - m_B becomes [-U, -L]. With the linear quantile rule this
    equals the percentile interval of the negated replicates. The undefined
    share does not change.

    Args:
        table_a: Arm A's evidence table of the metric.
        table_b: Arm B's evidence table of the same metric.
        info: The metric's metric_info entry (key, params, primary, direction, ...).
        ids: The example_ids to pool on, e.g. I_m(A,B) from paired_ids.
        labels: The sorted cluster labels that the columns of weights stand for.
        weights: The shared weight matrix, one row per replicate.
        confidence: The interval's confidence level, e.g. 0.95.
        cluster: The evidence column whose values are the labels, e.g. "developer_id".

    Returns:
        The oriented estimate, interval, undefined share and replicates.

    Raises:
        ValueError: If the metric's direction is "descriptive".
    """
    sign = direction_sign(info["direction"])
    key, params = info["key"], info["params"]
    keep = set(ids)
    runs = []
    for table in (table_a, table_b):
        assert keep <= set(table["example_id"].astype(str)), "some ids have no evidence rows"
        restricted = table[table["example_id"].astype(str).isin(keep)]
        # A cluster missing from labels would be dropped silently by the bootstrap.
        assert set(restricted[cluster].astype(str)) <= set(labels), f"{cluster} values outside labels"
        runs.append(MetricRun(key, params, restricted, METRICS[key].pool(restricted, params)))
    raw = paired_estimate(runs[0], runs[1], info["primary"], labels, weights, confidence,
                          cluster=cluster)
    if sign == 1:
        return raw
    return Estimate(
        estimate=None if raw.estimate is None else -raw.estimate,
        lo=None if raw.hi is None else -raw.hi,
        hi=None if raw.lo is None else -raw.lo,
        undefined_share=raw.undefined_share,
        replicates=-raw.replicates,
    )


def interval_status(estimate: Estimate, max_undefined_share: float) -> tuple[str, str | None]:
    """Whether a paired interval and p-value are reported, and if not, why.

    paired_tests.md, section 7: the difference is unavailable when the point
    estimate is undefined, or when the share u of undefined replicates is
    above u_max. With u <= u_max the status is "ok".

    Returns:
        ("ok", None), ("unavailable", "point estimate undefined") or
        ("unavailable", "undefined replicate share <u> above <u_max>").
    """
    if estimate.estimate is None:
        return "unavailable", "point estimate undefined"
    # u is recounted as n_undefined / B. The stored share is 1 - B_def / B, whose
    # rounding puts u = u_max just above u_max (1 - 198/200 = 0.010000000000000009),
    # which would wrongly make a difference at the threshold unavailable.
    share = int(np.isnan(estimate.replicates).sum()) / len(estimate.replicates)
    assert np.isclose(share, estimate.undefined_share), "undefined share does not match the replicates"
    if share > max_undefined_share:
        return "unavailable", f"undefined replicate share {share:g} above {max_undefined_share:g}"
    return "ok", None

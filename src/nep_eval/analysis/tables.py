"""Reporting tables: per-cell breakdowns and the performance table (spec 9 "Outputs")."""

import pandas as pd

from nep_eval.analysis.specs import MetricSpec, population_counts
from nep_eval.metrics.common import require_non_null
from nep_eval.metrics.edit_f1 import pooled_edit
from nep_eval.metrics.stable_f1 import pooled_stable

PERFORMANCE_COLUMNS = [
    "condition_id", "n_batches", "median_batch_latency_s", "generated_tokens_per_s",
    "examples_per_s", "max_gpu_peak_allocated_bytes", "max_gpu_peak_reserved_bytes",
    "status", "reason",
]

# These are five distinct questions, not components of one composite score.
# Keep their original populations and denominators visible in any slide export.
HEADLINE_METRICS = (
    ("em_h1", "Exact next state", "higher"),
    ("edit_f1", "Joint edit F1", "higher"),
    ("fir", "False intervention", "lower"),
    ("work_reduction", "Work reduction", "higher"),
    ("stable_f1_h2", "Stable edit F1 (k=2, proposed)", "higher"),
)


def headline_metrics(scores: pd.DataFrame) -> pd.DataFrame:
    """Selects presentation metrics without changing their populations or scores.

    Args:
        scores: The full score table from ``score_table``.

    Returns:
        One row per condition and headline metric, including the original
        numerator, denominator, eligible count, status, and coverage.

    Raises:
        ValueError: If a condition is missing a required metric or has duplicates.
    """
    rows: list[dict] = []
    for condition_id, group in scores.groupby("condition_id", sort=False):
        for metric, label, direction in HEADLINE_METRICS:
            selected = group[group["metric"] == metric]
            if len(selected) != 1:
                raise ValueError(f"{condition_id}: expected one {metric} row, got {len(selected)}")
            row = selected.iloc[0]
            rows.append({"condition_id": condition_id, "metric": metric,
                         "label": label, "direction": direction,
                         **{column: row[column] for column in (
                             "estimate", "n_eligible", "numerator", "denominator",
                             "status", "reason", "scheduled", "valid", "coverage",
                             "n_clusters", "cluster_unit")}})
    return pd.DataFrame(rows)


def stability_diagnostics(conditions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Reports the metric-6 population and both edit scores on the same k=2 rows.

    This makes the temporal score's denominator visible. The immediate edit F1
    is recomputed on the stable-eligible population solely for a fair
    descriptive comparison; it is not a second model evaluation.
    """
    rows: list[dict] = []
    for condition_id, examples in conditions.items():
        statuses = examples["stable_h2_status"]
        eligible = examples[statuses == "ok"]
        immediate = pooled_edit(eligible)["edit_f1"]
        stable = pooled_stable(examples)["stable_f1_h2"]
        require_non_null(eligible, ["n_ref_blocks", "n_ref_stable_h2", "n_pred_blocks",
                                    "match_credit_stable_h2"], "stability_diagnostics")
        reference_blocks = int(eligible["n_ref_blocks"].sum())
        stable_blocks = int(eligible["n_ref_stable_h2"].sum())
        rows.append({
            "condition_id": condition_id,
            "scheduled": len(examples),
            "valid": int(examples["is_valid"].sum()),
            "observed_h2": int((statuses != "censored").sum()),
            "censored_h2": int((statuses == "censored").sum()),
            "no_prediction_h2": int((statuses == "no_prediction").sum()),
            "eligible_h2": len(eligible),
            "immediate_reference_blocks": reference_blocks,
            "stable_reference_blocks": stable_blocks,
            "retention_share": stable_blocks / reference_blocks if reference_blocks else None,
            "predicted_blocks": int(eligible["n_pred_blocks"].sum()),
            "stable_match_credit": float(eligible["match_credit_stable_h2"].sum()),
            "immediate_edit_f1_same_population": immediate.value,
            "stable_f1_h2": stable.value,
            "stable_f1_numerator": stable.numerator,
            "stable_f1_denominator": stable.denominator,
        })
    return pd.DataFrame(rows)


def breakdown(
    examples: pd.DataFrame,
    by: str,
    specs: list[MetricSpec],
    work_bins: list[float] | None = None,
) -> pd.DataFrame:
    """Computes each pooled metric inside each group of one column (spec 9 "Breakdowns").

    Groups are reporting cells, not bootstrap clusters, so no intervals are
    given. Rows with a null group value (for example context_length_used of a
    failed row) form their own group instead of being dropped.

    Args:
        examples: The examples table of one condition.
        by: The column to group by, or "work_bin" to group work_needed into
            the half-open bins [edge_i, edge_i+1) given by work_bins.
        specs: The metric groups to compute in each cell.
        work_bins: Bin edges over work_needed. Required when by == "work_bin".

    Returns:
        One row per group value and metric name, with columns <by>, metric,
        n_rows, coverage (valid / rows in the cell), value, n_eligible and reason.

    Raises:
        ValueError: If the needed column is not in the examples table.
    """
    column = "work_needed" if by == "work_bin" else by
    if column not in examples.columns:
        raise ValueError(f"breakdown column '{column}' is not in the examples table")
    if by == "work_bin":
        assert work_bins is not None, "breakdown by 'work_bin' needs work_bins"
        require_non_null(examples, ["work_needed"], "breakdown")
        keys = pd.cut(examples["work_needed"].astype("float64"), work_bins, right=False)
    else:
        keys = examples[by]

    rows: list[dict] = []
    # observed=True lists only the bins that hold rows.
    for key, group in examples.groupby(keys, dropna=False, observed=True, sort=True):
        coverage = population_counts(group)["coverage"]
        for spec in specs:
            for name, pooled in spec.fn(group).items():
                rows.append({by: key, "metric": name, "n_rows": len(group), "coverage": coverage,
                             "value": pooled.value, "n_eligible": pooled.n_eligible,
                             "reason": pooled.reason})
    return pd.DataFrame(rows, columns=[by, "metric", "n_rows", "coverage", "value",
                                       "n_eligible", "reason"])


def _max_or_none(values: pd.Series) -> int | None:
    """Returns the largest non-null value, or None when every value is null."""
    present = values.dropna()
    return int(present.max()) if len(present) > 0 else None


def performance_table(examples: pd.DataFrame, num_candidates: dict[str, int]) -> pd.DataFrame:
    """Summarises generation speed and memory per condition (spec 9 "performance tables").

    Baseline rows are excluded, since nothing was generated for them. A
    "timed" row is a row with a batch_latency_s, which only completed rows
    have. Batches are identified by (segment_id, worker_id, batch_id), and
    every batch is counted once.

    Columns:
        condition_id: One row per non-baseline condition.
        n_batches: Number of distinct timed batches.
        median_batch_latency_s: Median batch_latency_s over the distinct batches.
        generated_tokens_per_s: The numerator is the sum of
            generated_token_count over timed rows. The denominator is the sum
            of batch_latency_s over the distinct batches. batch_latency_s
            times the generate call only (between device synchronizations),
            not prompt rendering or writing.
        examples_per_s: The number of timed rows over the same denominator.
        max_gpu_peak_allocated_bytes, max_gpu_peak_reserved_bytes: The largest
            recorded peak over the condition's rows, or None if none was
            recorded (for example on CPU).
        status, reason: "ok" with a null reason, or "unavailable" with a reason.

    The examples table holds only candidate 0 of each example. When a run
    generated more than one candidate per example, batches holding only other
    candidates are missing and the latencies include other candidates' work,
    so every value would be wrong. Such a condition gets a row with all
    values null and status "unavailable".

    Args:
        examples: An examples table (one or more conditions).
        num_candidates: The run's num_candidates for each non-baseline condition_id.
    """
    rows: list[dict] = []
    generated = examples[(examples["generation_status"] != "baseline").to_numpy(dtype=bool)]
    batch_key = ["segment_id", "worker_id", "batch_id"]
    for condition_id in sorted(generated["condition_id"].unique()):
        assert condition_id in num_candidates, f"num_candidates not given for {condition_id!r}"
        if num_candidates[condition_id] != 1:
            row: dict = {column: None for column in PERFORMANCE_COLUMNS}
            row.update(condition_id=str(condition_id), status="unavailable",
                       reason="num_candidates > 1: examples table holds candidate 0 only")
            rows.append(row)
            continue
        condition = generated[(generated["condition_id"] == condition_id).to_numpy(dtype=bool)]
        timed = condition[condition["batch_latency_s"].notna().to_numpy(dtype=bool)]
        require_non_null(timed, [*batch_key, "generated_token_count"], "performance_table")
        # Counting each batch once is only correct if all its rows carry one latency.
        assert (timed.groupby(batch_key)["batch_latency_s"].nunique() == 1).all(), (
            "rows of one batch have different batch_latency_s"
        )
        batches = timed.drop_duplicates(batch_key)
        total_latency = float(batches["batch_latency_s"].sum())
        tokens = float(timed["generated_token_count"].sum())
        median = float(batches["batch_latency_s"].median()) if len(batches) > 0 else None
        rows.append({
            "condition_id": str(condition_id),
            "n_batches": len(batches),
            "median_batch_latency_s": median,
            "generated_tokens_per_s": tokens / total_latency if total_latency > 0 else None,
            "examples_per_s": len(timed) / total_latency if total_latency > 0 else None,
            "max_gpu_peak_allocated_bytes": _max_or_none(condition["gpu_peak_allocated_bytes"]),
            "max_gpu_peak_reserved_bytes": _max_or_none(condition["gpu_peak_reserved_bytes"]),
            "status": "ok",
            "reason": None,
        })
    return pd.DataFrame(rows, columns=PERFORMANCE_COLUMNS)

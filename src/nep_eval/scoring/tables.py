"""The code-free examples table and the code-bearing texts table (design 6.4, 6.6.2)."""

import pandas as pd

from nep_eval.anchors import ScheduledItem
from nep_eval.data import Trajectory
from nep_eval.diffs import extract_blocks, line_work
from nep_eval.inference.work import Key

# Column name -> pandas nullable dtype. Nullable dtypes keep a missing value as
# <NA>, so it never turns into a NaN float or the string "None".
EXAMPLE_COLUMNS: dict[str, str] = {
    "run_id": "string", "scoring_id": "string", "condition_id": "string",
    "example_id": "string", "candidate_index": "Int64", "trajectory_id": "string",
    "developer_id": "string", "language": "string", "anchor_index": "Int64",
    "requested_context_cap": "Int64", "context_length": "Int64", "context_length_used": "Int64",
    "available_follow_up": "Int64", "generation_status": "string", "attempts": "Int64",
    "failure_reason": "string", "stop_reason": "string", "hit_max_new_tokens": "boolean",
    "prompt_token_count": "Int64", "generated_token_count": "Int64", "n_dropped_diffs": "Int64",
    "session_id": "string", "worker_id": "Int64", "batch_id": "Int64", "batch_size": "Int64",
    "batch_latency_s": "Float64", "batch_duration_s": "Float64",
    "gpu_peak_allocated_bytes": "Int64", "gpu_peak_reserved_bytes": "Int64",
    "parse_status": "string", "parse_reason": "string", "is_valid": "boolean",
    "n_ref_blocks": "Int64", "work_needed": "Int64",
}

# The text columns of the analysis tables (design 6.7.10): condition labels,
# metric and output names, populations, breakdown names and cells, flip classes
# and fixed reason strings. Analysis reads only code-free files, so none of
# them can hold code.
ANALYSIS_TEXT_COLUMNS: frozenset[str] = frozenset(
    {"label", "label_a", "label_b", "output", "population", "by", "cell",
     "conventional", "novel", "class", "design_effect_reason"})

# The only string columns a code-free table may hold: IDs, statuses and reasons.
# Evidence tables add status, reason and metric_name (design 6.4).
TEXT_ALLOWED_COLUMNS: frozenset[str] = frozenset(
    {name for name, dtype in EXAMPLE_COLUMNS.items() if dtype == "string"}
    | {"status", "reason", "metric_name"} | ANALYSIS_TEXT_COLUMNS)

# Record fields copied unchanged into the examples row of a completed example.
_RECORD_FIELDS = (
    "stop_reason", "hit_max_new_tokens", "prompt_token_count", "generated_token_count",
    "session_id", "worker_id", "batch_id", "batch_size", "batch_latency_s", "batch_duration_s",
)


# Columns filled from the generation, null for the no-change baseline.
_GENERATION_COLUMNS = (
    "attempts", "failure_reason", "context_length_used", "n_dropped_diffs",
    *_RECORD_FIELDS, "gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes",
)


def _check_predictions(predictions: str) -> None:
    """Raises ValueError unless predictions is "model" or "no_change"."""
    if predictions not in ("model", "no_change"):
        raise ValueError(f"predictions={predictions!r} is not allowed; allowed: ['model', 'no_change']")


def typed_table(rows: list[dict], columns: dict[str, str]) -> pd.DataFrame:
    """Builds a DataFrame with exactly the given columns and nullable dtypes."""
    for row in rows:
        assert set(row) == set(columns), f"row columns differ: {sorted(set(row) ^ set(columns))}"
    # object dtype first, so None reaches astype unchanged and becomes <NA>.
    frame = pd.DataFrame(rows, columns=list(columns), dtype=object)
    return frame.astype(columns)


def examples_table(
    run_id: str,
    scoring_id: str,
    condition_id: str,
    predictions: str,
    schedule: list[ScheduledItem],
    resolved: dict[Key, dict],
    parsed: dict[str, tuple[str | None, str, str | None]],
    trajectories: dict[str, Trajectory],
) -> pd.DataFrame:
    """Builds examples.parquet: one code-free row per scheduled example (candidate 0).

    Args:
        run_id: The run being scored.
        scoring_id: This scoring's ID.
        condition_id: The run's condition ID, or "no_change" for the baseline.
        predictions: "model" or "no_change". For "no_change" every row has
            generation_status "baseline" and null generation fields, so the
            run's own generation failures do not appear as the baseline's.
        schedule: The run's schedule.
        resolved: resolve_items output.
        parsed: example_id -> (predicted, parse_status, parse_reason).
        trajectories: trajectory_id -> trajectory. Used only for the block count
            and line work of the reference edit, not copied into the table.

    Returns:
        A table with exactly EXAMPLE_COLUMNS.

    Raises:
        ValueError: If predictions is not "model" or "no_change".
    """
    _check_predictions(predictions)
    rows: list[dict] = []
    for item in schedule:
        if item.candidate_index != 0:
            continue
        _, parse_status, parse_reason = parsed[item.example_id]
        row: dict = {
            "run_id": run_id, "scoring_id": scoring_id, "condition_id": condition_id,
            "example_id": item.example_id, "candidate_index": item.candidate_index,
            "trajectory_id": item.trajectory_id, "developer_id": item.developer_id,
            "language": item.language, "anchor_index": item.anchor_index,
            "requested_context_cap": item.requested_context_cap,
            "context_length": item.context_length,
            "available_follow_up": item.available_follow_up,
            "parse_status": parse_status, "parse_reason": parse_reason,
            "is_valid": parse_status == "valid",
        }
        # The reference edit is the step from the anchor to the next state.
        trajectory = trajectories[item.trajectory_id]
        current = trajectory.content(item.anchor_index)
        target = trajectory.content(item.anchor_index + 1)
        row["n_ref_blocks"] = len(extract_blocks(current, target))
        row["work_needed"] = line_work(current, target)
        if predictions == "no_change":
            # No model ran: generation fields are null and the context is the scheduled one.
            row.update({c: None for c in _GENERATION_COLUMNS})
            row.update(generation_status="baseline", context_length_used=item.context_length)
            rows.append(row)
            continue
        info = resolved[(item.example_id, item.candidate_index)]
        record = info["record"]
        row.update(generation_status=info["generation_status"], attempts=info["attempts"],
                   failure_reason=info["failure_reason"])
        for field in _RECORD_FIELDS:
            row[field] = record[field] if record is not None else None
        row["context_length_used"] = record["context_length_used"] if record is not None else None
        row["n_dropped_diffs"] = record["dropped_diffs"] if record is not None else None
        if info["generation_status"] == "failed":
            # The prompt of a failed attempt was rendered, so its used context is
            # known. Without it, exactly-k comparisons would silently drop failed
            # rows instead of counting them as not valid. A field the record
            # lacks stays None.
            last_failed = info["last_failed_record"]
            row["context_length_used"] = last_failed.get("context_length_used")
            row["prompt_token_count"] = last_failed.get("prompt_token_count")
            row["n_dropped_diffs"] = last_failed.get("dropped_diffs")
        peak = (record["peak_memory"] if record is not None else None) or {}
        row["gpu_peak_allocated_bytes"] = peak.get("allocated_bytes")
        row["gpu_peak_reserved_bytes"] = peak.get("reserved_bytes")
        rows.append(row)
    return typed_table(rows, EXAMPLE_COLUMNS)


def texts_table(
    predictions: str, schedule: list[ScheduledItem], resolved: dict[Key, dict], parsed: dict
) -> pd.DataFrame:
    """Builds texts.parquet: the code-bearing prompt, raw output and prediction.

    A failed example shows the prompt of its last failed attempt and no output.
    A skipped or missing example has no prompt text.

    For predictions == "no_change" there is no prompt or output: both are null.

    Returns:
        A table with columns example_id, prompt_text, raw_output, predicted.

    Raises:
        ValueError: If predictions is not "model" or "no_change".
    """
    _check_predictions(predictions)
    rows: list[dict] = []
    for item in schedule:
        if item.candidate_index != 0:
            continue
        source = None
        if predictions == "model":
            info = resolved[(item.example_id, item.candidate_index)]
            source = info["record"] or info["last_failed_record"]
        rows.append({
            "example_id": item.example_id,
            "prompt_text": source["prompt_text"] if source else None,
            "raw_output": source["raw_output"] if source else None,
            "predicted": parsed[item.example_id][0],
        })
    return typed_table(rows, {"example_id": "string", "prompt_text": "string",
                              "raw_output": "string", "predicted": "string"})


def assert_code_free(table: pd.DataFrame, name: str) -> None:
    """Refuses a code-free table that has a text column outside the allow-list.

    A text column is a pandas string column, or an object column that holds
    at least one str.

    Args:
        table: The table about to be written.
        name: The table's name, used in the error message.

    Raises:
        ValueError: Naming every string or object column not in TEXT_ALLOWED_COLUMNS.
    """
    # An object column counts as text only if it holds a str. Evidence tables
    # can hold object columns of True, False and None, which carry no code.
    text_columns = [c for c in table.columns
                    if isinstance(table[c].dtype, pd.StringDtype)
                    or (table[c].dtype == object and table[c].map(lambda v: isinstance(v, str)).any())]
    bad = [c for c in text_columns if c not in TEXT_ALLOWED_COLUMNS]
    if bad:
        raise ValueError(f"table {name!r} has text columns that may hold code: {bad}; "
                         f"allowed: {sorted(TEXT_ALLOWED_COLUMNS)}")

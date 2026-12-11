"""Column names and nullable dtypes of examples.parquet and blocks.parquet (spec 8.1)."""

import pandas as pd

# Column name -> pandas nullable dtype. Nullable dtypes keep a missing value as
# <NA>, so it never turns into a NaN float or the string "None".
IDENTITY_COLUMNS = {
    "condition_id": "string", "run_id": "string", "example_id": "string",
    "candidate_index": "Int64", "trajectory_id": "string", "developer_id": "string",
    "language": "string", "anchor_index": "Int64", "requested_context_cap": "Int64",
    "context_length": "Int64", "context_length_used": "Int64", "available_follow_up": "Int64",
}


GENERATION_COLUMNS = {
    "generation_status": "string", "attempts": "Int64", "failure_reason": "string",
    "raw_output": "string", "fence": "string", "prompt_token_count": "Int64",
    "generated_token_count": "Int64", "hit_max_new_tokens": "boolean", "stop_reason": "string",
    "segment_id": "Int64", "worker_id": "Int64", "batch_id": "Int64", "batch_size": "Int64",
    "batch_latency_s": "Float64", "batch_duration_s": "Float64",
    "gpu_peak_allocated_bytes": "Int64", "gpu_peak_reserved_bytes": "Int64",
}


PARSE_COLUMNS = {
    "parse_status": "string", "parse_reason": "string", "is_valid": "boolean",
    "predicted_state": "string", "current_state": "string", "target_state": "string",
}


QUALITY_COLUMNS = {
    "jaccard": "Float64", "n_pred_blocks": "Int64", "n_ref_blocks": "Int64",
    "match_credit": "Float64", "work_needed": "Int64", "work_remaining": "Int64",
    "stable_h2_status": "string", "n_ref_stable_h2": "Int64",
    "match_credit_stable_h2": "Float64",
}


BLOCK_COLUMNS = {
    "example_id": "string", "candidate_index": "Int64", "side": "string", "block_index": "Int64",
    "op": "string", "start": "Int64", "end": "Int64", "payload": "string", "payload_len": "Int64",
    "matched_index": "Int64", "q": "Float64",
}


# Record fields copied unchanged into the generation columns.
RECORD_FIELDS = (
    "raw_output", "fence", "prompt_token_count", "generated_token_count", "hit_max_new_tokens",
    "stop_reason", "segment_id", "worker_id", "batch_id", "batch_size",
    "batch_latency_s", "batch_duration_s",
)


def example_columns(em_horizons: list[int]) -> dict[str, str]:
    """Returns the examples.parquet columns and dtypes, in their fixed order."""
    em_columns: dict[str, str] = {}
    for h in em_horizons:
        em_columns[f"em_h{h}"] = "Int64"
        em_columns[f"em_h{h}_status"] = "string"
    return {**IDENTITY_COLUMNS, **GENERATION_COLUMNS, **PARSE_COLUMNS, **em_columns, **QUALITY_COLUMNS}


def typed_table(rows: list[dict], columns: dict[str, str]) -> pd.DataFrame:
    """Builds a DataFrame with exactly the given columns and nullable dtypes."""
    for row in rows:
        assert set(row) == set(columns), f"row columns differ: {sorted(set(row) ^ set(columns))}"
    # object dtype first, so None reaches astype unchanged and becomes <NA>.
    frame = pd.DataFrame(rows, columns=list(columns), dtype=object)
    return frame.astype(columns)

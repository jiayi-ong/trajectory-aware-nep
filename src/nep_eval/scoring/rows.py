"""Scoring one scheduled example into its examples row and block rows (spec 8.1)."""

from nep_eval.anchors import ScheduledItem
from nep_eval.data import Trajectory
from nep_eval.diffs import Block, extract_blocks, line_work
from nep_eval.matching import match_blocks
from nep_eval.metrics.exact_match import exact_match
from nep_eval.metrics.jaccard import line_jaccard
from nep_eval.metrics.stable_f1 import STABLE_K, stable_evidence
from nep_eval.parsing import parse_fenced_v1
from nep_eval.scoring.columns import RECORD_FIELDS


def output_before_stop(raw_output: str, fence: str) -> str:
    """Cuts a stop_string output right after the stop string "\\n" + fence.

    Spec 8.1: generation stopped by the stop string counts as end of output for
    the complete-line check. The stopping token can overhang the fence (e.g.
    "````", "``` " or "```python"), and the parser would then read the closing
    line as content and report "unterminated". If the output starts with the
    fence, the stop string began with the prompt's final "\\n" (see
    generators.trim), so the cut is right after that leading fence.

    Args:
        raw_output: The stored output of a record with stop_reason "stop_string".
        fence: The record's fence.

    Returns:
        The output up to and including the first stop.

    Raises:
        AssertionError: If the output holds no stop, which contradicts its stop_reason.
    """
    if raw_output.startswith(fence):
        return raw_output[:len(fence)]
    i = raw_output.find("\n" + fence)
    assert i != -1, "stop_reason is 'stop_string' but the output holds no stop string"
    return raw_output[:i + 1 + len(fence)]


def _identity_columns(item: ScheduledItem, resolved: dict) -> dict:
    """Returns the identity, resolution and copied record columns of one example.

    Record fields are None when the key has no completed or skipped record.
    """
    record = resolved["record"]
    row: dict = {
        "example_id": item.example_id, "candidate_index": item.candidate_index,
        "trajectory_id": item.trajectory_id, "developer_id": item.developer_id,
        "language": item.language, "anchor_index": item.anchor_index,
        "requested_context_cap": item.requested_context_cap, "context_length": item.context_length,
        "available_follow_up": item.available_follow_up,
        "generation_status": resolved["generation_status"], "attempts": resolved["attempts"],
        "failure_reason": resolved["failure_reason"],
    }
    for field in RECORD_FIELDS:
        row[field] = record[field] if record is not None else None
    peak = (record["peak_memory"] if record is not None else None) or {}
    row["gpu_peak_allocated_bytes"] = peak.get("allocated_bytes")
    row["gpu_peak_reserved_bytes"] = peak.get("reserved_bytes")
    return row


def _parse_prediction(
    item: ScheduledItem, resolved: dict, current: str, predictions: str
) -> tuple[dict, str | None, str, str | None]:
    """Parses the prediction of one example (spec 8.1 step 4).

    Args:
        item: The scheduled example.
        resolved: Its resolve_items value.
        current: The current state, which the no-change baseline predicts.
        predictions: "model" or "no_change".

    Returns:
        (context_fields, predicted, parse_status, parse_reason).
        context_fields holds context_length_used and, for a failed row, the
        fence and prompt_token_count of its last failed record. They replace
        the copied record columns of the same name.
    """
    record = resolved["record"]
    status = resolved["generation_status"]
    fields: dict = {}
    predicted: str | None
    if predictions == "no_change":
        fields["context_length_used"] = item.context_length
        predicted, parse_status, parse_reason = current, "valid", None
    else:
        fields["context_length_used"] = record["context_length_used"] if record is not None else None
        if status == "failed":
            # The prompt of a failed attempt was rendered, so its used context is
            # known. Without it, exactly-k comparisons would silently drop failed
            # rows instead of counting them as not valid. A field the record
            # lacks (prompt_token_count, after a failed generate call) stays None.
            last_failed = resolved["last_failed_record"]
            for field in ("context_length_used", "fence", "prompt_token_count"):
                fields[field] = last_failed.get(field)
        if status == "completed":
            # The stored raw_output stays unchanged; only the parser input is cut.
            raw_output = record["raw_output"]
            if record["stop_reason"] == "stop_string":
                raw_output = output_before_stop(raw_output, record["fence"])
            parsed = parse_fenced_v1(raw_output, record["fence"])
            predicted, parse_status, parse_reason = parsed.state, parsed.status, parsed.reason
        else:
            # Failed and skipped rows keep their reason; a missing row has only its status.
            reason = resolved["failure_reason"] if status in ("failed", "skipped") else status
            predicted, parse_status, parse_reason = None, "no_prediction", reason
    return fields, predicted, parse_status, parse_reason


def _em_columns(
    item: ScheduledItem, trajectory: Trajectory, predicted: str | None, is_valid: bool,
    em_horizons: list[int],
) -> dict:
    """Returns the exact-match columns em_h{h} and em_h{h}_status (metric 1).

    A reference beyond the last state is unobserved, so the value is censored
    instead of counted as a miss.
    """
    columns: dict = {}
    for h in em_horizons:
        if item.available_follow_up < h:
            columns[f"em_h{h}"], columns[f"em_h{h}_status"] = None, "censored"
        else:
            columns[f"em_h{h}"] = exact_match(predicted if is_valid else None,
                                              trajectory.content(item.anchor_index + h))
            columns[f"em_h{h}_status"] = "ok"
    return columns


def _evidence_columns(
    current: str, target: str, predicted: str | None, is_valid: bool
) -> tuple[dict, list[Block], list[Block], list[tuple[int, int, float]]]:
    """Returns the evidence columns of metrics 2-5 and the blocks they were built from.

    Reference-side values are filled for every row; prediction-side values
    need a valid prediction and are null otherwise.

    Returns:
        (columns, pred_blocks, ref_blocks, pairs). pairs are the matched
        (pred index, ref index, credit) triples; pred_blocks and pairs are
        empty without a valid prediction.
    """
    ref_blocks = extract_blocks(current, target)
    columns: dict = {"n_ref_blocks": len(ref_blocks), "work_needed": line_work(current, target)}
    pred_blocks: list[Block] = []
    pairs: list[tuple[int, int, float]] = []
    if is_valid:
        pred_blocks = extract_blocks(current, predicted)
        columns["match_credit"], pairs = match_blocks(pred_blocks, ref_blocks)
        columns["n_pred_blocks"] = len(pred_blocks)
        columns["jaccard"] = line_jaccard(predicted, target)
        columns["work_remaining"] = line_work(predicted, target)
    else:
        columns.update(match_credit=None, n_pred_blocks=None, jaccard=None, work_remaining=None)
    return columns, pred_blocks, ref_blocks, pairs


def _block_rows(
    item: ScheduledItem, pred_blocks: list[Block], ref_blocks: list[Block],
    pairs: list[tuple[int, int, float]],
) -> list[dict]:
    """Returns one blocks.parquet row per block, with its matched partner and credit q."""
    pred_partner = {p: (r, q) for p, r, q in pairs}
    ref_partner = {r: (p, q) for p, r, q in pairs}
    block_rows: list[dict] = []
    for side, blocks, partner in (("pred", pred_blocks, pred_partner), ("ref", ref_blocks, ref_partner)):
        for index, block in enumerate(blocks):
            matched_index, q = partner.get(index, (None, None))
            block_rows.append({
                "example_id": item.example_id, "candidate_index": item.candidate_index,
                "side": side, "block_index": index, "op": block.op, "start": block.start,
                "end": block.end, "payload": block.payload, "payload_len": len(block.payload),
                "matched_index": matched_index, "q": q,
            })
    return block_rows


def score_row(
    item: ScheduledItem,
    resolved: dict,
    trajectory: Trajectory,
    em_horizons: list[int],
    predictions: str,
) -> tuple[dict, list[dict]]:
    """Scores one scheduled example and returns its examples row and block rows.

    The row has every examples.parquet column except condition_id and run_id,
    which come from the run and are added by the caller.

    Args:
        item: The scheduled example.
        resolved: Its resolve_items value. For predictions == "no_change" only
            generation_status ("baseline") is used.
        trajectory: The trajectory with trajectory_id == item.trajectory_id.
        em_horizons: Offsets h for the exact-match columns em_h{h}.
        predictions: "model" or "no_change".

    Returns:
        The examples row, and the block rows (ref side always, pred side only
        for a valid prediction).
    """
    a = item.anchor_index
    current = trajectory.content(a)
    target = trajectory.content(a + 1)
    row = _identity_columns(item, resolved)

    # Parse (spec 8.1 step 4).
    context_fields, predicted, parse_status, parse_reason = _parse_prediction(
        item, resolved, current, predictions)
    row.update(context_fields)
    is_valid = parse_status == "valid"
    row.update(parse_status=parse_status, parse_reason=parse_reason, is_valid=is_valid,
               predicted_state=predicted, current_state=current, target_state=target)

    # Metric 1: exact match at each horizon.
    row.update(_em_columns(item, trajectory, predicted, is_valid, em_horizons))

    # Metrics 2-5 evidence.
    evidence, pred_blocks, ref_blocks, pairs = _evidence_columns(current, target, predicted, is_valid)
    row.update(evidence)
    if item.available_follow_up < STABLE_K:
        row.update(stable_h2_status="censored", n_ref_stable_h2=None,
                   match_credit_stable_h2=None)
    elif not is_valid:
        row.update(stable_h2_status="no_prediction", n_ref_stable_h2=None,
                   match_credit_stable_h2=None)
    else:
        n_stable, credit = stable_evidence(current, target, predicted,
                                           [trajectory.content(a + 2)])
        row.update(stable_h2_status="ok", n_ref_stable_h2=n_stable,
                   match_credit_stable_h2=credit)
    return row, _block_rows(item, pred_blocks, ref_blocks, pairs)

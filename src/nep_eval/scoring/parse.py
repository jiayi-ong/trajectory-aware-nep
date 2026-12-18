"""Parsing the prediction of one scheduled example (design 6.1, spec 8.1 step 4)."""

from nep_eval.parsing import parse_fenced_v1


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


def parse_prediction(
    resolved: dict, current: str, predictions: str
) -> tuple[str | None, str, str | None]:
    """Parses the prediction of one example (spec 8.1 step 4).

    Args:
        resolved: Its resolve_items value.
        current: The current state, which the no-change baseline predicts.
        predictions: "model" or "no_change".

    Returns:
        (predicted, parse_status, parse_reason). A failed, skipped or missing
        example has no prediction: its status is "no_prediction" and its reason
        is the failure reason, or "missing" for a missing example.
    """
    if predictions == "no_change":
        return current, "valid", None
    status = resolved["generation_status"]
    if status == "completed":
        record = resolved["record"]
        # The stored raw_output stays unchanged; only the parser input is cut.
        raw_output = record["raw_output"]
        if record["stop_reason"] == "stop_string":
            raw_output = output_before_stop(raw_output, record["fence"])
        parsed = parse_fenced_v1(raw_output, record["fence"])
        return parsed.state, parsed.status, parsed.reason
    # Failed and skipped examples keep their reason; a missing one has only its status.
    reason = resolved["failure_reason"] if status in ("failed", "skipped") else status
    return None, "no_prediction", reason

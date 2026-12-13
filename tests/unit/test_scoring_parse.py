"""Tests for turning a resolved example into a parsed prediction (design 6.1)."""

import pytest

from nep_eval.parsing import parse_fenced_v1
from nep_eval.scoring.parse import output_before_stop, parse_prediction


@pytest.mark.parametrize("raw_output, cut", [
    ("a\n````", "a\n```"),                  # the stopping token "``" overhangs the fence
    ("a\n``` ", "a\n```"),                  # a token "``` " with a trailing space
    ("a\n```python", "a\n```"),             # a token "```python"
    ("```python", "```"),                   # stop matched across the prompt's final "\n"
    ("a\n```\nb\n```", "a\n```"),           # only the first occurrence counts
])
def test_output_before_stop_cuts_after_first_fence(raw_output: str, cut: str) -> None:
    """A stop_string output is cut right after the first "\n" + fence, or after a leading fence."""
    assert output_before_stop(raw_output, "```") == cut


def test_overhanging_stop_parses_as_valid() -> None:
    """Uncut, "a\n````" is unterminated; cut at the real stop, it is the state "a"."""
    assert parse_fenced_v1("a\n````", "```").reason == "unterminated"
    parsed = parse_fenced_v1(output_before_stop("a\n````", "```"), "```")
    assert (parsed.status, parsed.state) == ("valid", "a")


def test_parse_prediction_cases() -> None:
    # fenced_v1 removes exactly one framing newline before the closing fence, so
    # the raw output "x = 1\n\n```" holds the state "x = 1\n".
    completed = {"generation_status": "completed", "failure_reason": None,
                 "record": {"raw_output": "x = 1\n\n```", "fence": "```", "stop_reason": "stop_string"}}
    assert parse_prediction(completed, "x = 0\n", "model") == ("x = 1\n", "valid", None)
    assert parse_prediction({"generation_status": "baseline"}, "x = 0\n", "no_change") == ("x = 0\n", "valid", None)
    failed = {"generation_status": "failed", "failure_reason": "E: boom", "record": None}
    assert parse_prediction(failed, "x", "model") == (None, "no_prediction", "E: boom")
    missing = {"generation_status": "missing", "failure_reason": None, "record": None}
    assert parse_prediction(missing, "x", "model") == (None, "no_prediction", "missing")

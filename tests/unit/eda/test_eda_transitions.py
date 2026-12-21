"""Tests for nep_eda.transitions: similarity, kept transitions, capture-flagged steps and A-B-A returns."""
import pandas as pd
import pytest

from nep_eda.transitions import capture_flagged, change_shape, kept_pairs, return_steps, similarity


def test_similarity() -> None:
    assert similarity("abcd", "abcd") == 1.0
    assert similarity("abcd", "wxyz") == 0.0
    assert similarity("", "") == 1.0
    assert 0.5 < similarity("abcdef", "abcdeX") < 1.0


def test_kept_pairs_are_consecutive_rows_of_one_group() -> None:
    rows = pd.DataFrame({
        "outcome_completion_id": ["g1", "g1", "g1", "g2", "g2", "g1"],
        "edit_completion_id": ["e1", "e3", "e2", "e2", "e4", "e1"],   # g1 repeats e1
        "edit_timestamp": [10, 30, 20, 20, 40, 10],
    })
    # g1: e1 -> e2 -> e3 (by time, the repeat counted once); g2: e2 -> e4. e3 -> e4 is no group's step.
    assert kept_pairs(rows) == {("e1", "e2"), ("e2", "e3"), ("e2", "e4")}


def test_capture_flagged() -> None:
    full = "import os\nvalue = compute(1)\nprint(value)\n"
    window = "ute(1)\nprint(value)\n"
    assert capture_flagged(full, window, False, False)          # the window start moved
    assert capture_flagged(window, full, False, False)
    assert capture_flagged(full, full, True, False)             # the earlier side is a cut tail
    assert capture_flagged(full, full, False, True)             # the later side is
    assert not capture_flagged(full, full + "x = 1\n", False, False)


def test_return_steps() -> None:
    p, q = "a" * 50 + "b" * 50, "z" * 100
    texts = [p, q, "z" * 99 + "y", p[:-1] + "c", q]
    # The step into position 1 (p -> q) is followed by a return to p at position 3: two steps after q.
    assert return_steps(texts, 1, return_sim=0.9) == 2
    assert return_steps(texts, 1, return_sim=0.999) is None     # nothing that close to p comes back
    with pytest.raises(ValueError):
        return_steps(texts, 0, return_sim=0.9)               # position 0 has no step into it


def test_change_shape() -> None:
    p = "\n".join(f"line {i}" for i in range(10))
    assert change_shape(p, "\n".join(f"line {i}" for i in range(5)), 0.8) == "deletion"
    assert change_shape(p, p + "\n" + "\n".join(f"new {i}" for i in range(5)), 0.8) == "insertion"
    assert change_shape(p, "\n".join(f"other {i}" for i in range(10)), 0.8) == "other"
    assert change_shape(p, "", 0.8) == "deletion"             # everything deleted
    assert change_shape(p, p.replace("line 9", "line nine"), 0.8) == "other"   # same length: neither

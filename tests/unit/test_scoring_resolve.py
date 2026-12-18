"""Tests for resolving scheduled examples against observation records (spec 8.1)."""

import pytest

from nep_eval.anchors import ScheduledItem
from nep_eval.scoring.resolve import resolve_items
from nep_eval.store import IntegrityError


def item(example_id: str) -> ScheduledItem:
    """Builds a minimal scheduled item for resolve_items tests."""
    return ScheduledItem(example_id, 0, "t", None, "python", 0, 2, 1, 1, 1)


def test_resolve_statuses() -> None:
    """Hand records give one key each of completed, failed, skipped and missing."""
    schedule = [item("c"), item("f"), item("s"), item("m")]
    error = {"type": "OOM", "message": "boom", "stage": "generate", "traceback": ""}
    records = [
        {"example_id": "c", "candidate_index": 0, "status": "failed", "error": error},
        {"example_id": "c", "candidate_index": 0, "status": "completed", "error": None},
        {"example_id": "f", "candidate_index": 0, "status": "failed",
         "error": {**error, "message": "first"}},
        {"example_id": "f", "candidate_index": 0, "status": "failed", "error": error},
        {"example_id": "s", "candidate_index": 0, "status": "skipped", "error": None,
         "skip_reason": "context_overflow"},
    ]
    resolved = resolve_items(schedule, records)
    assert resolved[("c", 0)]["generation_status"] == "completed"
    assert resolved[("c", 0)]["attempts"] == 2
    assert resolved[("c", 0)]["record"] is records[1]
    # Only the exception type: the message can quote input text, and failure_reason goes into
    # the code-free examples.parquet. The message stays in the record under runs/.
    assert resolved[("f", 0)] == {"generation_status": "failed", "attempts": 2,
                                  "failure_reason": "OOM", "record": None,
                                  "last_failed_record": records[3]}
    assert resolved[("c", 0)]["last_failed_record"] is None  # completed wins over failed
    assert resolved[("s", 0)]["generation_status"] == "skipped"
    assert resolved[("s", 0)]["record"] is records[4]
    assert resolved[("s", 0)]["failure_reason"] == "context_overflow"
    assert resolved[("m", 0)] == {"generation_status": "missing", "attempts": 0,
                                  "failure_reason": None, "record": None,
                                  "last_failed_record": None}


def test_resolve_integrity_errors() -> None:
    """An unscheduled key and two completed records both raise."""
    with pytest.raises(IntegrityError, match="unscheduled"):
        resolve_items([item("a")], [{"example_id": "x", "candidate_index": 0, "status": "completed"}])
    twice = [{"example_id": "a", "candidate_index": 0, "status": "completed"}] * 2
    with pytest.raises(IntegrityError, match="two completed"):
        resolve_items([item("a")], twice)



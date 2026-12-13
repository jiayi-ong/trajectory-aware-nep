"""Tests for run IDs, sessions, the run lock and duplicate detection (design 6.2)."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from nep_eval.inference.session import (
    RunLockedError,
    check_lock,
    chunk_index,
    new_run_id,
    new_session_id,
    observation_path,
    release_lock,
    write_lock,
)
from nep_eval.inference.work import duplicate_completions

NOW = datetime(2026, 12, 14, 9, 30, 5, tzinfo=timezone.utc)


def test_ids_and_paths(tmp_path: Path) -> None:
    assert new_run_id(NOW, "jo", "qwen15b-cap3-q4") == "20261214-0930_jo_qwen15b-cap3-q4"
    assert new_session_id(NOW, "a3f9") == "20261214T093005-a3f9"
    assert observation_path(tmp_path, "S", 1, 12) == tmp_path / "observations" / "S-w01-c0012.jsonl"
    assert [chunk_index(n, 200) for n in (0, 199, 200, 401)] == [0, 0, 1, 2]
    with pytest.raises(ValueError):
        new_run_id(NOW, "j o", "c")
    with pytest.raises(ValueError):
        new_run_id(NOW, "jo", "")
    with pytest.raises(AssertionError):
        new_session_id(NOW, "A3F9")


def test_lock_rules(tmp_path: Path) -> None:
    write_lock(tmp_path, "A", NOW)
    check_lock(tmp_path, "A", NOW, 30)  # own session: ok
    with pytest.raises(RunLockedError, match="A"):
        check_lock(tmp_path, "B", NOW + timedelta(minutes=5), 30)  # fresh, other: refuse
    check_lock(tmp_path, "B", NOW + timedelta(minutes=31), 30)  # stale: ok
    release_lock(tmp_path, "B")
    assert (tmp_path / "LOCK").exists()  # not B's
    release_lock(tmp_path, "A")
    assert not (tmp_path / "LOCK").exists()


def test_check_lock_without_lock_file_is_ok(tmp_path: Path) -> None:
    check_lock(tmp_path, "A", NOW, 30)


def _write_obs(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def test_duplicate_completions_names_files(tmp_path: Path) -> None:
    done = {"example_id": "t1:0", "candidate_index": 0, "status": "completed"}
    other = {"example_id": "t2:0", "candidate_index": 0, "status": "completed"}
    failed = {"example_id": "t3:0", "candidate_index": 0, "status": "failed"}
    _write_obs(tmp_path / "s1-w00-c0000.jsonl", [done, other, failed])
    _write_obs(tmp_path / "s2-w00-c0000.jsonl", [done, failed])
    assert duplicate_completions(tmp_path) == [
        (("t1:0", 0), ["s1-w00-c0000.jsonl", "s2-w00-c0000.jsonl"])
    ]

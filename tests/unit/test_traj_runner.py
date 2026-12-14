"""Tests for the concurrent runner: resume, cost cap, interrupts and progress (design 6.9 and 6.13)."""
import json
import logging
import threading
import time
from pathlib import Path

import pytest

from nep_eval.store import read_jsonl
from nep_traj_analysis import runner
from nep_traj_analysis.runner import WorkItem, format_progress, latest_by_group, plan_attempts, run_calls

LOG = logging.getLogger("test_traj_runner")


def item(group_id: str) -> WorkItem:
    """A work item whose params carry the file key, as the annotate stage builds them."""
    return WorkItem(group_id, {"_file_key": f"k_{group_id}"})


def record(status: str = "ok", cost: float = 0.1, latency: float = 1.0) -> dict:
    """A minimal call record."""
    return {"status": status, "cost_usd": cost, "latency_s": latency,
            "usage": {"input_tokens": 1000, "output_tokens": 500}}


def run(items: list[WorkItem], call_fn, path: Path, concurrency: int = 2, max_cost: float = 100.0,
        max_attempts: int = 2) -> dict:
    """Runs with short timeouts and test defaults."""
    return run_calls(items, call_fn, path, concurrency=concurrency, max_attempts=max_attempts,
                     max_cost_usd=max_cost, progress_interval_s=0.05, session_id="s1", log=LOG)


def test_latest_by_group_takes_highest_attempt() -> None:
    """The latest record of a group is the one with the highest attempt index."""
    records = [{"group_id": "a", "attempt_index": 1, "status": "ok"},
               {"group_id": "a", "attempt_index": 0, "status": "api_error"}]
    assert latest_by_group(records)["a"]["status"] == "ok"


def test_plan_attempts() -> None:
    """Final statuses are never redone; api_error is retried while attempts remain."""
    prev = [{"group_id": "a", "attempt_index": 0, "status": "ok"},
            {"group_id": "b", "attempt_index": 0, "status": "api_error"},
            {"group_id": "c", "attempt_index": 1, "status": "api_error"},
            {"group_id": "e", "attempt_index": 0, "status": "invalid_output"}]
    plan = plan_attempts([item("a"), item("b"), item("c"), item("d"), item("e")], prev, max_attempts=2)
    assert [(w.group_id, i) for w, i in plan] == [("b", 1), ("d", 0)]


def test_records_are_keyed_by_group(tmp_path: Path) -> None:
    """A slow call finishes after a fast one; each saved record still names its own group."""
    def call_fn(work: WorkItem) -> dict:
        time.sleep(0.2 if work.group_id == "a" else 0)
        return {**record(), "echo": work.group_id}
    path = tmp_path / "responses.jsonl"
    result = run([item("a"), item("b")], call_fn, path)
    saved, _ = read_jsonl(path)
    assert [r["group_id"] for r in saved] == ["b", "a"]
    assert all(r["echo"] == r["group_id"] and r["file_key"] == f"k_{r['group_id']}" for r in saved)
    assert all(r["attempt_index"] == 0 and r["session_id"] == "s1" for r in saved)
    assert result == {"calls": 2, "cost_usd": pytest.approx(0.2), "stopped_by": None}


def test_never_more_than_concurrency_in_flight(tmp_path: Path) -> None:
    """At most `concurrency` calls run at once."""
    active, peak, lock = [0], [0], threading.Lock()

    def call_fn(work: WorkItem) -> dict:
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return record()
    run([item(str(i)) for i in range(8)], call_fn, tmp_path / "r.jsonl", concurrency=3)
    assert peak[0] == 3


def test_cost_cap_stops_submission(tmp_path: Path) -> None:
    """With 1.0 per call and a 2.0 cap, exactly two calls run."""
    result = run([item(str(i)) for i in range(5)], lambda w: record(cost=1.0), tmp_path / "r.jsonl",
                 concurrency=1, max_cost=2.0)
    assert result["calls"] == 2 and result["stopped_by"] == "cost_cap"


def test_refusal_stops_submission(tmp_path: Path) -> None:
    """After the first refused call, no new call starts; the refusal is saved."""
    result = run([item(str(i)) for i in range(5)], lambda w: record(status="refusal"), tmp_path / "r.jsonl",
                 concurrency=1)
    assert result["calls"] == 1 and result["stopped_by"] == "refusal"
    assert [r["status"] for r in read_jsonl(tmp_path / "r.jsonl")[0]] == ["refusal"]


def test_resume_counts_previous_cost(tmp_path: Path) -> None:
    """Spending from earlier sessions counts toward the cap."""
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps({"group_id": "old", "attempt_index": 0, **record(cost=1.5)}) + "\n", encoding="utf-8")
    result = run([item("old"), item("x"), item("y")], lambda w: record(cost=1.0), path, concurrency=1, max_cost=2.0)
    assert result["calls"] == 1 and result["stopped_by"] == "cost_cap"


def test_resume_retries_api_errors_only(tmp_path: Path) -> None:
    """A second session redoes the api_error group as attempt 1 and leaves final ones alone."""
    path = tmp_path / "r.jsonl"
    statuses = {"a": "ok", "b": "api_error"}
    run([item("a"), item("b")], lambda w: record(status=statuses[w.group_id]), path)
    seen: list[str] = []
    run([item("a"), item("b")], lambda w: seen.append(w.group_id) or record(), path)
    saved, _ = read_jsonl(path)
    assert seen == ["b"] and latest_by_group(saved)["b"]["attempt_index"] == 1


def test_truncated_tail_is_cut_before_appending(tmp_path: Path) -> None:
    """A partial last line from a killed write is removed, so the file stays readable after new appends."""
    path = tmp_path / "r.jsonl"
    complete = json.dumps({"group_id": "a", "attempt_index": 0, **record()}) + "\n"
    path.write_text(complete + '{"group_id": "b", "attem', encoding="utf-8")
    seen: list[str] = []
    run([item("a"), item("b")], lambda w: seen.append(w.group_id) or record(), path)
    saved, truncated = read_jsonl(path)
    assert seen == ["b"] and not truncated and [r["group_id"] for r in saved] == ["a", "b"]


def test_interrupt_drains_in_flight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first Ctrl+C stops new submissions but saves the calls already running."""
    real_wait = runner.wait
    calls = [0]

    def wait_once_interrupted(*args: object, **kwargs: object) -> object:
        calls[0] += 1
        if calls[0] == 1:
            raise KeyboardInterrupt
        return real_wait(*args, **kwargs)
    monkeypatch.setattr(runner, "wait", wait_once_interrupted)

    def call_fn(work: WorkItem) -> dict:
        time.sleep(0.05)
        return record()
    path = tmp_path / "r.jsonl"
    result = run([item(str(i)) for i in range(4)], call_fn, path, concurrency=2)
    saved, _ = read_jsonl(path)
    assert result["stopped_by"] == "interrupt" and result["calls"] == 2
    assert sorted(r["group_id"] for r in saved) == ["0", "1"]


def test_second_interrupt_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A second Ctrl+C while draining ends the process at once (os._exit), instead of joining the worker threads."""
    def always_interrupted(*args: object, **kwargs: object) -> object:
        raise KeyboardInterrupt
    monkeypatch.setattr(runner, "wait", always_interrupted)
    exit_codes = []

    def fake_exit(code: int) -> None:
        exit_codes.append(code)
        raise SystemExit(code)
    monkeypatch.setattr(runner.os, "_exit", fake_exit)
    with pytest.raises(SystemExit):
        run([item("a")], lambda w: record(), tmp_path / "r.jsonl")
    assert exit_codes == [130]


def test_fatal_error_saves_calls_in_flight(tmp_path: Path) -> None:
    """A fatal error stops new calls, saves the paid calls already running, then re-raises."""
    started = []

    def call_fn(work: WorkItem) -> dict:
        started.append(work.group_id)
        if work.group_id == "b":
            raise ValueError("bad request")
        time.sleep(0.3)
        return record()
    path = tmp_path / "r.jsonl"
    with pytest.raises(ValueError, match="bad request"):
        run([item("a"), item("b"), item("c")], call_fn, path, concurrency=2)
    saved, _ = read_jsonl(path)
    assert [r["group_id"] for r in saved] == ["a"] and "c" not in started


def test_fatal_error_propagates(tmp_path: Path) -> None:
    """An exception from a call (a fatal API error) stops the run."""
    def call_fn(work: WorkItem) -> dict:
        if work.group_id == "b":
            raise ValueError("bad request")
        return record()
    with pytest.raises(ValueError, match="bad request"):
        run([item("a"), item("b"), item("c")], call_fn, tmp_path / "r.jsonl", concurrency=1)


def test_format_progress() -> None:
    """The progress line of design 6.13."""
    rec = {"group_id": "g_1", "file_key": "g_1", "status": "ok", "latency_s": 41.2, "cost_usd": 0.18,
           "usage": {"input_tokens": 7100, "output_tokens": 5300}}
    assert format_progress(37, 98, 35, 2, rec, 6.42, 720.0) == \
        "[37/98 | ok 35 | failed 2] g_1 ok 41.2s in 7.1k out 5.3k $0.18 | total $6.42 | ~12 min left"
    assert format_progress(1, 2, 1, 0, rec, 0.18, None).endswith("| ~? left")

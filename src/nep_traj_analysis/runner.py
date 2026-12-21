"""Concurrent calls with append-only records, resume, a cost cap, a stop at the first refusal and progress
(design 6.9 and 6.13).

The main thread is the only writer: worker threads make calls, and the main
thread appends each finished record to responses.jsonl. Records are keyed by
group_id and attempt_index, never by arrival order.

Statuses ok, invalid_output, max_tokens and refusal are final and never
redone. api_error is retried in a later attempt while attempt_index < max_attempts.
"""
import logging
import os
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

from nep_eval.store import append_records, read_jsonl

FINAL_STATUSES = frozenset({"ok", "invalid_output", "max_tokens", "refusal"})


@dataclass(frozen=True)
class WorkItem:
    """One trajectory to call; params are the request parameters plus "_file_key"."""

    group_id: str
    params: dict


def latest_by_group(records: list[dict]) -> dict[str, dict]:
    """Returns the record with the highest attempt_index for each group."""
    latest: dict[str, dict] = {}
    for rec in records:
        current = latest.get(rec["group_id"])
        if current is None or rec["attempt_index"] >= current["attempt_index"]:
            latest[rec["group_id"]] = rec
    return latest


def plan_attempts(items: list[WorkItem], previous: list[dict], max_attempts: int) -> list[tuple[WorkItem, int]]:
    """Decides which groups to call in this session, and with which attempt index.

    A group with no record gets attempt 0. A group whose latest status is
    api_error gets the next attempt while attempts remain. Every other group
    is skipped: malformed answers are recorded, never resampled.
    """
    latest = latest_by_group(previous)
    plan = []
    for work in items:
        rec = latest.get(work.group_id)
        if rec is None:
            plan.append((work, 0))
        elif rec["status"] == "api_error" and rec["attempt_index"] + 1 < max_attempts:
            plan.append((work, rec["attempt_index"] + 1))
    return plan


def format_progress(done: int, total: int, n_ok: int, n_failed: int, record: dict, total_cost: float,
                    eta_s: float | None) -> str:
    """Formats one progress line, for example:

    [37/98 | ok 35 | failed 2] g_3fa1c09e2b7d4410 ok 41.2s in 7.1k out 5.3k $0.18 | total $6.42 | ~12 min left

    The time left is an estimate: remaining calls divided by the observed completion rate.
    """
    usage = record.get("usage") or {}
    tokens_in = (usage.get("input_tokens") or 0) / 1000
    tokens_out = (usage.get("output_tokens") or 0) / 1000
    left = "~?" if eta_s is None else f"~{round(eta_s / 60)} min"
    return (f"[{done}/{total} | ok {n_ok} | failed {n_failed}] {record['file_key']} {record['status']} "
            f"{record['latency_s']:.1f}s in {tokens_in:.1f}k out {tokens_out:.1f}k ${record['cost_usd']:.2f} "
            f"| total ${total_cost:.2f} | {left} left")


def _read_previous(path: Path, log: logging.Logger) -> list[dict]:
    """Reads earlier records and cuts an incomplete last line left by a killed write.

    read_jsonl already ignores such a line. It must also be removed from the
    file, or the next append would be glued to it and corrupt the file.
    """
    if not path.exists():
        return []
    records, truncated = read_jsonl(path)
    if truncated:
        data = path.read_bytes()
        keep = data.rfind(b"\n") + 1
        with path.open("r+b") as handle:
            handle.truncate(keep)
        log.warning(f"{path.name}: removed an incomplete last line ({len(data) - keep} bytes); that call will be redone")
    return records


def run_calls(items: list[WorkItem], call_fn: Callable[[WorkItem], dict], responses_path: Path, concurrency: int,
              max_attempts: int, max_cost_usd: float, progress_interval_s: float, session_id: str,
              log: logging.Logger) -> dict:
    """Runs the planned calls on a thread pool and appends every finished record.

    - At most `concurrency` calls are in flight; new work is submitted lazily.
    - The running cost includes earlier sessions; once it reaches max_cost_usd,
      no new call starts, and calls in flight finish and are saved.
    - After the first refusal, no new call starts either; calls in flight
      finish and are saved. A refusal usually comes from the prompt rather
      than the input, so the other calls would most likely be refused too,
      and the API bills some refusal categories and can suspend access to
      the model after repeated ones.
    - The first Ctrl+C stops new submissions and saves the calls in flight,
      which are already paid for. A second Ctrl+C ends the process at once
      with exit code 130; the calls still in flight are lost and are retried
      on the next run.
    - An exception from call_fn (a fatal API error) stops new submissions;
      the calls in flight are saved, and then the first such exception is
      re-raised. Python would wait for those calls at exit anyway, so
      saving them costs no extra time.

    Args:
        items: One work item per sampled group.
        call_fn: Makes one call and returns its record.
        responses_path: The append-only JSONL file.
        concurrency: Maximum calls in flight.
        max_attempts: Attempts per group for api_error.
        max_cost_usd: The spending cap, including earlier sessions.
        progress_interval_s: Seconds between heartbeat lines while nothing finishes.
        session_id: Written into every record of this session.
        log: Where progress lines go.

    Returns:
        This session's call count and cost, and what stopped it early
        ("cost_cap", "refusal", "interrupt" or None).
    """
    previous = _read_previous(responses_path, log)
    plan = plan_attempts(items, previous, max_attempts)
    total_cost = sum(r.get("cost_usd") or 0.0 for r in previous)
    log.info(f"annotate: {len(plan)} calls to make, {len(items) - len(plan)} groups already done, "
             f"cost so far ${total_cost:.2f}")
    pending = deque(plan)
    in_flight: dict[Future, tuple[WorkItem, int, float]] = {}
    state = {"done": 0, "ok": 0, "cost": 0.0, "total": total_cost, "refused": False}
    fatal: list[BaseException] = []  # the first exception from call_fn, re-raised after the drain
    started = time.monotonic()

    def save(future: Future) -> None:
        """Appends one finished call; a fatal error from the call is kept and stops new submissions."""
        work, attempt, _ = in_flight.pop(future)
        try:
            result = future.result()
        except Exception as exc:
            if not fatal:
                log.error(f"fatal error for {work.params.get('_file_key')}: {exc!r}; no new calls; "
                          f"saving {len(in_flight)} calls in flight")
            fatal.append(exc)
            return
        rec = {"group_id": work.group_id, "attempt_index": attempt, "session_id": session_id,
               "file_key": work.params.get("_file_key"), **result}
        append_records(responses_path, [rec])
        state["done"] += 1
        state["ok"] += rec["status"] == "ok"
        state["refused"] = state["refused"] or rec["status"] == "refusal"
        state["cost"] += rec.get("cost_usd") or 0.0
        state["total"] += rec.get("cost_usd") or 0.0
        # Time left = remaining calls / observed completion rate = remaining * elapsed / done.
        # (The clock can read 0 s elapsed on Windows, so the rate itself is never computed.)
        remaining = len(pending) + len(in_flight)
        eta_s = remaining * (time.monotonic() - started) / state["done"]
        log.info(format_progress(state["done"], len(plan), state["ok"], state["done"] - state["ok"], rec,
                                 state["total"], eta_s))

    def wait_and_save() -> None:
        """Waits for at least one call, or prints a heartbeat after progress_interval_s."""
        finished, _ = wait(in_flight, timeout=progress_interval_s, return_when=FIRST_COMPLETED)
        if not finished:
            longest = max(time.monotonic() - t for _, _, t in in_flight.values())
            log.info(f"waiting: {len(in_flight)} in flight, longest {longest:.0f} s")
        for future in finished:
            save(future)

    stopped_by = None
    executor = ThreadPoolExecutor(max_workers=concurrency)
    try:
        try:
            while in_flight or (pending and stopped_by is None and not fatal):
                while pending and len(in_flight) < concurrency and stopped_by is None and not fatal:
                    if state["total"] >= max_cost_usd:
                        stopped_by = "cost_cap"
                        log.warning(f"cost cap ${max_cost_usd:.2f} reached: no new calls; {len(pending)} not started")
                        break
                    if state["refused"]:
                        stopped_by = "refusal"
                        log.warning(f"a call was refused: no new calls; {len(pending)} not started")
                        break
                    work, attempt = pending.popleft()
                    in_flight[executor.submit(call_fn, work)] = (work, attempt, time.monotonic())
                if in_flight:
                    wait_and_save()
        except KeyboardInterrupt:
            stopped_by = "interrupt"
            log.warning(f"interrupted: no new calls; saving {len(in_flight)} calls in flight "
                        "(press Ctrl+C again to exit now and lose them)")
            try:
                while in_flight:
                    wait_and_save()
            except KeyboardInterrupt:
                log.warning(f"second Ctrl+C: exiting now; {len(in_flight)} calls in flight are lost "
                            "and will be retried on the next run")
                for handler in log.handlers:
                    handler.flush()
                # A normal exit would join the worker threads and wait for every call in flight.
                os._exit(130)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    if fatal:
        raise fatal[0]
    return {"calls": state["done"], "cost_usd": state["cost"], "stopped_by": stopped_by}

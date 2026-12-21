"""Log lines, progress counts and the parent's wait loop for worker processes (spec 7.7, design 6.5.2)."""

import multiprocessing.connection
import time
from datetime import datetime, timezone
from multiprocessing.process import BaseProcess
from pathlib import Path

from tqdm import tqdm

from nep_eval.anchors import ScheduledItem
from nep_eval.inference.session import RunLockedError, refresh_lock
from nep_eval.inference.work import remaining_work
from nep_eval.store import read_observations


def append_line(path: Path, line: str) -> None:
    """Appends one line of text to a log file."""
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def progress_counts(run_dir: Path, schedule: list[ScheduledItem], max_attempts: int) -> dict[str, int]:
    """Counts scheduled keys by state, over every session of the run.

    Each count is over (example_id, candidate_index) keys, not records. A key
    counts as failed only if it has failed records and no completed record,
    so a failed key that may still be retried is counted in both failed and
    remaining. A truncated tail from a write in progress is ignored.

    Args:
        run_dir: The run folder.
        schedule: The full schedule.
        max_attempts: Maximum number of attempts per key, for remaining.

    Returns:
        A dict with the keys scheduled, completed, failed, skipped and remaining.
    """
    records, _ = read_observations(run_dir / "observations")
    completed = {(r["example_id"], r["candidate_index"]) for r in records if r["status"] == "completed"}
    skipped = {(r["example_id"], r["candidate_index"]) for r in records if r["status"] == "skipped"}
    failed = {(r["example_id"], r["candidate_index"]) for r in records if r["status"] == "failed"} - completed
    return {
        "scheduled": len(schedule),
        "completed": len(completed),
        "failed": len(failed),
        "skipped": len(skipped),
        "remaining": len(remaining_work(schedule, records, max_attempts)),
    }


def progress_line(run_id: str, session_id: str, counts: dict[str, int], elapsed_s: float) -> str:
    """Builds one progress line from progress_counts, for logs/progress.log.

    No rate is shown: the counts cover every session of the run, so dividing
    them by this session's elapsed time would overstate the rate on resume.
    """
    return (f"[progress] run={run_id} session={session_id} elapsed={elapsed_s:.1f}s "
            f"scheduled={counts['scheduled']} completed={counts['completed']} failed={counts['failed']} "
            f"skipped={counts['skipped']} remaining={counts['remaining']}")


def wait_for_workers(
    processes: list[BaseProcess],
    run_dir: Path,
    run_id: str,
    session_id: str,
    schedule: list[ScheduledItem],
    max_attempts: int,
    interval_s: float,
    bar: tqdm,
) -> None:
    """Waits for the worker processes, updating progress and the LOCK heartbeat (design 6.2, 6.5.2).

    Every interval_s, and once more after the last worker exits, this sets
    bar.n to completed + failed + skipped, refreshes the bar, refreshes LOCK
    with refresh_lock and appends a progress line to logs/progress.log. Only
    this parent process writes LOCK; the workers never touch it.

    Args:
        processes: The started worker processes; processes[w] runs worker w.
        run_dir: The run folder.
        run_id: The run ID, for the progress line.
        session_id: This session's ID, for LOCK and the progress line.
        schedule: The full schedule.
        max_attempts: Maximum number of attempts per key.
        interval_s: Seconds between updates.
        bar: A tqdm bar whose total is the number of scheduled keys.

    Raises:
        RunLockedError: If LOCK names another session. Every worker is
            stopped first.
        RuntimeError: After every worker has exited, naming each worker
            whose exit code is not 0.
    """
    start = time.perf_counter()
    while True:
        running = [p for p in processes if p.is_alive()]
        counts = progress_counts(run_dir, schedule, max_attempts)
        bar.n = counts["completed"] + counts["failed"] + counts["skipped"]
        bar.refresh()
        try:
            refresh_lock(run_dir, session_id, datetime.now(timezone.utc))
        except RunLockedError:
            # Another session took over the run. Raising alone would leave the workers
            # generating the same keys as that session, so they are stopped first.
            for process in processes:
                process.terminate()
            for process in processes:
                process.join()
            raise
        append_line(run_dir / "logs" / "progress.log",
                    progress_line(run_id, session_id, counts, time.perf_counter() - start))
        if not running:
            break
        # Returns when a running worker exits or after interval_s, whichever comes first.
        multiprocessing.connection.wait([p.sentinel for p in running], timeout=interval_s)

    for process in processes:
        process.join()
    bad = [f"worker {w} exitcode={p.exitcode}" for w, p in enumerate(processes) if p.exitcode != 0]
    if bad:
        raise RuntimeError(f"inference workers failed: {bad}")

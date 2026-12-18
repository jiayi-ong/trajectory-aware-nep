"""Run IDs, sessions, the run lock and chunked observation files (design 6.2).

Many people run inference on Colab and write to one shared Google Drive. Drive
has no atomic lock and re-uploads a whole file on append. So every start or
restart of inference is a "session" with a random ID, observation files are per
session, per worker and chunked, and a soft LOCK file catches two people
resuming the same run.
"""

import json
import re
import socket
from datetime import datetime
from pathlib import Path

_NAME_PART = re.compile(r"[A-Za-z0-9._-]+")


class RunLockedError(RuntimeError):
    """Raised when another live session holds the run's LOCK file."""


def new_run_id(now_utc: datetime, operator: str, condition_id: str) -> str:
    """Builds a run ID: `<UTC %Y%m%d-%H%M%S>_<operator>_<condition_id>`.

    The time has seconds, so two runs started in different seconds never share an ID.

    Raises:
        ValueError: If operator or condition_id is empty or has a character
            outside [A-Za-z0-9._-].
    """
    for field, value in (("operator", operator), ("condition_id", condition_id)):
        if _NAME_PART.fullmatch(value) is None:
            raise ValueError(f"{field} {value!r} must be non-empty and use only A-Z a-z 0-9 . _ -")
    return f"{now_utc.strftime('%Y%m%d-%H%M%S')}_{operator}_{condition_id}"


def new_session_id(now_utc: datetime, random_hex: str) -> str:
    """Builds a session ID: `<UTC %Y%m%dT%H%M%S>-<4 lowercase hex>`.

    Args:
        now_utc: The start time of the session.
        random_hex: Four lowercase hex characters. The caller passes
            `secrets.token_hex(2)`, so this function stays deterministic.
    """
    assert re.fullmatch(r"[0-9a-f]{4}", random_hex), f"random_hex must be 4 lowercase hex, got {random_hex!r}"
    return f"{now_utc.strftime('%Y%m%dT%H%M%S')}-{random_hex}"


def observation_path(run_dir: Path, session_id: str, worker_id: int, chunk: int) -> Path:
    """Returns `observations/<session_id>-w<worker:02d>-c<chunk:04d>.jsonl` in run_dir."""
    return run_dir / "observations" / f"{session_id}-w{worker_id:02d}-c{chunk:04d}.jsonl"


def chunk_index(n_written: int, chunk_records: int) -> int:
    """Returns the chunk file for the next batch: n_written // chunk_records.

    A whole batch goes to the file chosen by the count before the batch, so a
    file may exceed chunk_records by less than one batch.
    """
    return n_written // chunk_records


def write_lock(run_dir: Path, session_id: str, now_utc: datetime) -> None:
    """Writes (or refreshes) the LOCK file with this session, a heartbeat and the host."""
    lock = {
        "session_id": session_id,
        "heartbeat_utc": now_utc.isoformat(),
        "host": socket.gethostname(),
    }
    (run_dir / "LOCK").write_text(json.dumps(lock), encoding="utf-8")


def refresh_lock(run_dir: Path, session_id: str, now_utc: datetime) -> None:
    """Writes a new heartbeat to LOCK, after checking that this session still holds it.

    Another session takes the lock when this session's heartbeat looks stale,
    for example while a slow model load runs. Every heartbeat checks for that,
    so the two sessions do not go on generating the same keys. A missing LOCK
    is written again.

    Args:
        run_dir: The run folder.
        session_id: This session's ID.
        now_utc: The heartbeat time.

    Raises:
        RunLockedError: If LOCK names another session. LOCK is left unchanged.
    """
    lock_path = run_dir / "LOCK"
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock["session_id"] != session_id:
            raise RunLockedError(
                f"{lock_path} now names session {lock['session_id']} on host {lock['host']}, not this session "
                f"{session_id}: another session took over the run, so this session must stop. Make sure only one "
                f"session works on the run before you resume it."
            )
    write_lock(run_dir, session_id, now_utc)


def check_lock(run_dir: Path, session_id: str, now_utc: datetime, timeout_min: float) -> None:
    """Refuses to start when another session holds a fresh LOCK.

    The lock is soft: Drive cannot make this check atomic, so it only catches
    the common case of two people resuming the same run.

    Raises:
        RunLockedError: If LOCK names another session whose heartbeat is less
            than timeout_min minutes old.
    """
    lock_path = run_dir / "LOCK"
    if not lock_path.exists():
        return
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock["session_id"] == session_id:
        return
    age_min = (now_utc - datetime.fromisoformat(lock["heartbeat_utc"])).total_seconds() / 60
    if age_min < timeout_min:
        raise RunLockedError(
            f"Run is locked by session {lock['session_id']} on host {lock['host']}; "
            f"its last heartbeat was {age_min:.1f} minutes ago (timeout {timeout_min} minutes). "
            f"Either wait for it to finish, or delete the file {lock_path} if that session is dead."
        )


def release_lock(run_dir: Path, session_id: str) -> None:
    """Deletes LOCK only if this session owns it."""
    lock_path = run_dir / "LOCK"
    if not lock_path.exists():
        return
    if json.loads(lock_path.read_text(encoding="utf-8"))["session_id"] == session_id:
        lock_path.unlink()

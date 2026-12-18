"""Work accounting: which scheduled keys still need an attempt, and sharding (spec 7.6)."""

from pathlib import Path

from nep_eval.anchors import ScheduledItem
from nep_eval.store import IntegrityError, read_jsonl

Key = tuple[str, int]


WorkItem = tuple[str, int, int]  # (example_id, candidate_index, attempt_index)


def remaining_work(
    schedule: list[ScheduledItem], records: list[dict], max_attempts: int
) -> list[WorkItem]:
    """Lists the scheduled keys that still need a generation attempt (spec 7.6 step 3).

    A key is finished when it has a completed or skipped record, or when it has
    max_attempts failed records. The next attempt index of an open key is its
    number of failed records.

    Args:
        schedule: The full schedule.
        records: All observation records of the run.
        max_attempts: Maximum number of attempts per key.

    Returns:
        (example_id, candidate_index, next_attempt_index) in schedule order.

    Raises:
        IntegrityError: On a record whose key is not scheduled, an unknown
            status, or two completed records for one key.
    """
    counts: dict[Key, dict[str, int]] = {
        (s.example_id, s.candidate_index): {"completed": 0, "failed": 0, "skipped": 0} for s in schedule
    }
    for record in records:
        key = (record["example_id"], record["candidate_index"])
        if key not in counts:
            raise IntegrityError(f"observation for unscheduled key {key}")
        if record["status"] not in counts[key]:
            raise IntegrityError(f"unknown status {record['status']!r} for key {key}")
        counts[key][record["status"]] += 1
        if counts[key]["completed"] > 1:
            raise IntegrityError(f"two completed records for key {key}")

    work: list[WorkItem] = []
    for key, c in counts.items():  # dicts keep insertion order, which is schedule order
        if c["completed"] == 0 and c["skipped"] == 0 and c["failed"] < max_attempts:
            work.append((key[0], key[1], c["failed"]))
    return work


def shard(items: list, n_workers: int) -> list[list]:
    """Splits items round-robin: item i goes to shard i mod n_workers."""
    return [items[w::n_workers] for w in range(n_workers)]


def duplicate_completions(obs_dir: Path) -> list[tuple[Key, list[str]]]:
    """Finds keys that have more than one completed record across the files in obs_dir.

    Two sessions can both finish the same key when the soft run lock fails.
    Scoring must stop on this, and the file names tell the operator which file
    to remove (design 6.2).

    Args:
        obs_dir: Folder of `*.jsonl` observation files.

    Returns:
        One (key, file names) pair per duplicated key. The names are sorted and
        hold one entry per completed record, so a key completed twice in one
        file shows that file twice.
    """
    files_by_key: dict[Key, list[str]] = {}
    for path in sorted(obs_dir.glob("*.jsonl")):
        records, _ = read_jsonl(path)
        for record in records:
            if record["status"] == "completed":
                key = (record["example_id"], record["candidate_index"])
                files_by_key.setdefault(key, []).append(path.name)
    return [(key, sorted(names)) for key, names in files_by_key.items() if len(names) > 1]

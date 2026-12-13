"""Resolving each scheduled key to one generation status (spec 8.1 step 2)."""

from nep_eval.anchors import ScheduledItem
from nep_eval.inference.work import Key, remaining_work


def resolve_items(schedule: list[ScheduledItem], records: list[dict]) -> dict[Key, dict]:
    """Resolves each scheduled key to exactly one generation status (spec 8.1 step 2).

    The precedence is completed, then skipped, then failed, then missing.

    Args:
        schedule: The full schedule of the run.
        records: All observation records of the run.

    Returns:
        A dict keyed by (example_id, candidate_index). Each value holds
        generation_status, attempts (the number of records for the key),
        failure_reason (the exception type of the last failed record for
        failed keys, the record's skip_reason for skipped keys, else None), record (the completed or skipped record, or None)
        and last_failed_record (the last failed record for failed keys, else None).

    Raises:
        IntegrityError: On a record for an unscheduled key, an unknown status,
            or two completed records for one key.
    """
    # remaining_work applies the resume integrity checks. Its work list is not
    # needed here, so max_attempts has no effect on the result.
    remaining_work(schedule, records, max_attempts=1)

    by_key: dict[Key, list[dict]] = {(s.example_id, s.candidate_index): [] for s in schedule}
    for record in records:
        by_key[(record["example_id"], record["candidate_index"])].append(record)

    resolved: dict[Key, dict] = {}
    for key, key_records in by_key.items():
        completed = [r for r in key_records if r["status"] == "completed"]
        skipped = [r for r in key_records if r["status"] == "skipped"]
        failed = [r for r in key_records if r["status"] == "failed"]
        failure_reason = None
        last_failed_record = None
        if completed:
            status, record = "completed", completed[0]
        elif skipped:
            status, record = "skipped", skipped[-1]
            failure_reason = record["skip_reason"]
        elif failed:
            status, record = "failed", None
            last_failed_record = failed[-1]
            # The type only: failure_reason goes into the code-free examples.parquet, and an
            # exception message can quote input text (design 6.4). The full message stays in
            # the observation record under runs/.
            failure_reason = last_failed_record["error"]["type"]
        else:
            status, record = "missing", None
        resolved[key] = {"generation_status": status, "attempts": len(key_records),
                         "failure_reason": failure_reason, "record": record,
                         "last_failed_record": last_failed_record}
    return resolved

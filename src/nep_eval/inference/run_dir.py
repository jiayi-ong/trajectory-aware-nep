"""Run folder steps: fingerprint, create, verify, start a session, load (spec 7.6, design 6.2).

Each function is one visible step that a notebook cell calls, so no single
call prepares a whole run out of sight.
"""

import dataclasses
import json
import shutil
import socket
from datetime import datetime, timezone
from pathlib import Path

from nep_eval.anchors import ScheduledItem
from nep_eval.config import InferenceConfig, load_config, save_config
from nep_eval.data import file_sha256
from nep_eval.inference.fingerprint import compute_fingerprint, fingerprint_inputs
from nep_eval.provenance import REPO_DIR, collect_provenance
from nep_eval.store import IntegrityError, append_records, read_jsonl


def fingerprint_for(config: InferenceConfig, schedule: list[ScheduledItem]) -> tuple[str, dict]:
    """Computes the run fingerprint and its inputs (spec 7.6).

    It does not check the config. The caller runs check_config first, so an
    invalid config is refused before the run folder is created.

    Args:
        config: The inference config.
        schedule: The schedule to run, in build_schedule order. With an example
            list, this is the filtered schedule.

    Returns:
        (fingerprint, inputs): the SHA-256 hex string and the dict it hashes.
    """
    dataset_sha = file_sha256(Path(config.dataset_path))
    manifest_sha = file_sha256(Path(config.manifest_path))
    dummy_sha = None
    if config.model.backend == "dummy":
        assert config.model.dummy_outputs_path is not None, "the dummy backend needs model.dummy_outputs_path"
        dummy_sha = file_sha256(Path(config.model.dummy_outputs_path))
    example_ids_sha = None
    if config.example_ids_path is not None:
        example_ids_sha = file_sha256(Path(config.example_ids_path))
    inputs = fingerprint_inputs(config, dataset_sha, manifest_sha, schedule, dummy_sha, example_ids_sha)
    fingerprint = compute_fingerprint(config, dataset_sha, manifest_sha, schedule, dummy_sha, example_ids_sha)
    return fingerprint, inputs


def create_run_dir(
    run_dir: Path,
    run_id: str,
    config: InferenceConfig,
    fingerprint: str,
    inputs: dict,
    schedule: list[ScheduledItem],
    metadata: dict,
) -> None:
    """Creates a new run folder with its config, manifest copy, metadata and schedule (design 6.2).

    Writes run_config.yaml, manifest.yaml (a byte copy of the dataset
    manifest), run_metadata.json, schedule.jsonl and an empty sessions.jsonl,
    and creates the observations/, workers/ and logs/ folders.

    Args:
        run_dir: The run folder to create. It must not exist.
        run_id: The run ID, saved in run_metadata.json.
        config: The inference config, saved as run_config.yaml.
        fingerprint: The fingerprint from fingerprint_for.
        inputs: The fingerprint inputs from fingerprint_for.
        schedule: The schedule to run, saved as schedule.jsonl. With an example
            list, this is the filtered schedule.
        metadata: Extra run_metadata.json fields, such as the operator and
            the creation time. They must not use the keys run_id,
            fingerprint or inputs.

    Raises:
        FileExistsError: If run_dir already exists. A run folder is never overwritten.
    """
    if run_dir.exists():
        raise FileExistsError(f"run folder {run_dir} already exists; it is never overwritten. "
                              "To resume it, use verify_run_dir instead.")
    clashing = sorted(set(metadata) & {"run_id", "fingerprint", "inputs"})
    assert not clashing, f"metadata must not override {clashing}"

    run_dir.mkdir(parents=True)
    for sub in ("observations", "workers", "logs"):
        (run_dir / sub).mkdir()
    save_config(config, run_dir / "run_config.yaml")
    # A copy keeps the dataset description with the run, next to its sha in the fingerprint inputs.
    shutil.copyfile(Path(config.manifest_path), run_dir / "manifest.yaml")
    run_metadata = {"run_id": run_id, "fingerprint": fingerprint, "inputs": inputs, **metadata}
    (run_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    append_records(run_dir / "schedule.jsonl", [dataclasses.asdict(s) for s in schedule])
    (run_dir / "sessions.jsonl").touch()


def verify_run_dir(run_dir: Path, fingerprint: str, inputs: dict, schedule: list[ScheduledItem]) -> None:
    """Checks that an existing run was made from the same inputs and schedule (spec 7.6).

    Args:
        run_dir: The existing run folder.
        fingerprint: The fingerprint from fingerprint_for, for the current config.
        inputs: The fingerprint inputs from fingerprint_for.
        schedule: The schedule to run, rebuilt from the current config. With an
            example list, this is the filtered schedule.

    Raises:
        IntegrityError: On a fingerprint mismatch (the message names the
            changed input keys), or if the saved schedule differs.
    """
    saved = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    if saved["fingerprint"] != fingerprint:
        changed = sorted(k for k in inputs if saved["inputs"].get(k) != inputs[k])
        raise IntegrityError(f"fingerprint mismatch: changed inputs {changed}")
    saved_schedule, _ = read_jsonl(run_dir / "schedule.jsonl")
    if saved_schedule != [dataclasses.asdict(s) for s in schedule]:
        raise IntegrityError("fingerprint mismatch: saved schedule.jsonl differs from the recomputed schedule")


def start_session(
    run_dir: Path,
    session_id: str,
    config: InferenceConfig,
    n_items: int,
    truncated_files: list[str],
    environment: dict,
) -> None:
    """Appends one line for a new session to sessions.jsonl (design 6.2).

    The line records every runtime field (design 6.5.1). These fields are not
    fingerprinted and may change on resume, while run_config.yaml keeps only
    the values the run was created with.

    Args:
        run_dir: The run folder.
        session_id: The new session's ID, from new_session_id.
        config: The inference config of this session.
        n_items: The number of remaining work items at the session start.
        truncated_files: Observation files whose truncated last line is ignored.
        environment: The result of describe_environment().
    """
    session = {
        "session_id": session_id,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "batch_size": config.batch_size,
        "devices": config.devices,
        "max_attempts": config.max_attempts,
        "expected_exceptions": config.expected_exceptions,
        "progress_interval_s": config.progress_interval_s,
        "chunk_records": config.chunk_records,
        "lock_timeout_min": config.lock_timeout_min,
        "n_items": n_items,
        "truncated_files": truncated_files,
        "environment": environment,
        **collect_provenance(REPO_DIR),
    }
    append_records(run_dir / "sessions.jsonl", [session])


def load_run(run_dir: Path) -> tuple[InferenceConfig, dict, list[ScheduledItem]]:
    """Reads a run's saved config, metadata and schedule.

    Args:
        run_dir: The run folder.

    Returns:
        (config, run_metadata, schedule).

    Raises:
        IntegrityError: If schedule.jsonl has a truncated last line. It is
            written once, so a cut line is damage, and a lost row would
            silently shrink the denominator of every rate.
    """
    config = load_config(run_dir / "run_config.yaml", InferenceConfig)
    run_metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    rows, truncated = read_jsonl(run_dir / "schedule.jsonl")
    if truncated:
        raise IntegrityError(f"{run_dir / 'schedule.jsonl'}: truncated last line")
    return config, run_metadata, [ScheduledItem(**row) for row in rows]

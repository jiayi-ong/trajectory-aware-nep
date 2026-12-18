"""File helpers for run folders: JSON files, checkpoint markers, verified copies, RNG state.

Ported from entropy-guided-grpo `src/integration/artifacts.py` and the `rng_state` and
`restore_rng` functions of `src/rl_pipeline/trainer.py`. This module must not import
torch at module level.
"""

import hashlib
import json
import os
import random
import shutil
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def json_default(value: object) -> object:
    """Converts dataclasses and paths to JSON values and rejects anything else.

    Ported from entropy-guided-grpo `integration/artifacts.py`.
    """
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot write {type(value).__name__} to JSON.")


def fingerprint(value: object) -> str:
    """Returns the SHA-256 of the value written as stable (sorted-key) JSON.

    Ported from entropy-guided-grpo `integration/artifacts.py`.
    """
    data = json.dumps(value, default=json_default, sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def write_json(path: Path, value: object) -> None:
    """Writes one whole JSON file through a `.tmp` file, so readers never see half a file.

    Ported from entropy-guided-grpo `integration/artifacts.py`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, default=json_default, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def append_json(path: Path, value: object) -> None:
    """Appends one JSON line to a file and flushes it.

    Ported from entropy-guided-grpo `integration/artifacts.py`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, default=json_default, allow_nan=False) + "\n")
        stream.flush()


def load_json(path: Path) -> Any:
    """Reads a JSON file. Ported from entropy-guided-grpo `integration/artifacts.py`."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_decision(path: Path, table_sha256: str) -> Any:
    """Reads a decision file of 02_train and checks it was made on this example table.

    `smoke.json` and `budget.json` record the `table_sha256` they were measured on. A
    file left by another table, such as the GPU test run on the pilot export, would
    otherwise set this table's budget.

    Raises:
        ValueError: If the recorded table differs from `table_sha256`.
    """
    decision = load_json(path)
    if decision.get("table_sha256") != table_sha256:
        raise ValueError(
            f"{path} was made on the example table {decision.get('table_sha256')}, not on the current table "
            f"{table_sha256}. It belongs to another table (for example the GPU test run on the pilot export) "
            "and must be deleted, together with the runs made on that table, before this notebook runs again."
        )
    return decision


def file_hash(path: Path) -> str:
    """Returns the SHA-256 of a file, read in chunks.

    Ported from entropy-guided-grpo `integration/artifacts.py`.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mark_checkpoint(path: Path) -> None:
    """Writes `complete.json` (a checksum for every file) into a checkpoint folder.

    Call this last, after every other file is written.
    Ported from entropy-guided-grpo `integration/artifacts.py`.
    """
    files = {
        str(item.relative_to(path)): file_hash(item)
        for item in path.rglob("*")
        if item.is_file() and item.name != "complete.json" and not item.name.endswith(".tmp")
    }
    write_json(path / "complete.json", files)


def is_complete_checkpoint(path: Path) -> bool:
    """Checks that `complete.json` exists and every listed file matches its checksum.

    Ported from entropy-guided-grpo `integration/artifacts.py`.
    """
    marker = path / "complete.json"
    if not marker.exists():
        return False
    try:
        expected = json.loads(marker.read_text(encoding="utf-8"))
        return bool(expected) and all(
            (path / name).is_file() and file_hash(path / name) == digest
            for name, digest in expected.items()
        )
    except (ValueError, OSError):
        return False


def checkpoint_step(path: Path) -> int:
    """Returns the integer step in a `checkpoint-<step>` folder name."""
    return int(path.name.rsplit("-", 1)[1])


def sorted_checkpoints(root: Path) -> list[Path]:
    """Lists `checkpoint-*` folders, oldest first.

    The sort is by integer step. As text, `checkpoint-10` would come before `checkpoint-9`.
    """
    return sorted(root.glob("checkpoint-*"), key=checkpoint_step)


def latest_checkpoint(root: Path) -> Path | None:
    """Returns the newest checkpoint that passes the checksum check, or None.

    Ported from entropy-guided-grpo `integration/artifacts.py`. Sorts by integer step.
    """
    for path in reversed(sorted_checkpoints(root)):
        if is_complete_checkpoint(path):
            return path
    return None


def copy_run(source: Path, destination: Path) -> None:
    """Copies a run folder to the storage root with verified, replace-on-success copies.

    This is the backup branch of `publish_run` in entropy-guided-grpo
    `integration/artifacts.py`. Changes from the original: the Hub branch is gone, and
    after copying, checkpoint folders that are absent from the source and older than its
    newest complete checkpoint are deleted from the destination (nothing is deleted if the
    source has no complete checkpoint). The source keeps only 2 checkpoints, so storage keeps the same 2.

    Guards: the destination must be outside the source; checkpoints without
    `complete.json` are skipped; each file is copied to a `.tmp` file, checked against the
    source hash, then renamed; `complete.json` files are copied last.

    Args:
        source: Local run folder.
        destination: Run folder on storage.

    Raises:
        ValueError: If the destination is inside the source.
        OSError: If a copied file does not match its source hash.
    """
    source = source.resolve()
    destination = destination.resolve()
    if destination == source or destination.is_relative_to(source):
        raise ValueError("The destination must be outside the source run directory.")
    destination.mkdir(parents=True, exist_ok=True)
    for item in sorted(source.rglob("*"), key=lambda p: p.name == "complete.json"):
        if not item.is_file() or item.name.endswith(".tmp"):
            continue
        relative = item.relative_to(source)
        if (
            relative.parts[0].startswith("checkpoint-")
            and not (source / relative.parts[0] / "complete.json").exists()
        ):
            continue
        target = destination / relative
        if target.exists() and file_hash(item) == file_hash(target):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        shutil.copyfile(item, temporary)
        if file_hash(temporary) != file_hash(item):
            raise OSError(f"Copy verification failed for {relative}.")
        temporary.replace(target)
    # Prune only after every file is safely copied, so a failed copy never loses a checkpoint.
    # Only checkpoints older than the source's newest complete one are pruned. A fresh or
    # empty source (for example after a restart) therefore never wipes storage.
    newest = latest_checkpoint(source)
    if newest is not None:
        for old in destination.glob("checkpoint-*"):
            if not (source / old.name).exists() and checkpoint_step(old) < checkpoint_step(newest):
                shutil.rmtree(old)


def rng_state() -> dict[str, Any]:
    """Captures the Python, numpy, torch and CUDA random states.

    Ported from entropy-guided-grpo `rl_pipeline/trainer.py`.
    """
    import numpy as np
    import torch

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state: dict[str, Any]) -> None:
    """Restores the random states captured by `rng_state`.

    Ported from entropy-guided-grpo `rl_pipeline/trainer.py`.
    """
    import numpy as np
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])

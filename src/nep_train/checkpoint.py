"""Checkpoints, run identity, environment segments and log truncation (spec 7).

Torch is imported inside the functions that need it, so the identity functions work
without it.
"""

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from nep_train.artifacts import (
    checkpoint_step,
    fingerprint,
    is_complete_checkpoint,
    load_json,
    mark_checkpoint,
    restore_rng,
    rng_state,
    sorted_checkpoints,
    write_json,
)
from nep_train.config import FamilyConfig

KEEP_CHECKPOINTS = 2

# Fields of the family config that define the experiment. Left out on purpose: budget
# (so a search winner can continue as the main run with a larger budget), microbatch
# (the loss does not depend on it), device, run_id and budget_examples.
IDENTITY_FIELDS = (
    "model_id",
    "revision",
    "tokenizer_id",
    "tokenizer_revision",
    "precision",
    "label_window_k",
    "effective_batch",
    "lora",
    "optimizer",
    "validation_anchors",
    "validation_seed",
    "validation_interval_examples",
)


class RunIdentityError(Exception):
    """Raised when a run folder was made by a different configuration."""


@dataclass
class TrainState:
    step: int
    examples_seen: int
    skipped_steps: int
    elapsed_seconds: float
    budget_examples: int


def save_checkpoint(run_dir: Path, model: Any, optimizer: Any, scaler: Any, state: TrainState) -> Path:
    """Writes `checkpoint-<step>/`, marks it complete, then prunes older ones.

    Pruning keeps the newest 2 complete checkpoints (never the one just written) and
    deletes incomplete folders older than the newest complete one, because those are
    interrupted saves.

    Args:
        run_dir: The local run folder.
        model: The PEFT model.
        optimizer: The optimizer.
        scaler: The gradient scaler. A disabled one has an empty state dict, which is fine.
        state: Counters to store in `state.json`.

    Returns:
        The checkpoint folder.
    """
    import torch

    path = run_dir / f"checkpoint-{state.step}"
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path / "adapter")
    torch.save(optimizer.state_dict(), path / "optimizer.pt")
    torch.save(scaler.state_dict(), path / "scaler.pt")
    torch.save(rng_state(), path / "rng.pt")
    write_json(path / "state.json", asdict(state))
    mark_checkpoint(path)  # last: its presence means every file above is written

    complete = [p for p in sorted_checkpoints(run_dir) if is_complete_checkpoint(p)]
    keep = set(complete[-KEEP_CHECKPOINTS:]) | {path}
    for old in complete:
        if old not in keep:
            shutil.rmtree(old)
    newest_step = checkpoint_step(complete[-1])
    for other in sorted_checkpoints(run_dir):
        if other not in complete and checkpoint_step(other) < newest_step:
            shutil.rmtree(other)
    return path


def load_checkpoint(path: Path, model: Any, optimizer: Any, scaler: Any) -> TrainState:
    """Restores adapter weights, optimizer, scaler and random states from a checkpoint.

    Args:
        path: A complete `checkpoint-<step>` folder.
        model: The existing PEFT model to load the adapter weights into.
        optimizer: The optimizer to restore.
        scaler: The gradient scaler to restore.

    Returns:
        The saved training counters.

    Raises:
        AssertionError: If the saved adapter holds a weight that the model has no place for.
    """
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    weights = load_file(str(path / "adapter" / "adapter_model.safetensors"))
    loaded = set_peft_model_state_dict(model, weights)
    # PEFT loads without strict key checks and at most warns. A saved weight with no place
    # in the model would leave part of the adapter at its fresh initialisation.
    assert not loaded.unexpected_keys, (
        f"The checkpoint holds adapter weights that the model lacks: {loaded.unexpected_keys[:5]}"
    )
    optimizer.load_state_dict(torch.load(path / "optimizer.pt"))
    scaler.load_state_dict(torch.load(path / "scaler.pt"))
    # rng.pt holds Python and numpy states, which are not tensors, so the safe loader
    # refuses it. It is a file this run wrote itself, and complete.json checksums it.
    restore_rng(torch.load(path / "rng.pt", weights_only=False))
    return TrainState(**load_json(path / "state.json"))


def identity_config(family: FamilyConfig, arm: str, seed: int, lr: float) -> dict[str, Any]:
    """Collects the settings that define a run's identity."""
    values = asdict(family)
    config = {name: values[name] for name in IDENTITY_FIELDS}
    config.update(arm=arm, seed=seed, lr=lr)
    return config


def run_identity(identity_config: dict[str, Any], table_sha256: str, order_sha256: str, commit: str) -> str:
    """Hashes the resolved config, example table, example order and code commit."""
    return fingerprint(
        {
            "config": identity_config,
            "table_sha256": table_sha256,
            "order_sha256": order_sha256,
            "commit": commit,
        }
    )


def write_identity(run_dir: Path, identity: str, precision: str) -> None:
    """Saves the identity of a new run. Precision is stored separately so it can be named."""
    write_json(run_dir / "identity.json", {"identity": identity, "precision": precision})


def check_identity(run_dir: Path, identity: str, precision: str) -> None:
    """Refuses to resume a run made with a different precision or identity.

    Raises:
        RunIdentityError: Naming `precision` first if it differs, otherwise the two hashes.
    """
    saved = load_json(run_dir / "identity.json")
    if saved["precision"] != precision:
        raise RunIdentityError(
            f"Cannot resume: precision differs (saved {saved['precision']}, now {precision})."
        )
    if saved["identity"] != identity:
        raise RunIdentityError(
            f"Cannot resume: run identity differs (saved {saved['identity']}, now {identity})."
        )


def append_segment(run_dir: Path, environment: dict[str, Any]) -> None:
    """Appends one session entry (platform, GPU, commit) to the list in `environment.json`."""
    path = run_dir / "environment.json"
    segments = load_json(path) if path.exists() else []
    segments.append(environment)
    write_json(path, segments)


def truncate_log(path: Path, max_step: int) -> int:
    """Drops lines of a `.jsonl` log whose step is above `max_step`.

    A final line that is not valid JSON (a torn write) is dropped and counted.

    Returns:
        How many lines were dropped.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    kept = []
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except ValueError:
            # A crash can tear the last line. Anywhere else, a bad line is real corruption.
            if index == len(lines) - 1:
                continue
            raise
        assert "step" in record, f"Log line without a step in {path}: {line}"
        if record["step"] <= max_step:
            kept.append(line)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    temporary.replace(path)
    return len(lines) - len(kept)

"""Data order and the resumable training loop (spec 5.4, 5.7, 7 and 8).

Step numbering. In `metrics.jsonl` and `validation.jsonl`, `step` is the optimizer
step index s of spec 5.4, counted from 0: step s trains on order positions
[B*s, B*s + B), where B is the effective batch. `TrainState.step` and the
`checkpoint-<N>` folder name count completed steps instead. So `checkpoint-N` holds
the state after step N - 1, and a run resumed from it continues with step N.

Resume. The run folder on storage is the source of truth. At the start of every
session the local folder is rebuilt from it, because a local folder may be stale (a
GCP disk survives a preemption) or half-written. On CPU a resumed run reproduces an
uninterrupted one bit for bit: the checkpoint holds the adapter, the optimizer, the
gradient scaler and every random state, the data order is a saved file, and the
learning rate depends only on the step index.
"""

import json
import math
import random
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast

from nep_eval.generators.adapter import adapter_sha256
from nep_train.artifacts import append_json, copy_run, fingerprint, latest_checkpoint, load_json, write_json
from nep_train.batches import EncodedExample, encode_example, make_batch, split_step
from nep_train.checkpoint import (
    TrainState,
    append_segment,
    check_identity,
    identity_config,
    load_checkpoint,
    run_identity,
    save_checkpoint,
    truncate_log,
    write_identity,
)
from nep_train.config import FamilyConfig
from nep_train.loss import sft_step, validation_nll
from nep_train.measure import peak_memory_gb, reset_peak_memory
from nep_train.model import precision_settings
from nep_train.paths import FamilyPaths
from nep_train.plan import RunSpec, plateaued


def data_order(anchor_ids: list[str], seed: int, passes: int) -> dict[str, Any]:
    """Builds the seed-determined data order of spec 5.4.

    Each pass is a permutation of the sorted IDs. Pass 0 draws it from
    `default_rng(seed)`. Pass p >= 1 draws a fresh permutation from
    `default_rng([seed, p])`, a seed derived from the run seed and recorded in
    `pass_seeds`. Sorting first makes the order independent of the order in which
    the IDs arrive.

    The caller passes the family's pass cap, not the passes a budget needs. So the
    order, and its hash in the run identity, does not depend on the budget E: a run
    with a smaller budget reads a prefix of the same order.

    Args:
        anchor_ids: The family's training example IDs.
        seed: The run seed.
        passes: How many passes to lay out.

    Returns:
        A dict with "seed", "passes", "pass_seeds" (the exact value given to
        `default_rng` for each pass) and "anchor_ids", where `anchor_ids[i]` is the
        example ID at order position i, for passes x len(anchor_ids) positions.
    """
    ids = sorted(anchor_ids)
    assert len(set(ids)) == len(ids), "Example IDs must be unique."
    assert passes >= 1, f"passes must be at least 1, got {passes}"
    pass_seeds: list[int | list[int]] = [seed] + [[seed, p] for p in range(1, passes)]
    positions: list[str] = []
    for pass_seed in pass_seeds:
        positions.extend(np.random.default_rng(pass_seed).permutation(ids).tolist())
    return {"seed": seed, "passes": passes, "pass_seeds": pass_seeds, "anchor_ids": positions}


def lr_at(step: int, lr: float, warmup_steps: int) -> float:
    """Learning rate of optimizer step `step` (from 0): a linear warm-up, then constant (spec 5.7).

    Returns lr * min(1, (step + 1) / warmup_steps). The first step already uses
    lr / warmup_steps rather than 0, so no step is wasted. The rate depends only on the
    step index, so a resumed or continued run uses the same rate at the same step.
    """
    return lr * min(1.0, (step + 1) / warmup_steps)


def train_run(
    spec: RunSpec,
    family: FamilyConfig,
    rows: dict[str, dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    make_model: Callable[[int], torch.nn.Module],
    tokenizer: PreTrainedTokenizerFast,
    paths: FamilyPaths,
    table_sha256: str,
    commit: str,
    environment: dict[str, Any],
    *,
    stop_after_steps: int | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> str:
    """Trains one run to its budget, resuming from storage when the run has a folder there.

    In order:
    1. The data order and the run identity are computed from the inputs. This builds
       no model, so it is cheap.
    2. A run whose storage folder holds `finished.json` returns "finished" at once,
       because the notebook re-runs every cell after a disconnect. Its saved identity
       is checked first, so a finished run made from another table, config or commit
       is refused rather than reused.
    3. A main run that continues a search trial, and has no storage folder yet, starts
       as a copy of the trial's folder (spec 5.6).
    4. The model, optimizer and gradient scaler are built fresh.
    5. With a storage folder the run resumes from its newest complete checkpoint;
       otherwise a new run folder is written. Either way this session is appended to
       `environment.json`.
    6. Each optimizer step appends one line to `metrics.jsonl` (spec 8).
    7. At the end, `final/adapter/`, its SHA-256 and `finished.json` are written and
       copied to storage.

    Validation runs after every step where examples_seen // validation_interval_examples
    increased, and after the final step. A continued run validates at the same steps as
    a run trained from scratch only if the trial's budget is a multiple of
    `validation_interval_examples`; otherwise the trial's final check would be one that
    a run from scratch never makes. The continuation asserts this.

    A checkpoint is saved, then copied to storage, when `checkpoint_interval_min` has
    passed on `clock` since the last one, at `stop_after_steps`, and at the final step.

    Args:
        spec: The run: ID, arm, seed, learning rate, budget and the trial it continues.
        family: The family config.
        rows: This arm's training rows by example ID.
        validation_rows: This arm's validation rows.
        make_model: Builds the PEFT model, its LoRA weights initialised from the given
            seed, already on `family.device`.
        tokenizer: The family's tokenizer.
        paths: The family's storage and local folders.
        table_sha256: SHA-256 of the example table, part of the run identity.
        commit: The code commit, part of the run identity.
        environment: This session's entry for `environment.json`.
        stop_after_steps: If set, the run saves, copies and returns "stopped" once this
            many steps are complete. It counts from the start of the run, not of the call.
        clock: Seconds, for the checkpoint interval, step times and elapsed time. The
            default, `time.perf_counter`, has sub-millisecond resolution on every
            platform; `time.monotonic` ticks every 15.6 ms on Windows before Python 3.13.

    Returns:
        "finished" or "stopped".

    Raises:
        RunIdentityError: If the storage folder, finished or not, was made by a
            different configuration.
        RuntimeError: If more than `max_skipped_steps` steps were skipped by fp16 overflow.
        FloatingPointError: If a training loss is not finite.
    """
    storage = paths.runs_dir / spec.run_id
    local = paths.local_runs_dir / spec.run_id
    # A resume deletes the local folder before copying storage into it. If both were the
    # same folder, that would delete the only copy of the run.
    assert local.resolve() != storage.resolve(), "The local and storage run folders must differ."
    order = data_order(sorted(rows), spec.seed, family.budget.pass_cap)
    identity = run_identity(
        identity_config(family, spec.arm, spec.seed, spec.lr), table_sha256, fingerprint(order), commit
    )
    if (storage / "finished.json").exists():
        check_identity(storage, identity, family.precision)
        return "finished"
    session_start = clock()

    batch = family.effective_batch
    steps = spec.budget_examples // batch
    assert spec.budget_examples % batch == 0, "The budget must be a whole number of optimizer steps."
    assert 0 < steps * batch <= len(order["anchor_ids"]), "The budget exceeds the positions in the order."
    overlap = {row["example_id"] for row in validation_rows} & rows.keys()
    assert not overlap, f"Validation rows overlap training rows: {sorted(overlap)[:5]}"

    if spec.continues_from is not None and not storage.exists():
        _continue_trial(paths.runs_dir / spec.continues_from, storage, identity, family, spec)

    device = torch.device(family.device)
    autocast_dtype, scaler_enabled = precision_settings(family.precision)
    model = make_model(spec.seed)
    assert next(model.parameters()).device == device, "make_model must return the model on family.device."
    model.train()  # from_pretrained returns eval mode, which also turns gradient checkpointing off
    optimizer = make_optimizer(model, family, spec.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=scaler_enabled)

    if storage.exists():
        state = _resume(storage, local, order, identity, family, spec, model, optimizer, scaler)
    else:
        state = _start_new_run(local, order, identity, family, spec)
    append_segment(local, environment)
    assert state.step <= steps, f"The checkpoint is past this run's budget ({state.step} > {steps} steps)."
    assert stop_after_steps is None or stop_after_steps > state.step, "stop_after_steps is already reached."

    encoded = {example_id: encode_row(tokenizer, row) for example_id, row in rows.items()}
    validation = [encode_row(tokenizer, row) for row in validation_rows]
    pad = tokenizer.pad_token_id
    assert pad is not None, "The tokenizer needs a pad token."
    interval = family.validation_interval_examples
    elapsed_before = state.elapsed_seconds
    last_save = clock()
    while state.step < steps:
        first = state.step * batch
        examples = [encoded[example_id] for example_id in order["anchor_ids"][first : first + batch]]
        line = _train_step(
            model, optimizer, scaler, examples, state.step, spec, family, pad, autocast_dtype, clock
        )
        state.step += 1
        state.examples_seen += batch
        state.skipped_steps += int(line["skipped"])
        append_json(local / "metrics.jsonl", {**line, "examples_seen": state.examples_seen})
        if state.skipped_steps > family.max_skipped_steps:
            raise RuntimeError(
                f"{state.skipped_steps} steps were skipped by fp16 overflow, more than "
                f"max_skipped_steps = {family.max_skipped_steps}. "
                "The run stops rather than train on (spec 8)."
            )

        final = state.step == steps
        if final or state.examples_seen // interval > first // interval:
            nll = validate(model, validation, family, pad, autocast_dtype)
            check = {"step": state.step - 1, "examples_seen": state.examples_seen, **nll}
            append_json(local / "validation.jsonl", check)

        stopping = state.step == stop_after_steps
        if final or stopping or clock() - last_save >= family.checkpoint_interval_min * 60:
            state.elapsed_seconds = elapsed_before + clock() - session_start
            save_checkpoint(local, model, optimizer, scaler, state)
            copy_run(local, storage)
            last_save = clock()
        if stopping and not final:
            return "stopped"

    state.elapsed_seconds = elapsed_before + clock() - session_start
    _finish(local, storage, model, state, family)
    return "finished"


def _continue_trial(
    trial: Path, storage: Path, identity: str, family: FamilyConfig, spec: RunSpec
) -> None:
    """Starts a main run's storage folder as a copy of its finished search trial (spec 5.6).

    Two checks come before anything is copied, so a refused continuation leaves no main
    run folder: the trial must have this run's identity, and its budget must be a
    multiple of `validation_interval_examples`, so that the continued run validates at
    the same steps as a run trained from scratch.

    The copy leaves out `final/` and `finished.json`, which belong to the trial, and its
    `config.json` is replaced by this run's own. The copy is built in a `.partial`
    folder and renamed only when complete. So an interrupted copy never looks like a run
    folder; in particular it cannot leave the trial's `finished.json` in the main run's
    folder, which would make the main run look finished. The trial folder is only read.

    Raises:
        RunIdentityError: If the trial was made by a different configuration.
    """
    assert (trial / "finished.json").exists(), f"The trial to continue has not finished: {trial}"
    check_identity(trial, identity, family.precision)
    trial_examples = load_json(trial / "finished.json")["examples_seen"]
    assert trial_examples % family.validation_interval_examples == 0, (
        f"The trial's {trial_examples} examples are not a multiple of validation_interval_examples "
        f"({family.validation_interval_examples}), so its last check is one a run from scratch never makes."
    )
    partial = storage.with_name(storage.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    copy_run(trial, partial)
    shutil.rmtree(partial / "final")
    (partial / "finished.json").unlink()
    write_json(partial / "config.json", {"family": asdict(family), "spec": asdict(spec)})
    partial.rename(storage)


def _start_new_run(
    local: Path, order: dict[str, Any], identity: str, family: FamilyConfig, spec: RunSpec
) -> TrainState:
    """Writes a new run folder (config, order, identity) and returns step-0 counters.

    Any existing local folder is deleted first. It comes from a session that died before
    its first checkpoint was complete on storage, so its logs belong to work that is now
    redone.
    """
    if local.exists():
        shutil.rmtree(local)
    write_json(local / "config.json", {"family": asdict(family), "spec": asdict(spec)})
    write_json(local / "order.json", order)
    write_identity(local, identity, family.precision)
    return _fresh_state(spec)


def _resume(
    storage: Path,
    local: Path,
    order: dict[str, Any],
    identity: str,
    family: FamilyConfig,
    spec: RunSpec,
    model: Any,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
) -> TrainState:
    """Rebuilds the local folder from storage and restores the newest complete checkpoint.

    Storage is the source of truth, so the local folder is deleted and copied again.
    Log lines after the checkpoint are dropped, because those steps are trained again.

    Without a complete checkpoint, the first copy to storage died part-way, and storage
    may hold any subset of the run files. The run then starts over as a new run, with
    the fresh model, rewritten config, order and identity, and empty logs. The identity
    is checked first if it was saved, so a mismatch is still refused. The environment
    segments of the sessions that left no checkpoint are dropped with the old files.

    Raises:
        RunIdentityError: If the saved identity or precision differs.
    """
    if local.exists():
        shutil.rmtree(local)
    copy_run(storage, local)
    checkpoint = latest_checkpoint(local)
    if checkpoint is None:
        if (local / "identity.json").exists():
            check_identity(local, identity, family.precision)
        return _start_new_run(local, order, identity, family, spec)

    check_identity(local, identity, family.precision)
    state = load_checkpoint(checkpoint, model, optimizer, scaler)
    # The one allowed change on resume (spec 7): a continued search trial takes the
    # main run's budget. The budget is not part of the run identity.
    state.budget_examples = spec.budget_examples
    # Log steps count from 0, so a checkpoint after N steps keeps the lines of steps 0..N-1.
    for name in ("metrics.jsonl", "validation.jsonl"):
        if (local / name).exists():
            truncate_log(local / name, state.step - 1)
    return state


def _fresh_state(spec: RunSpec) -> TrainState:
    """Seeds random, numpy and torch from the run seed and returns step-0 counters."""
    random.seed(spec.seed)
    np.random.seed(spec.seed)
    torch.manual_seed(spec.seed)
    return TrainState(
        step=0, examples_seen=0, skipped_steps=0, elapsed_seconds=0.0, budget_examples=spec.budget_examples
    )


def make_optimizer(model: Any, family: FamilyConfig, lr: float) -> torch.optim.AdamW:
    """AdamW over the trainable parameters, with the family's settings and the given lr."""
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        betas=tuple(family.optimizer.betas),
        eps=family.optimizer.eps,
        weight_decay=family.optimizer.weight_decay,
    )


def encode_row(tokenizer: PreTrainedTokenizerFast, row: dict[str, Any]) -> EncodedExample:
    """Encodes one example row. Its changed spans arrive as [start, end] pairs."""
    spans = [(int(start), int(end)) for start, end in row["changed_spans"]]
    return encode_example(tokenizer, row["prompt_text"], row["target_text"], spans)


def _train_step(
    model: Any,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    examples: list[EncodedExample],
    step: int,
    spec: RunSpec,
    family: FamilyConfig,
    pad: int,
    autocast_dtype: torch.dtype | None,
    clock: Callable[[], float],
) -> dict[str, Any]:
    """Runs optimizer step `step` on its examples and returns its `metrics.jsonl` fields.

    `grad_norm` is null when it is not finite, which happens on an fp16 overflow; the
    scaler then skips the step, and `skipped` is true. `tokens_per_second` counts every
    real token (prompt and target), since that is what the forward and backward passes
    process; the target tokens per second follow from `target_tokens` and `step_seconds`.
    """
    device = torch.device(family.device)
    lr = lr_at(step, spec.lr, family.optimizer.warmup_steps)
    for group in optimizer.param_groups:
        group["lr"] = lr
    microbatches = [make_batch(part, pad, device) for part in split_step(examples, family.microbatch)]
    reset_peak_memory(device)
    started = clock()
    result = sft_step(
        model,
        optimizer,
        scaler,
        microbatches,
        max_grad_norm=family.optimizer.max_grad_norm,
        autocast_dtype=autocast_dtype,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)  # count the GPU work still queued in this step's time
    seconds = clock() - started
    memory = peak_memory_gb(device)
    tokens = sum(len(example.input_ids) for example in examples)
    return {
        "step": step,
        "first_position": step * family.effective_batch,
        "train_nll": result["train_nll"],
        "grad_norm": result["grad_norm"] if math.isfinite(result["grad_norm"]) else None,
        "loss_scale": result["loss_scale"],
        "skipped": bool(result["skipped"]),
        "lr": lr,
        "target_tokens": int(result["target_tokens"]),
        "step_seconds": seconds,
        "tokens_per_second": tokens / seconds,
        "peak_allocated_gb": memory["allocated_gb"],
        "peak_reserved_gb": memory["reserved_gb"],
    }


def validate(
    model: Any,
    examples: list[EncodedExample],
    family: FamilyConfig,
    pad: int,
    autocast_dtype: torch.dtype | None,
) -> dict[str, float]:
    """Validation NLL per token for changed, copied and all target tokens (spec 5.5).

    The examples are padded in microbatches of `family.microbatch`, in the order given.
    The smoke test calls this function too, so it measures the memory and time of the
    very batches that a run's validation checks use.
    """
    device = torch.device(family.device)
    batches = [make_batch(part, pad, device) for part in split_step(examples, family.microbatch)]
    return validation_nll(model, batches, autocast_dtype=autocast_dtype)


def _finish(local: Path, storage: Path, model: Any, state: TrainState, family: FamilyConfig) -> None:
    """Writes the final adapter and `finished.json`, and copies both to storage.

    `finished.json` is written and copied only after `final/` is on storage. So a
    `finished.json` on storage always comes with a complete final adapter. A session
    that dies in between leaves no `finished.json` on storage, and the next call redoes
    the end from the final checkpoint.
    """
    final = local / "final"
    model.save_pretrained(final / "adapter")
    (final / "adapter_sha256.txt").write_text(adapter_sha256(final / "adapter"), encoding="utf-8")
    copy_run(local, storage)
    lines = (local / "validation.jsonl").read_text(encoding="utf-8").splitlines()
    history = [json.loads(line)["changed"] for line in lines]
    finished = {
        "steps": state.step,
        "examples_seen": state.examples_seen,
        "elapsed_seconds": state.elapsed_seconds,
        "plateaued": plateaued(history, family.plateau_rel, family.plateau_checks),
        "skipped_steps": state.skipped_steps,
    }
    write_json(local / "finished.json", finished)
    copy_run(local, storage)

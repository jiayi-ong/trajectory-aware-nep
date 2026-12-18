"""The smoke test, run once per GPU before the learning-rate search (spec 8).

It checks that the largest training microbatch trains without NaN or infinite values,
and that peak memory fits, for training and for the real validation batches. It
measures throughput, which sets the training budget E, proves stop and resume against
storage, and estimates the KV cache for scoring (Eq. E1.3).

The phases run one after the other and each frees its model before the next, so the
peak memory of a phase is not added to by the one before it.
"""

import gc
import json
import math
import shutil
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast

from nep_train.batches import EncodedExample, make_batch, split_step
from nep_train.config import FamilyConfig
from nep_train.loss import sft_step
from nep_train.measure import (
    kv_cache_bytes,
    lora_trainable_parameters,
    peak_memory_gb,
    reset_peak_memory,
    time_call,
)
from nep_train.model import precision_settings
from nep_train.paths import FamilyPaths
from nep_train.plan import RunSpec
from nep_train.train import encode_row, make_optimizer, train_run, validate

MEMORY_FRACTION = 0.9  # peak reserved memory may use at most this share of the GPU


def smoke_test(
    family: FamilyConfig,
    make_model: Callable[[int], torch.nn.Module],
    tokenizer: PreTrainedTokenizerFast,
    rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    paths: FamilyPaths,
    *,
    measure_steps: int,
    scoring_tokens: int,
) -> dict[str, Any]:
    """Runs the four checks of spec 8 and returns their results.

    1. The largest training microbatch: one optimizer step on a fresh model, at the
       family's precision, with learning rate 0 so the weights do not move. The loss
       and the gradient norm must be finite. Which microbatch is largest follows from
       how a batch is padded; `_worst_microbatches` explains it.
    2. Throughput: `measure_steps` optimizer steps on random batches from both arms.
       The first step is dropped as warm-up when there is more than one. Then one
       validation pass over each arm's full validation set, batched as `train_run`
       batches it, gives the validation memory and time. Then
       examples_per_hour = 3600 / (train_s + validation_s * validation_anchors /
       validation_interval_examples), where both times are per example: a training
       example carries its share of the validation passes that the budget pays for.
    3. Stop and resume: a 3-step arm A run, stopped after 2 steps, its local folder
       deleted, then resumed on storage to the end. Only storage survives, as after a
       preemption. The metrics log must then hold steps 0, 1 and 2 exactly once.
    4. KV cache for scoring: Eq. E1.3 at `scoring_tokens`, one sequence, 2 bytes per value
       (a bfloat16 or float16 cache).

    The stop-and-resume run uses its own folders under "smoke" in both roots and deletes
    them first, so a repeated smoke test measures afresh.

    Args:
        family: The family config.
        make_model: The factory from `nep_train.model.make_model_factory`.
        tokenizer: The family's tokenizer.
        rows: Training rows of both arms, as dicts with "example_id", "arm",
            "prompt_text", "target_text", "changed_spans", "prompt_tokens" and
            "target_tokens".
        validation_rows: Validation rows in the same form. Within each arm they must be
            in the order that `train_run` receives them, because validation batches are
            consecutive rows.
        paths: The family's real paths. The smoke run lives in a "smoke" subfolder.
        measure_steps: Optimizer steps to time.
        scoring_tokens: max_input_tokens + max_new_tokens of the scoring inference config.

    Returns:
        A dict with longest_example_finite, peak_reserved_gb, gpu_total_gb,
        train_seconds_per_example, validation_seconds_per_example, examples_per_hour,
        stop_resume_ok, kv_cache_gb_per_sequence, lora_parameters and elapsed_hours.

    Raises:
        AssertionError: If an arm has no validation rows, the largest microbatch gives a
            non-finite loss, or peak reserved memory is above 90% of the GPU's memory
            (CUDA only).
    """
    started = time.perf_counter()
    device = torch.device(family.device)
    autocast_dtype, scaler_enabled = precision_settings(family.precision)
    pad = tokenizer.pad_token_id
    assert pad is not None, "The tokenizer needs a pad token."
    assert len(rows) >= family.effective_batch, "Fewer rows than one effective batch."
    validation_by_arm = {arm: [row for row in validation_rows if row["arm"] == arm] for arm in family.arms}
    for arm, arm_rows in validation_by_arm.items():
        assert arm_rows, f"The smoke test needs arm {arm} validation rows, but there are none."
    peak_reserved = 0.0

    # 1. The largest training microbatches, one optimizer step at lr 0.
    model = make_model(0)
    model.train()
    reset_peak_memory(device)
    optimizer = make_optimizer(model, family, lr=0.0)
    scaler = torch.amp.GradScaler(device.type, enabled=scaler_enabled)
    probe = [make_batch(part, pad, device) for part in _worst_microbatches(family, tokenizer, rows)]
    # sft_step raises FloatingPointError for a non-finite loss. A non-finite gradient is an
    # fp16 overflow that the scaler skips, so only the loss is checked there.
    result = sft_step(
        model,
        optimizer,
        scaler,
        probe,
        max_grad_norm=family.optimizer.max_grad_norm,
        autocast_dtype=autocast_dtype,
    )
    longest_finite = math.isfinite(result["train_nll"]) and (
        scaler_enabled or math.isfinite(result["grad_norm"])
    )
    assert longest_finite, f"The largest microbatch gives a non-finite result: {result}"
    peak_reserved = max(peak_reserved, peak_memory_gb(device)["reserved_gb"])
    del model, optimizer, scaler, probe, result
    _free(device)

    # 2. Throughput on a fresh model, with batches drawn from both arms.
    model = make_model(0)
    model.train()
    reset_peak_memory(device)
    optimizer = make_optimizer(model, family, lr=family.search.lr_grid[0])
    scaler = torch.amp.GradScaler(device.type, enabled=scaler_enabled)
    rng = np.random.default_rng(family.validation_seed)
    step_seconds = []
    for _ in range(measure_steps):
        chosen = rng.choice(len(rows), size=family.effective_batch, replace=False)
        examples = [encode_row(tokenizer, rows[i]) for i in chosen]
        microbatches = [make_batch(part, pad, device) for part in split_step(examples, family.microbatch)]
        [seconds] = time_call(
            lambda: sft_step(
                model,
                optimizer,
                scaler,
                microbatches,
                max_grad_norm=family.optimizer.max_grad_norm,
                autocast_dtype=autocast_dtype,
            ),
            device=device,
            warmup=0,
            repeats=1,
        )
        step_seconds.append(seconds)
    measured = step_seconds[1:] if measure_steps > 1 else step_seconds
    train_seconds = float(np.mean([s / family.effective_batch for s in measured]))

    peak_reserved = max(peak_reserved, peak_memory_gb(device)["reserved_gb"])
    # Validation: one pass over each arm's full validation set, in `train_run`'s batches.
    # Every check of a run uses exactly these fixed batches, so their peak memory is the
    # real one, and their time is the real time of a check.
    validation_seconds_total = 0.0
    for arm_rows in validation_by_arm.values():
        validation = [encode_row(tokenizer, row) for row in arm_rows]
        reset_peak_memory(device)
        [seconds] = time_call(
            lambda: validate(model, validation, family, pad, autocast_dtype),
            device=device,
            warmup=0,
            repeats=1,
        )
        peak_reserved = max(peak_reserved, peak_memory_gb(device)["reserved_gb"])
        validation_seconds_total += seconds
    validation_seconds = validation_seconds_total / sum(len(arm_rows) for arm_rows in validation_by_arm.values())

    # 4. Facts of the model that need no run (listed before the model is freed).
    lora_parameters = lora_trainable_parameters(model, rank=family.lora.rank, targets=family.lora.targets)
    actual_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert lora_parameters == actual_parameters, (
        f"Eq. E1.1 gives {lora_parameters} LoRA parameters but the model has {actual_parameters}."
    )
    kv_cache_gb = kv_cache_bytes(
        model.get_base_model().config, batch=1, length=scoring_tokens, bytes_per_value=2
    ) / 1e9
    del model, optimizer, scaler, microbatches, validation
    _free(device)

    # 3. Stop and resume against storage, in smoke folders of their own.
    stop_resume_ok, resume_peak = _stop_and_resume(family, make_model, tokenizer, rows, validation_rows, paths)
    peak_reserved = max(peak_reserved, resume_peak)

    gpu_total_gb = torch.cuda.get_device_properties(device).total_memory / 1e9 if device.type == "cuda" else 0.0
    if device.type == "cuda":
        assert peak_reserved <= MEMORY_FRACTION * gpu_total_gb, (
            f"Peak reserved memory {peak_reserved:.2f} GB is above {MEMORY_FRACTION:.0%} "
            f"of the GPU's {gpu_total_gb:.2f} GB."
        )
    validation_share = family.validation_anchors / family.validation_interval_examples
    return {
        "longest_example_finite": longest_finite,
        "peak_reserved_gb": peak_reserved,
        "gpu_total_gb": gpu_total_gb,
        "train_seconds_per_example": train_seconds,
        "validation_seconds_per_example": validation_seconds,
        "examples_per_hour": 3600 / (train_seconds + validation_seconds * validation_share),
        "stop_resume_ok": stop_resume_ok,
        "kv_cache_gb_per_sequence": kv_cache_gb,
        "lora_parameters": lora_parameters,
        "elapsed_hours": (time.perf_counter() - started) / 3600,
    }


def _worst_microbatches(
    family: FamilyConfig, tokenizer: PreTrainedTokenizerFast, rows: list[dict[str, Any]]
) -> list[list[EncodedExample]]:
    """The two training microbatches that bound the memory of any microbatch.

    A microbatch is padded to its longest row. Its logits are kept from the first
    position that predicts a target token in any row (`first_target_position`), so each
    row keeps width - shortest prompt + 1 positions, at vocabulary x 4 bytes each.

    - The first is the longest row (prompt plus target tokens) padded with
      `microbatch` - 1 copies of the row with the shortest prompt. It has the largest
      width, and keeps the most positions that any microbatch can keep.
    - The second is the row with the longest target, with the same companions. With a
      microbatch of 1 there are no companions, and this row keeps the most positions
      (target + 1), which the longest row need not. With a larger microbatch it is never
      larger than the first.

    Rows come from both arms. The microbatches run one after another, as in training.
    """
    longest = max(rows, key=lambda row: row["prompt_tokens"] + row["target_tokens"])
    shortest_prompt = min(rows, key=lambda row: row["prompt_tokens"])
    longest_target = max(rows, key=lambda row: row["target_tokens"])
    companions = [encode_row(tokenizer, shortest_prompt)] * (family.microbatch - 1)
    return [
        [encode_row(tokenizer, longest), *companions],
        [encode_row(tokenizer, longest_target), *companions],
    ]


def _stop_and_resume(
    family: FamilyConfig,
    make_model: Callable[[int], torch.nn.Module],
    tokenizer: PreTrainedTokenizerFast,
    rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    paths: FamilyPaths,
) -> tuple[bool, float]:
    """Runs a 3-step arm A run, stops it after 2 steps, resumes it from storage alone.

    Returns:
        Whether both calls returned as expected and the metrics log on storage holds steps
        0, 1 and 2 exactly; and the largest peak reserved memory the run logged, in GB.
    """
    smoke_paths = FamilyPaths(paths.storage_root / "smoke", paths.local_root / "smoke", family.family)
    storage = smoke_paths.runs_dir / "smoke"
    local = smoke_paths.local_runs_dir / "smoke"
    for folder in (storage, local):
        if folder.exists():
            shutil.rmtree(folder)
    spec = RunSpec(
        run_id="smoke",
        family=family.family,
        arm="A",
        seed=0,
        lr=family.search.lr_grid[0],
        budget_examples=3 * family.effective_batch,
    )
    train_rows = {row["example_id"]: row for row in rows if row["arm"] == "A"}
    arm_validation = [row for row in validation_rows if row["arm"] == "A"][: family.microbatch]
    assert arm_validation, "The stop and resume run needs arm A validation rows, but there are none."
    def run(stop_after: int | None) -> str:
        return train_run(
            spec,
            family,
            train_rows,
            arm_validation,
            make_model,
            tokenizer,
            smoke_paths,
            "smoke",
            "smoke",
            {"phase": "smoke"},
            stop_after_steps=stop_after,
        )
    first = run(2)
    shutil.rmtree(local)  # a preemption loses the local disk; only storage is left
    second = run(None)
    lines = (storage / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    logged = [json.loads(line) for line in lines]
    ok = first == "stopped" and second == "finished" and [line["step"] for line in logged] == [0, 1, 2]
    return ok, max(line["peak_reserved_gb"] for line in logged)


def _free(device: torch.device) -> None:
    """Frees what the deleted model held, so the next phase starts with an empty GPU."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

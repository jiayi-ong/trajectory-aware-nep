"""Timing, peak GPU memory, and the memory formulas of E1 (Eq. E1.1 and E1.3).

Ported from entropy-rl `src/rl_pipeline/measure.py`. GPU work is asynchronous: a Python
timer around a CUDA call measures only the launch. `time_call` therefore synchronizes the
device before and after each call.
"""

import gc
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_call(
    fn: Callable[[], object], *, device: torch.device, warmup: int, repeats: int
) -> list[float]:
    """Time a call after some untimed warmup calls.

    Ported from entropy-rl `src/rl_pipeline/measure.py`.

    Args:
        fn: The work to time.
        device: Synchronized before and after each timed call when it is a CUDA device.
        warmup: Untimed calls first (kernel selection, caches, allocator growth).
        repeats: Timed calls.

    Returns:
        Seconds for each timed call.
    """
    for _ in range(warmup):
        fn()
    seconds = []
    for _ in range(repeats):
        _synchronize(device)
        started = time.perf_counter()
        fn()
        _synchronize(device)
        seconds.append(time.perf_counter() - started)
    return seconds


def reset_peak_memory(device: torch.device) -> None:
    """Start a new peak-memory measurement on a CUDA device; do nothing on CPU.

    Ported from entropy-rl `src/rl_pipeline/measure.py`. The allocator keeps freed
    blocks reserved, and resetting the peak statistics starts the reserved peak at what
    is reserved now. So cached blocks are released first: otherwise a stage would
    inherit the reserved memory of the stages before it. gc.collect() first frees
    tensors held only by reference cycles, such as the frames of an out-of-memory
    traceback.
    """
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_gb(device: torch.device) -> dict[str, float]:
    """Peak allocated and reserved memory since the last reset, in GB (0.0 on CPU).

    Ported from entropy-rl `src/rl_pipeline/measure.py`. Reserved memory includes the
    allocator's cached blocks, so it is what decides whether the next allocation fits;
    the memory gate uses it.
    """
    if device.type != "cuda":
        return {"allocated_gb": 0.0, "reserved_gb": 0.0}
    return {
        "allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9,
        "reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9,
    }


def kv_cache_bytes(config: Any, *, batch: int, length: int, bytes_per_value: int) -> int:
    """Eq. E1.3: KV cache bytes = 2 x layers x KV heads x head size x bytes x batch x length.

    Ported from entropy-rl `src/rl_pipeline/measure.py`. The factor 2 counts keys and
    values. Models with grouped-query attention (Qwen2.5) store fewer key/value heads than
    query heads; models without it store one per query head.
    """
    heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return 2 * config.num_hidden_layers * heads * head_dim * bytes_per_value * batch * length


def lora_trainable_parameters(model: torch.nn.Module, *, rank: int, targets: Sequence[str]) -> int:
    """Eq. E1.1: LoRA adds r x (d_in + d_out) trainable parameters per adapted matrix.

    Ported from entropy-rl `src/rl_pipeline/measure.py`. A module is adapted when its name
    ends with one of the targets. The weight shape is used directly, so both nn.Linear
    (out, in) and GPT-2's Conv1D (in, out) count correctly.
    """
    total = 0
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if weight is not None and weight.dim() == 2 and name.split(".")[-1] in targets:
            total += rank * (weight.shape[0] + weight.shape[1])
    return total

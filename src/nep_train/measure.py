"""Peak GPU memory measurement.

Ported from entropy-rl `src/rl_pipeline/measure.py`.
"""

import gc

import torch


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

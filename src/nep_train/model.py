"""Model settings for training (spec 5.7)."""

import torch


def precision_settings(precision: str) -> tuple[torch.dtype | None, bool]:
    """Returns the autocast dtype and whether the gradient scaler is on, for a precision.

    float16 (the T4) needs a gradient scaler, because small gradients underflow in
    fp16. bfloat16 (the L4) has the exponent range of fp32, so it needs no scaler.
    float32 runs without autocast and is used only for CPU tests.

    Args:
        precision: "float32", "bfloat16" or "float16".

    Returns:
        The autocast dtype (None means no autocast) and True if the scaler is enabled.

    Raises:
        ValueError: For any other precision.
    """
    settings = {
        "float32": (None, False),
        "bfloat16": (torch.bfloat16, False),
        "float16": (torch.float16, True),
    }
    if precision not in settings:
        raise ValueError(f"Unknown precision {precision!r}; expected one of {sorted(settings)}.")
    return settings[precision]

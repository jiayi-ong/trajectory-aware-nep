"""Bitsandbytes quantization settings (design 6.5.1). Does not import torch."""

QUANTIZATIONS = ("none", "8bit", "4bit")
_QUANTIZED_PRECISIONS = ("float16", "bfloat16")


def bnb_settings(quantization: str, precision: str) -> dict | None:
    """Return the BitsAndBytesConfig keyword arguments, or None for no quantization.

    The compute dtype is returned as a string, so this module needs no torch.
    The generator maps it to the torch dtype.

    Args:
        quantization: One of QUANTIZATIONS.
        precision: The model precision. It is the 4-bit compute dtype.

    Returns:
        Keyword arguments for BitsAndBytesConfig, or None when quantization is "none".

    Raises:
        ValueError: If the quantization is unknown, or a quantization is paired with a
            precision other than float16 or bfloat16.
    """
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"Unknown quantization {quantization!r}; allowed: {QUANTIZATIONS}")
    if quantization == "none":
        return None
    if precision not in _QUANTIZED_PRECISIONS:
        raise ValueError(f"Quantization {quantization!r} needs precision float16 or bfloat16, "
                         f"got {precision!r}")
    if quantization == "8bit":
        return {"load_in_8bit": True}
    return {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": precision}

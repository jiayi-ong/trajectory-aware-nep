"""Environment description and device checks for inference (design 6.5.1)."""

import platform
import sys
from importlib import metadata

from nep_eval.config import ModelConfig
from nep_eval.generators.quantization import QUANTIZATIONS


def _version(package: str) -> str | None:
    """Return the installed version of a package, or None if it is not installed."""
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def describe_environment() -> dict:
    """Describe Python, libraries and GPUs for the run record.

    Torch is imported inside the function so the module works where the optional
    hf extra is not installed. A missing library gives None, and no GPU gives [].

    Returns:
        A dict with python_version, platform, torch_version, transformers_version,
        bitsandbytes_version, cuda_available, cuda_version and gpus. Each gpus entry
        has index, name, total_memory_bytes and compute_capability ([major, minor]).
    """
    env: dict = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": _version("torch"),
        "transformers_version": _version("transformers"),
        "bitsandbytes_version": _version("bitsandbytes"),
        "cuda_available": False,
        "cuda_version": None,
        "gpus": [],
    }
    if env["torch_version"] is None:
        return env
    import torch

    env["cuda_available"] = torch.cuda.is_available()
    env["cuda_version"] = torch.version.cuda
    if env["cuda_available"]:
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            env["gpus"].append({
                "index": index, "name": props.name, "total_memory_bytes": props.total_memory,
                "compute_capability": [props.major, props.minor]})
    return env


def check_device_support(model: ModelConfig, devices: list[str], environment: dict) -> None:
    """Raise ValueError if the model settings cannot run on the given devices.

    Nothing is silently changed: an unsupported combination stops the run.

    Args:
        model: The model settings (backend, precision, quantization).
        devices: Device names, each "cpu" or "cuda:<i>".
        environment: The result of describe_environment().

    Raises:
        ValueError: With the reason, for any unsupported combination.
    """
    quantized = model.quantization != "none"
    if model.quantization not in QUANTIZATIONS:
        raise ValueError(f"Unknown quantization {model.quantization!r}; allowed: {QUANTIZATIONS}")
    if quantized and model.backend == "dummy":
        raise ValueError(f"Quantization {model.quantization!r} is not supported with the dummy backend")
    if quantized and environment["bitsandbytes_version"] is None:
        raise ValueError(f"Quantization {model.quantization!r} needs bitsandbytes, "
                         "which is not installed (install the quant extra)")

    for device in devices:
        if device == "cpu":
            if quantized:
                raise ValueError(f"Quantization {model.quantization!r} is not supported on cpu")
            if model.precision != "float32":
                raise ValueError(f"Precision {model.precision} is not supported on cpu; use float32")
        elif device.startswith("cuda:") and device[5:].isdigit():
            if not environment["cuda_available"]:
                raise ValueError(f"Device {device!r} requested but CUDA is not available")
            gpus = {gpu["index"]: gpu for gpu in environment["gpus"]}
            if int(device[5:]) not in gpus:
                raise ValueError(f"Device {device!r} requested but the GPU indexes are {sorted(gpus)}")
            gpu = gpus[int(device[5:])]
            if model.precision == "bfloat16" and gpu["compute_capability"] < [8, 0]:
                raise ValueError(
                    f"Precision bfloat16 is not supported on {gpu['name']} (compute capability "
                    f"{gpu['compute_capability'][0]}.{gpu['compute_capability'][1]}, needs 8.0); "
                    "use float16")
        else:
            raise ValueError(f"Device must be 'cpu' or 'cuda:<i>', got {device!r}")

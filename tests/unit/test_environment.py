"""Tests for the device checks and the environment description (design 6.5.1)."""

import pytest

from nep_eval.config import ModelConfig
from nep_eval.inference.environment import check_device_support, describe_environment

T4 = {"cuda_available": True, "bitsandbytes_version": "0.45.0",
      "gpus": [{"index": 0, "name": "Tesla T4", "total_memory_bytes": 15_828_320_256,
                "compute_capability": [7, 5]}]}


def hf(precision: str = "float16", quantization: str = "none", backend: str = "hf_causal") -> ModelConfig:
    return ModelConfig(backend=backend, model_id="m", revision="r", tokenizer_id="m",
                       tokenizer_revision="r", precision=precision, quantization=quantization)


def test_bfloat16_on_t4_raises() -> None:
    with pytest.raises(ValueError, match="bfloat16.*Tesla T4.*float16"):
        check_device_support(hf("bfloat16"), ["cuda:0"], T4)


def test_float16_4bit_on_t4_passes() -> None:
    check_device_support(hf("float16", "4bit"), ["cuda:0"], T4)


def test_quantization_on_cpu_raises() -> None:
    with pytest.raises(ValueError, match="cpu"):
        check_device_support(hf("float16", "8bit"), ["cpu"], T4)


def test_quantization_with_dummy_backend_raises() -> None:
    with pytest.raises(ValueError, match="dummy"):
        check_device_support(hf("float16", "4bit", backend="dummy"), ["cuda:0"], T4)


def test_cuda_unavailable_raises() -> None:
    with pytest.raises(ValueError, match="cuda"):
        check_device_support(hf(), ["cuda:0"], {**T4, "cuda_available": False})


def test_cuda_index_missing_raises() -> None:
    with pytest.raises(ValueError, match="cuda:1"):
        check_device_support(hf(), ["cuda:1"], T4)


def test_bad_device_name_raises() -> None:
    with pytest.raises(ValueError, match="mps"):
        check_device_support(hf(), ["mps"], T4)


def test_unknown_quantization_raises() -> None:
    with pytest.raises(ValueError, match="3bit"):
        check_device_support(hf("float16", "3bit"), ["cuda:0"], T4)


def test_quantization_without_bitsandbytes_raises() -> None:
    with pytest.raises(ValueError, match="bitsandbytes"):
        check_device_support(hf("float16", "4bit"), ["cuda:0"], {**T4, "bitsandbytes_version": None})


def test_float16_on_cpu_raises() -> None:
    with pytest.raises(ValueError, match="float32"):
        check_device_support(hf("float16"), ["cpu"], T4)


def test_dummy_float32_cpu_passes() -> None:
    check_device_support(hf("float32", backend="dummy"), ["cpu"], T4)


def test_describe_environment_keys() -> None:
    assert set(describe_environment()) == {
        "python_version", "platform", "torch_version", "transformers_version",
        "bitsandbytes_version", "cuda_available", "cuda_version", "gpus"}

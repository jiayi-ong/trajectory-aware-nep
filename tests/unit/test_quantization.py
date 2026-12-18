"""Tests for the bitsandbytes settings (design 6.5.1)."""

import pytest

from nep_eval.generators.quantization import QUANTIZATIONS, bnb_settings


def test_quantizations_listed() -> None:
    assert QUANTIZATIONS == ("none", "8bit", "4bit")


def test_bnb_settings() -> None:
    assert bnb_settings("none", "float32") is None
    assert bnb_settings("8bit", "float16") == {"load_in_8bit": True}
    assert bnb_settings("4bit", "float16") == {
        "load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "float16"}


def test_bnb_settings_rejects_float32_with_quantization() -> None:
    with pytest.raises(ValueError):
        bnb_settings("4bit", "float32")


def test_bnb_settings_rejects_unknown_quantization() -> None:
    with pytest.raises(ValueError):
        bnb_settings("3bit", "float16")

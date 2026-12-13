"""Tests for YAML config loading into frozen dataclasses."""

from pathlib import Path

import pytest
import yaml

from nep_eval.config import ConfigError, InferenceConfig, load_config, save_config


def inference_dict() -> dict:
    """Returns a complete, valid InferenceConfig as a plain dict."""
    return {
        "run_id": "run1",
        "condition_id": "cond1",
        "dataset_path": "data/ds.parquet",
        "manifest_path": "data/manifest.json",
        "split": "test",
        "split_policy": "none",
        "output_root": "out",
        "prompt": "basic_v1",
        "context_cap": 10,
        "max_input_tokens": 1000,
        "max_new_tokens": 100,
        "num_candidates": 1,
        "batch_size": 2,
        "devices": ["cpu"],
        "max_attempts": 2,
        "expected_exceptions": ["builtins.ValueError"],
        "generation_seed": 7,
        "model": {
            "backend": "dummy",
            "model_id": "dummy",
            "revision": "label",
            "tokenizer_id": "dummy",
            "tokenizer_revision": "label",
            "precision": "float32",
        },
        "decoding": {"strategy": "greedy"},
    }


def write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_load_nested_config(tmp_path: Path) -> None:
    path = write_yaml(tmp_path / "c.yaml", inference_dict())
    cfg = load_config(path, InferenceConfig)
    assert cfg.model.backend == "dummy"
    assert cfg.decoding.strategy == "greedy"
    assert cfg.progress_interval_s == 10.0


def test_missing_required_key_raises(tmp_path: Path) -> None:
    data = inference_dict()
    del data["run_id"]
    path = write_yaml(tmp_path / "c.yaml", data)
    with pytest.raises(ConfigError, match="run_id"):
        load_config(path, InferenceConfig)


def test_unknown_key_raises(tmp_path: Path) -> None:
    data = inference_dict()
    data["foo"] = 1
    path = write_yaml(tmp_path / "c.yaml", data)
    with pytest.raises(ConfigError, match="foo"):
        load_config(path, InferenceConfig)


@pytest.mark.parametrize("where, key, value", [
    ([], "batch_size", "2"),                  # str for int
    ([], "batch_size", True),                 # bool is not an int
    ([], "run_id", 7),                        # int for str
    ([], "devices", "cpu"),                   # str for list
    (["model"], "revision", 0),               # an unquoted all-zero hash reads as int
    (["decoding"], "temperature", "hot"),     # str for float | None
])
def test_wrong_scalar_type_raises(tmp_path: Path, where: list[str], key: str, value: object) -> None:
    """A value of the wrong type raises ConfigError naming the field."""
    data = inference_dict()
    target = data
    for part in where:
        target = target[part]
    target[key] = value
    path = write_yaml(tmp_path / "c.yaml", data)
    with pytest.raises(ConfigError, match=".".join(["InferenceConfig", *where, key])):
        load_config(path, InferenceConfig)


def test_int_accepted_for_float_and_none_for_optional(tmp_path: Path) -> None:
    """An int is a valid float, and None is valid for an optional field."""
    data = inference_dict()
    data["progress_interval_s"] = 5
    data["decoding"] = {"strategy": "greedy", "temperature": None}
    cfg = load_config(write_yaml(tmp_path / "c.yaml", data), InferenceConfig)
    assert cfg.progress_interval_s == 5
    assert cfg.decoding.temperature is None

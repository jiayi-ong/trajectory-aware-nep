"""Tests for YAML config loading into frozen dataclasses."""

from pathlib import Path

import pytest
import yaml

from nep_eval.config import (
    ConfigError, InferenceConfig, ScoringConfig, apply_overrides, load_config, metric_name, save_config,
)


def inference_dict() -> dict:
    """Returns a complete, valid InferenceConfig as a plain dict."""
    return {
        "condition_id": "cond1",
        "dataset_path": "data/ds.parquet",
        "manifest_path": "data/manifest.json",
        "split": "test",
        "split_policy": "none",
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
            "quantization": "none",
        },
        "decoding": {"strategy": "greedy"},
        "chunk_records": 200,
        "lock_timeout_min": 30.0,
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
    del data["condition_id"]
    path = write_yaml(tmp_path / "c.yaml", data)
    with pytest.raises(ConfigError, match="condition_id"):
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
    ([], "condition_id", 7),                  # int for str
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


@pytest.fixture
def inference_config(tmp_path: Path) -> InferenceConfig:
    """A valid InferenceConfig loaded from YAML."""
    return load_config(write_yaml(tmp_path / "c.yaml", inference_dict()), InferenceConfig)


def write_yaml_without_quantization(tmp_path: Path) -> Path:
    """Writes an inference YAML whose model block lacks the quantization key."""
    data = inference_dict()
    del data["model"]["quantization"]
    return write_yaml(tmp_path / "noquant.yaml", data)


def write_scoring_yaml(tmp_path: Path) -> Path:
    """Writes a scoring YAML with two metric entries, the second one named."""
    data = {
        "predictions": "model",
        "parser": "default",
        "candidate_policy": "first",
        "allow_incomplete_run": False,
        "metrics": [
            {"key": "edit_f1", "params": {}},
            {"key": "stable_f1", "params": {"k": 3}, "name": "stable_f1_k3"},
        ],
    }
    return write_yaml(tmp_path / "scoring.yaml", data)


def test_apply_overrides_replaces_top_level_and_nested(inference_config: InferenceConfig) -> None:
    new = apply_overrides(inference_config, {"batch_size": 8, "model": {"quantization": "4bit"}})
    assert new.batch_size == 8 and new.model.quantization == "4bit"
    assert new.model.model_id == inference_config.model.model_id
    assert inference_config.batch_size != 8  # input unchanged


def test_apply_overrides_unknown_key_raises(inference_config: InferenceConfig) -> None:
    with pytest.raises(ConfigError, match=r"unknown keys \['batchsize'\]"):
        apply_overrides(inference_config, {"batchsize": 8})


def test_apply_overrides_wrong_type_raises(inference_config: InferenceConfig) -> None:
    with pytest.raises(ConfigError, match="batch_size"):
        apply_overrides(inference_config, {"batch_size": "8"})


def test_quantization_is_required(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"missing required keys \['quantization'\]"):
        load_config(write_yaml_without_quantization(tmp_path), InferenceConfig)


def test_scoring_config_metric_entries(tmp_path: Path) -> None:
    cfg = load_config(write_scoring_yaml(tmp_path), ScoringConfig)
    assert [metric_name(e) for e in cfg.metrics] == ["edit_f1", "stable_f1_k3"]
    assert cfg.metrics[1].params == {"k": 3}

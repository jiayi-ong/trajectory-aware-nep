"""Tests for the dummy generator and build_generator."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from nep_eval.config import DecodingConfig, ModelConfig
from nep_eval.generators import build_generator
from nep_eval.generators.base import GenerationRequest
from nep_eval.generators.dummy import DummyExpectedError, DummyGenerator

DECODING = DecodingConfig(strategy="greedy")


def make_request(example_id: str, candidate_index: int = 0) -> GenerationRequest:
    """Build a request with fixed filler values."""
    return GenerationRequest(example_id, candidate_index, 0, "prompt", "<END>", 8, None, DECODING)


def write_rows(path: Path, rows: list[dict]) -> Path:
    """Write rows as JSONL."""
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def test_dummy_returns_lookup_by_id(tmp_path: Path) -> None:
    """Results follow the request order, not the file order."""
    path = write_rows(tmp_path / "o.jsonl", [
        {"example_id": "a", "candidate_index": 0, "raw_output": "xy"},
        {"example_id": "b", "candidate_index": 0, "raw_output": "z<END>"},
    ])
    gen = DummyGenerator(path)
    results = gen.generate([make_request("b"), make_request("a")])
    assert [r.example_id for r in results] == ["b", "a"]
    assert results[0].raw_output == "z<END>"
    assert results[0].stop_reason == "stop_string"
    assert results[1].stop_reason == "eos"
    assert results[1].generated_token_ids == [ord("x"), ord("y")]
    assert results[1].generated_token_count == 2
    assert gen.count_tokens("abc") == 3


def test_dummy_raise_row_raises_expected(tmp_path: Path) -> None:
    """One raise row fails the whole batch."""
    path = write_rows(tmp_path / "o.jsonl", [
        {"example_id": "a", "candidate_index": 0, "raw_output": "xy"},
        {"example_id": "b", "candidate_index": 0, "raise": "expected"},
    ])
    with pytest.raises(DummyExpectedError):
        DummyGenerator(path).generate([make_request("a"), make_request("b")])


def test_dummy_unknown_key_raises_keyerror(tmp_path: Path) -> None:
    """A request with no row is a programming error."""
    path = write_rows(tmp_path / "o.jsonl", [{"example_id": "a", "candidate_index": 0, "raw_output": "x"}])
    with pytest.raises(KeyError):
        DummyGenerator(path).generate([make_request("zzz")])


def test_dummy_duplicate_key_raises(tmp_path: Path) -> None:
    """Duplicate keys in the outputs file are rejected at load."""
    row = {"example_id": "a", "candidate_index": 0, "raw_output": "x"}
    with pytest.raises(ValueError):
        DummyGenerator(write_rows(tmp_path / "o.jsonl", [row, row]))


def test_dummy_does_not_import_torch() -> None:
    """The dummy path must work without torch installed."""
    code = "import nep_eval.generators.dummy, sys; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def make_model(backend: str, outputs: str | None) -> ModelConfig:
    """Build a model config for build_generator tests."""
    return ModelConfig(backend, "m", "r", "t", "tr", "float32", "none", outputs)


def test_build_generator_rejects_dummy_on_cuda(tmp_path: Path) -> None:
    """The dummy backend only runs on cpu."""
    path = write_rows(tmp_path / "o.jsonl", [])
    with pytest.raises(ValueError):
        build_generator(make_model("dummy", str(path)), "cuda:0")


def test_build_generator_dummy_and_unknown(tmp_path: Path) -> None:
    """Dummy builds on cpu; missing path and unknown backend raise ValueError."""
    path = write_rows(tmp_path / "o.jsonl", [])
    assert isinstance(build_generator(make_model("dummy", str(path)), "cpu"), DummyGenerator)
    with pytest.raises(ValueError):
        build_generator(make_model("dummy", None), "cpu")
    with pytest.raises(ValueError):
        build_generator(make_model("nope", None), "cpu")

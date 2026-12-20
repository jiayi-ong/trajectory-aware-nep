"""Smoke tests for the Hugging Face backend. They need torch and download a tiny model."""

import dataclasses

import pytest

from nep_eval.config import DecodingConfig, ModelConfig
from nep_eval.generators.base import GenerationRequest

pytestmark = pytest.mark.hf

TINY_ID = "hf-internal-testing/tiny-random-gpt2"
TINY_REVISION = "71034c5d8bde858ff824298bdedc65515b97d2b9"


def _model(precision: str) -> ModelConfig:
    return ModelConfig(
        backend="hf_causal", model_id=TINY_ID, revision=TINY_REVISION,
        tokenizer_id=TINY_ID, tokenizer_revision=TINY_REVISION, precision=precision,
        quantization="none",
    )


def test_hf_tiny_model_smoke() -> None:
    """Greedy generation of up to 5 tokens on cpu returns a consistent result."""
    from nep_eval.generators.hf_causal import HFCausalGenerator

    generator = HFCausalGenerator(_model("float32"), "cpu")
    generator.warm_up()
    request = GenerationRequest(
        example_id="e1", candidate_index=0, attempt_index=0,
        prompt_text="def add(a, b):\n    return", stop_string="\n\n",
        max_new_tokens=5, seed=None, decoding=DecodingConfig(strategy="greedy"),
    )
    [result] = generator.generate([request])
    assert result.example_id == "e1"
    assert result.candidate_index == 0
    assert result.prompt_token_count > 0
    assert result.prompt_token_count == generator.count_tokens(request.prompt_text)
    assert result.generated_token_count <= 5
    assert result.generated_token_count == len(result.generated_token_ids)
    assert generator.tokenizer_identity == f"{TINY_ID}@{TINY_REVISION}"
    assert generator.peak_memory() == {}


def test_hf_batch_with_different_stop_strings() -> None:
    """Each request stops at its own stop string only, and the results keep the request order."""
    from nep_eval.generators.hf_causal import HFCausalGenerator

    generator = HFCausalGenerator(_model("float32"), "cpu")
    free = GenerationRequest(
        example_id="e1", candidate_index=0, attempt_index=0,
        prompt_text="def add(a, b):\n    return", stop_string="never generated",
        max_new_tokens=8, seed=None, decoding=DecodingConfig(strategy="greedy"),
    )
    [free_result] = generator.generate([free])
    assert free_result.stop_reason == "max_new_tokens"
    # The same prompt, stopping at text the model is known to produce.
    stopped = dataclasses.replace(free, example_id="e2", stop_string=free_result.raw_output[2:4])
    results = generator.generate([free, stopped, dataclasses.replace(free, example_id="e3")])
    assert [r.example_id for r in results] == ["e1", "e2", "e3"]
    assert results[1].stop_reason != "max_new_tokens"
    assert results[1].generated_token_count < free_result.generated_token_count
    assert results[0].raw_output == results[2].raw_output == free_result.raw_output


def test_hf_records_resolved_commit() -> None:
    """device_info records the loaded commit (the pinned revision), or None with a reason.

    transformers 5.x no longer sets model.config._commit_hash, so there the
    value is None and the reason says why.
    """
    from nep_eval.generators.hf_causal import HFCausalGenerator

    info = HFCausalGenerator(_model("float32"), "cpu").device_info()
    if info["resolved_model_commit"] is None:
        assert info["resolved_model_commit_reason"] == "model.config._commit_hash is not available"
    else:
        assert info["resolved_model_commit"] == TINY_REVISION
        assert info["resolved_model_commit_reason"] is None


@pytest.mark.parametrize("field", ["revision", "tokenizer_revision"])
@pytest.mark.parametrize("value", ["main", "71034c5", TINY_REVISION.upper()])
def test_hf_rejects_non_commit_revision(field: str, value: str) -> None:
    """A branch name, a short hash or an uppercase hash is refused before any download."""
    from nep_eval.generators.hf_causal import HFCausalGenerator

    model = dataclasses.replace(_model("float32"), **{field: value})
    with pytest.raises(ValueError, match=f"model.{field} must be a 40-character"):
        HFCausalGenerator(model, "cpu")


def test_hf_rejects_fp16_on_cpu() -> None:
    """Half precision on cpu is refused."""
    from nep_eval.generators.hf_causal import HFCausalGenerator

    with pytest.raises(ValueError):
        HFCausalGenerator(_model("float16"), "cpu")

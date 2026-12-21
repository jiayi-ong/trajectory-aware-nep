"""Tests for token encoding and batching of training examples."""

import pytest

torch = pytest.importorskip("torch")

from nep_eval.config import DecodingConfig, ModelConfig  # noqa: E402
from nep_eval.generators.base import GenerationRequest  # noqa: E402
from nep_eval.generators.trim import trim_generated  # noqa: E402
from nep_train.batches import EncodedExample, encode_example, make_batch, split_step  # noqa: E402
from train_fixtures import tiny_tokenizer  # noqa: E402

pytestmark = pytest.mark.torch

FENCE = "```"
PROMPT = "Rewrite the file.\n```python\nx = 1\n```\nNext:\n```python\n"
LABEL = "a\nc\n"
TARGET = LABEL + FENCE


def test_prompt_ids_match_generator_call() -> None:
    tok = tiny_tokenizer()
    enc = encode_example(tok, PROMPT, TARGET, [])
    gen_ids = tok([PROMPT], return_tensors="pt", padding=True, add_special_tokens=False)["input_ids"][0].tolist()
    assert enc.input_ids[: len(gen_ids)] == gen_ids


def test_masks_partition_target_tokens() -> None:
    tok = tiny_tokenizer()
    enc = encode_example(tok, PROMPT, TARGET, [(0, 2)])
    n_prompt = len(tok(PROMPT, add_special_tokens=False)["input_ids"])
    n_target = len(tok(TARGET, add_special_tokens=False)["input_ids"])
    assert len(enc.input_ids) == n_prompt + n_target
    assert sum(enc.loss_mask) == n_target
    assert all(c <= m for c, m in zip(enc.changed_mask, enc.loss_mask, strict=True))
    assert enc.loss_mask[:n_prompt] == [0] * n_prompt
    assert enc.changed_mask[:n_prompt] == [0] * n_prompt
    assert sum(enc.changed_mask) >= 1


def test_deletion_position_is_changed() -> None:
    """x = "a\\nb\\nc\\n", label = "a\\nc\\n": the "c" of the label (offset 2) is changed."""
    tok = tiny_tokenizer()
    target = "a\nc\n" + FENCE
    enc = encode_example(tok, PROMPT, target, [(2, 3)])
    n_prompt = len(tok(PROMPT, add_special_tokens=False)["input_ids"])
    offsets = tok(target, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    for i, (s, e) in enumerate(offsets):
        expected = int(s < 3 and e > 2)
        assert enc.changed_mask[n_prompt + i] == expected
    assert sum(enc.changed_mask) >= 1


def test_trim_stops_at_closing_fence() -> None:
    tok = tiny_tokenizer()
    enc = encode_example(tok, PROMPT, TARGET, [])
    n_prompt = len(tok(PROMPT, add_special_tokens=False)["input_ids"])
    ids = enc.input_ids[n_prompt:] + tok("junk\n", add_special_tokens=False)["input_ids"]
    kept, reason = trim_generated(
        ids, set(), "\n" + FENCE, PROMPT[-len(FENCE):], len(ids), tok.decode
    )
    assert tok.decode(kept) == TARGET
    assert reason == "stop_string"


def test_make_batch_right_pads() -> None:
    a = EncodedExample([1, 2, 3], [0, 1, 1], [0, 0, 1])
    b = EncodedExample([4, 5], [0, 1], [0, 0])
    batch = make_batch([a, b], pad_token_id=9, device=torch.device("cpu"))
    assert batch["input_ids"].tolist() == [[1, 2, 3], [4, 5, 9]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert batch["loss_mask"].tolist() == [[0, 1, 1], [0, 1, 0]]
    assert batch["changed_mask"].tolist() == [[0, 0, 1], [0, 0, 0]]


def test_make_batch_rejects_mismatched_mask() -> None:
    bad = EncodedExample([1, 2, 3], [0, 1], [0, 0, 0])
    with pytest.raises(AssertionError):
        make_batch([bad], pad_token_id=0, device=torch.device("cpu"))


def test_split_step_keeps_order() -> None:
    ex = [EncodedExample([i], [1], [0]) for i in range(5)]
    chunks = split_step(ex, 2)
    assert [[e.input_ids[0] for e in c] for c in chunks] == [[0, 1], [2, 3], [4]]


TINY_ID = "hf-internal-testing/tiny-random-gpt2"
TINY_REVISION = "71034c5d8bde858ff824298bdedc65515b97d2b9"


@pytest.mark.hf
def test_prompt_token_count_matches_hf_generator() -> None:
    from nep_eval.generators.hf_causal import HFCausalGenerator

    model = ModelConfig(
        backend="hf_causal", model_id=TINY_ID, revision=TINY_REVISION,
        tokenizer_id=TINY_ID, tokenizer_revision=TINY_REVISION, precision="float32",
        quantization="none",
    )
    gen = HFCausalGenerator(model, "cpu")
    gen.warm_up()
    request = GenerationRequest(
        example_id="e1", candidate_index=0, attempt_index=0,
        prompt_text=PROMPT, stop_string="\n" + FENCE,
        max_new_tokens=3, seed=None, decoding=DecodingConfig(strategy="greedy"),
    )
    [result] = gen.generate([request])
    enc = encode_example(gen.tokenizer, PROMPT, TARGET, [])
    n_target = len(gen.tokenizer(TARGET, add_special_tokens=False)["input_ids"])
    assert result.prompt_token_count == len(enc.input_ids) - n_target

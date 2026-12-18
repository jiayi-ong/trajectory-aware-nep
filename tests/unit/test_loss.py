"""Tests for the token-weighted SFT step and the validation NLL."""

import pytest

torch = pytest.importorskip("torch")

from pathlib import Path  # noqa: E402

from nep_train.batches import encode_example, make_batch  # noqa: E402
from nep_train.loss import (  # noqa: E402
    first_target_position,
    masked_nll,
    sft_step,
    target_logprobs,
    validation_nll,
)
from train_fixtures import tiny_model_dir, tiny_tokenizer  # noqa: E402

pytestmark = pytest.mark.torch

FENCE = "```"
# (prompt, target, changed spans). The last example has no changed tokens.
_EXAMPLES = [
    ("Rewrite.\n```python\nx = 1\n```\nNext:\n```python\n", "a\nc\n" + FENCE, [(2, 3)]),
    ("Edit the file.\n```python\ny = 2\n```\n```python\n", "b\nd\ne\n" + FENCE, [(0, 1)]),
    ("Go.\n```python\n", "x\n" + FENCE, [(0, 1)]),
    ("Rewrite the whole file now.\n```python\nz = 3\n```\n```python\n", "c\nc\n" + FENCE, []),
]


def _examples(indices: list[int]):  # noqa: ANN202
    tok = tiny_tokenizer()
    return [encode_example(tok, *_EXAMPLES[i]) for i in indices]


def _batch(indices: list[int]) -> dict[str, torch.Tensor]:
    tok = tiny_tokenizer()
    return make_batch(_examples(indices), tok.pad_token_id, torch.device("cpu"))


def _lora_model(tmp_path: Path):  # noqa: ANN202
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir(tmp_path), torch_dtype=torch.float32)
    torch.manual_seed(0)
    config = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    return get_peft_model(model, config)


def _scaler() -> torch.amp.GradScaler:
    return torch.amp.GradScaler("cpu", enabled=False)


def test_update_independent_of_microbatching(tmp_path: Path) -> None:
    results = []
    for split in ([[0, 1, 2, 3]], [[0, 1], [2, 3]]):
        model = _lora_model(tmp_path)
        model.train()
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
        sft_step(
            model,
            optimizer,
            _scaler(),
            [_batch(ix) for ix in split],
            max_grad_norm=1e9,
            autocast_dtype=None,
        )
        results.append([p.detach().clone() for p in model.parameters() if p.requires_grad])
    a, b = results
    max_diff = max(float((x - y).abs().max()) for x, y in zip(a, b, strict=True))
    print(f"max parameter difference: {max_diff:.3e}")
    assert any(float(x.abs().max()) > 0 for x in a)
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(a, b, strict=True))


def test_logprobs_zero_outside_target(tmp_path: Path) -> None:
    model = _lora_model(tmp_path)
    batch = _batch([0, 1, 2])
    out = target_logprobs(model, batch)
    target = batch["loss_mask"][:, 1:].bool()
    assert out.shape == target.shape
    assert torch.all(out[~target] == 0)
    assert torch.all(out[target] < 0)
    nll, count = masked_nll(model, batch)
    assert count == int(target.sum())
    assert torch.isclose(nll, -out.sum())


def test_first_target_position() -> None:
    mask = torch.tensor([[0, 0, 0, 1, 1], [0, 0, 1, 1, 0]])
    assert first_target_position(mask) == 1
    assert first_target_position(torch.zeros(2, 4, dtype=torch.long)) is None


def test_validation_groups_recombine(tmp_path: Path) -> None:
    model = _lora_model(tmp_path)
    batches = [_batch([0, 1]), _batch([2, 3])]
    result = validation_nll(model, batches, autocast_dtype=None)
    assert set(result) == {"changed", "copied", "all"}
    n_changed = sum(int(b["changed_mask"][:, 1:].sum()) for b in batches)
    n_all = sum(int(b["loss_mask"][:, 1:].sum()) for b in batches)
    n_copied = n_all - n_changed
    recombined = (result["changed"] * n_changed + result["copied"] * n_copied) / n_all
    assert recombined == pytest.approx(result["all"], abs=1e-6)
    # The "all" value must also match the training-side masked_nll.
    with torch.no_grad():
        summed = sum(float(masked_nll(model, b)[0]) for b in batches)
    assert result["all"] == pytest.approx(summed / n_all, abs=1e-5)


def test_validation_restores_mode(tmp_path: Path) -> None:
    model = _lora_model(tmp_path)
    model.train()
    validation_nll(model, [_batch([0])], autocast_dtype=None)
    assert model.training
    model.eval()
    validation_nll(model, [_batch([0])], autocast_dtype=None)
    assert not model.training


def test_validation_batch_without_changed_tokens(tmp_path: Path) -> None:
    model = _lora_model(tmp_path)
    batches = [_batch([0]), _batch([3])]
    assert int(batches[1]["changed_mask"].sum()) == 0
    result = validation_nll(model, batches, autocast_dtype=None)
    assert all(torch.isfinite(torch.tensor(v)) for v in result.values())


def test_validation_without_any_changed_token_fails(tmp_path: Path) -> None:
    model = _lora_model(tmp_path)
    with pytest.raises(AssertionError):
        validation_nll(model, [_batch([3])], autocast_dtype=None)


def test_non_finite_loss_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _lora_model(tmp_path)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    real_forward = model.forward

    def nan_forward(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        out = real_forward(*args, **kwargs)
        out.logits = out.logits * float("nan")
        return out

    monkeypatch.setattr(model, "forward", nan_forward)
    with pytest.raises(FloatingPointError):
        sft_step(model, optimizer, _scaler(), [_batch([0, 1])], max_grad_norm=1.0, autocast_dtype=None)

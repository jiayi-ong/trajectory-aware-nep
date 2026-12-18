"""Tests for the model factory, the measurement helpers and the smoke test (spec 5.7, 8)."""

import pytest

torch = pytest.importorskip("torch")

import dataclasses  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

from nep_train.config import FamilyConfig, load_family  # noqa: E402
from nep_train.measure import kv_cache_bytes, lora_trainable_parameters, time_call  # noqa: E402
from nep_train.model import (  # noqa: E402
    load_tokenizer,
    load_tokenizer_from,
    make_model_factory,
    precision_settings,
    token_counter,
)
from nep_train.paths import FamilyPaths  # noqa: E402
from nep_train.smoke import smoke_test  # noqa: E402
from nep_train.train import encode_row  # noqa: E402
from train_fixtures import TINY_REVISION, tiny_model_dir, tiny_tokenizer  # noqa: E402

pytestmark = pytest.mark.torch

QWEN = Path(__file__).parent.parent.parent / "training" / "configs" / "qwen.yaml"
FENCE = "```"


def _family(model_dir: Path, **changes: Any) -> FamilyConfig:
    family = load_family(QWEN)
    family = dataclasses.replace(
        family,
        model_id=str(model_dir),
        tokenizer_id=str(model_dir),
        revision=TINY_REVISION,
        tokenizer_revision=TINY_REVISION,
        device="cpu",
        precision="float32",
        effective_batch=4,
        microbatch=2,
        validation_interval_examples=8,
        validation_anchors=4,
        checkpoint_interval_min=1.0e9,
        lora=dataclasses.replace(family.lora, rank=4, alpha=8),
        optimizer=dataclasses.replace(family.optimizer, warmup_steps=2),
    )
    return dataclasses.replace(family, **changes)


def _rows(count: int, arm: str, prefix: str) -> list[dict[str, Any]]:
    """Hand-made rows: the first label line is changed; the second line and the fence are copied."""
    tokenizer = tiny_tokenizer()
    rows = []
    for i in range(count):
        changed_line = f"x = {i + 1}"
        prompt = f"File {i}.\n```python\nx = {i}\ny = {i}\n```\nNext:\n```python\n"
        target = f"{changed_line}\ny = {i}\n{FENCE}"
        rows.append(
            {
                "example_id": f"{prefix}{arm}{i:02d}",
                "arm": arm,
                "prompt_text": prompt,
                "target_text": target,
                "changed_spans": [[4, len(changed_line)]],
                "prompt_tokens": len(tokenizer(prompt)["input_ids"]),
                "target_tokens": len(tokenizer(target)["input_ids"]),
            }
        )
    return rows


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tiny_model_dir(tmp_path_factory.mktemp("model"))


def test_precision_settings() -> None:
    assert precision_settings("float32") == (None, False)
    assert precision_settings("bfloat16") == (torch.bfloat16, False)
    assert precision_settings("float16") == (torch.float16, True)
    with pytest.raises(ValueError):
        precision_settings("float8")


def test_load_tokenizer_is_fast_and_has_a_pad_token(model_dir: Path) -> None:
    tokenizer = load_tokenizer(_family(model_dir))
    assert tokenizer.is_fast
    assert tokenizer.pad_token_id is not None


def test_load_tokenizer_from_a_folder_sets_a_missing_pad_token_to_eos(tmp_path: Path) -> None:
    from transformers import PreTrainedTokenizerFast

    no_pad = PreTrainedTokenizerFast(tokenizer_object=tiny_tokenizer().backend_tokenizer, eos_token="<pad>")
    assert no_pad.pad_token is None
    no_pad.save_pretrained(tmp_path / "tokenizer")
    tokenizer = load_tokenizer_from(str(tmp_path / "tokenizer"), None)
    assert tokenizer.is_fast and tokenizer.pad_token == tokenizer.eos_token == "<pad>"


def test_token_counter_leaves_out_special_tokens() -> None:
    from tokenizers import processors

    tokenizer = tiny_tokenizer()
    pad = tokenizer.pad_token_id
    # A tokenizer that adds a special token in front of every text, as many real ones add BOS.
    tokenizer.backend_tokenizer.post_processor = processors.TemplateProcessing(
        single="<pad> $A", special_tokens=[("<pad>", pad)]
    )
    text = "x = 1\ny = 2\n"
    assert len(tokenizer(text)["input_ids"]) == len(tokenizer(text, add_special_tokens=False)["input_ids"]) + 1
    assert token_counter(tokenizer)(text) == len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _lora_a(model: Any) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters() if "lora_A" in n}


def test_lora_seed_changes_init_only_by_seed(model_dir: Path) -> None:
    make_model = make_model_factory(_family(model_dir))
    same_a, same_b, other = _lora_a(make_model(3)), _lora_a(make_model(3)), _lora_a(make_model(4))
    assert same_a.keys() == same_b.keys() == other.keys() and same_a
    assert all(torch.equal(same_a[name], same_b[name]) for name in same_a)
    assert any(not torch.equal(same_a[name], other[name]) for name in same_a)


def test_factory_returns_trainable_float32_adapters_on_the_device(model_dir: Path) -> None:
    family = _family(model_dir)
    model = make_model_factory(family)(0)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all(p.dtype == torch.float32 for p in trainable)
    assert next(model.parameters()).device == torch.device(family.device)
    assert model.get_base_model().config.use_cache is False


def test_bfloat16_factory_keeps_adapters_in_float32(model_dir: Path) -> None:
    model = make_model_factory(_family(model_dir, precision="bfloat16"))(0)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(p.dtype == torch.float32 for p in trainable.values())
    frozen = [p for p in model.parameters() if not p.requires_grad]
    assert frozen and all(p.dtype == torch.bfloat16 for p in frozen)


def test_time_call_returns_one_duration_per_repeat() -> None:
    calls: list[int] = []
    seconds = time_call(lambda: calls.append(1), device=torch.device("cpu"), warmup=2, repeats=3)
    assert len(seconds) == 3 and len(calls) == 5 and all(s >= 0 for s in seconds)


def test_kv_cache_bytes_follows_eq_e1_3() -> None:
    config = type("C", (), {"num_hidden_layers": 2, "num_key_value_heads": 2, "num_attention_heads": 4, "hidden_size": 32})()
    # 2 x layers x kv heads x head size (32 / 4 = 8) x bytes x batch x length
    assert kv_cache_bytes(config, batch=1, length=10, bytes_per_value=2) == 2 * 2 * 2 * 8 * 2 * 1 * 10


def test_lora_trainable_parameters_matches_the_real_count(model_dir: Path) -> None:
    family = _family(model_dir)
    model = make_model_factory(family)(0)
    actual = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert lora_trainable_parameters(model, rank=family.lora.rank, targets=family.lora.targets) == actual


def test_smoke_test_on_tiny_model(model_dir: Path, tmp_path: Path) -> None:
    family = _family(model_dir)
    rows = _rows(12, "A", "t-") + _rows(12, "B", "t-")
    validation_rows = _rows(3, "A", "v-") + _rows(3, "B", "v-")
    paths = FamilyPaths(tmp_path / "storage", tmp_path / "local", family.family)
    out = smoke_test(
        family,
        make_model_factory(family),
        load_tokenizer(family),
        rows,
        validation_rows,
        paths,
        measure_steps=3,
        scoring_tokens=100,
    )
    assert out["longest_example_finite"] is True
    assert out["stop_resume_ok"] is True
    assert out["examples_per_hour"] > 0
    assert out["train_seconds_per_example"] > 0 and out["validation_seconds_per_example"] > 0
    assert out["peak_reserved_gb"] == 0.0 and out["gpu_total_gb"] == 0.0  # CPU
    # 2 layers x 2 kv heads x head size 8 x 2 (keys and values) x 2 bytes x 100 tokens
    assert out["kv_cache_gb_per_sequence"] == pytest.approx(2 * 2 * 2 * 8 * 2 * 100 / 1e9)
    assert out["lora_parameters"] > 0 and out["elapsed_hours"] > 0
    expected = 3600 / (
        out["train_seconds_per_example"]
        + out["validation_seconds_per_example"] * family.validation_anchors / family.validation_interval_examples
    )
    assert out["examples_per_hour"] == pytest.approx(expected)
    metrics = (paths.storage_root / "smoke" / family.family / "runs" / "smoke" / "metrics.jsonl").read_text()
    assert [json.loads(line)["step"] for line in metrics.splitlines()] == [0, 1, 2]


def test_smoke_test_reruns_afresh(model_dir: Path, tmp_path: Path) -> None:
    family = _family(model_dir)
    rows = _rows(12, "A", "t-") + _rows(12, "B", "t-")
    validation_rows = _rows(3, "A", "v-") + _rows(3, "B", "v-")
    paths = FamilyPaths(tmp_path / "storage", tmp_path / "local", family.family)
    args = (family, make_model_factory(family), load_tokenizer(family), rows, validation_rows, paths)
    smoke_test(*args, measure_steps=1, scoring_tokens=10)
    again = smoke_test(*args, measure_steps=1, scoring_tokens=10)
    assert again["stop_resume_ok"] is True


def test_make_optimizer_covers_only_trainable_parameters(model_dir: Path) -> None:
    from nep_train.train import make_optimizer

    family = _family(model_dir)
    model = make_model_factory(family)(0)
    optimizer = make_optimizer(model, family, 0.5)
    params = [p for group in optimizer.param_groups for p in group["params"]]
    assert {id(p) for p in params} == {id(p) for p in model.parameters() if p.requires_grad}
    assert optimizer.param_groups[0]["lr"] == 0.5


def _with_texts(row: dict[str, Any], prompt: str, extra_target_lines: int = 0) -> dict[str, Any]:
    """The row with another prompt and, optionally, more copied target lines; token counts recomputed."""
    tokenizer = tiny_tokenizer()
    lines = row["target_text"].split("\n")
    target = "\n".join(lines[:-1] + [f"w = {j}" for j in range(extra_target_lines)] + lines[-1:])
    return {
        **row,
        "prompt_text": prompt,
        "target_text": target,
        "prompt_tokens": len(tokenizer(prompt)["input_ids"]),
        "target_tokens": len(tokenizer(target)["input_ids"]),
    }


def _real_ids(batch: dict[str, Any]) -> list[list[int]]:
    """The token ids of each row of a batch, without the right padding."""
    return [ids[mask.bool()].tolist() for ids, mask in zip(batch["input_ids"], batch["attention_mask"], strict=True)]


@pytest.mark.parametrize("microbatch", [1, 2])
def test_memory_probes_use_the_worst_microbatch_and_each_full_validation_set(
    model_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, microbatch: int
) -> None:
    import nep_train.smoke as smoke_module

    family = _family(model_dir, microbatch=microbatch)
    tokenizer = load_tokenizer(family)
    rows = _rows(12, "A", "t-") + _rows(12, "B", "t-")
    # The widest row has a long prompt, another row the shortest prompt, a third the longest target.
    rows[3] = _with_texts(rows[3], "File 3.\n```python\n" + "z = 0\n" * 30 + "```\nNext:\n```python\n")
    rows[17] = _with_texts(rows[17], "Go.\n```python\n")
    rows[20] = _with_texts(rows[20], rows[20]["prompt_text"], extra_target_lines=8)
    longest = max(rows, key=lambda r: r["prompt_tokens"] + r["target_tokens"])
    shortest_prompt = min(rows, key=lambda r: r["prompt_tokens"])
    most_target = max(rows, key=lambda r: r["target_tokens"])
    assert (longest, shortest_prompt, most_target) == (rows[3], rows[17], rows[20])
    # Reversed, so the probe must keep the order it is given within each arm, as train_run does.
    validation_rows = list(reversed(_rows(3, "A", "v-") + _rows(3, "B", "v-")))

    sft_batches: list[list[list[list[int]]]] = []
    validated: list[list[list[int]]] = []
    real_sft, real_validate = smoke_module.sft_step, smoke_module.validate

    def spy_sft(model: Any, opt: Any, scaler: Any, microbatches: list[Any], **kw: Any) -> Any:
        sft_batches.append([_real_ids(mb) for mb in microbatches])
        return real_sft(model, opt, scaler, microbatches, **kw)

    def spy_validate(model: Any, examples: list[Any], *args: Any) -> Any:
        validated.append([example.input_ids for example in examples])
        return real_validate(model, examples, *args)

    monkeypatch.setattr(smoke_module, "sft_step", spy_sft)
    monkeypatch.setattr(smoke_module, "validate", spy_validate)
    paths = FamilyPaths(tmp_path / "storage", tmp_path / "local", family.family)
    smoke_test(
        family, make_model_factory(family), tokenizer, rows, validation_rows, paths,
        measure_steps=2, scoring_tokens=10,
    )

    def ids(row: dict[str, Any]) -> list[int]:
        return encode_row(tokenizer, row).input_ids

    # Training probe: the longest row padded with (microbatch - 1) copies of the shortest prompt,
    # then the longest target with the same companions.
    companions = [ids(shortest_prompt)] * (family.microbatch - 1)
    assert sft_batches[0] == [[ids(longest), *companions], [ids(most_target), *companions]]
    # Validation probe: each arm's full validation set, once, in the given row order.
    assert validated == [
        [ids(row) for row in validation_rows if row["arm"] == arm] for arm in family.arms
    ]


def test_smoke_test_needs_arm_a_validation_rows(model_dir: Path, tmp_path: Path) -> None:
    family = _family(model_dir)
    rows = _rows(12, "A", "t-") + _rows(12, "B", "t-")
    paths = FamilyPaths(tmp_path / "storage", tmp_path / "local", family.family)
    with pytest.raises(AssertionError, match="arm A validation rows"):
        smoke_test(
            family, make_model_factory(family), load_tokenizer(family), rows, _rows(3, "B", "v-"), paths,
            measure_steps=1, scoring_tokens=10,
        )

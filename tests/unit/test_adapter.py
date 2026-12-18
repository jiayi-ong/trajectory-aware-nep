"""Tests for loading a checksum-pinned LoRA adapter (spec 9)."""

import dataclasses
from pathlib import Path

import pytest

from nep_eval.anchors import build_schedule
from nep_eval.config import InferenceConfig, ModelConfig, load_config
from nep_eval.data import file_sha256
from nep_eval.generators.adapter import adapter_sha256
from nep_eval.inference.fingerprint import compute_fingerprint, fingerprint_inputs
from nep_eval.inference.inputs import check_config, load_selected
from test_inference import make_config

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"

# Fingerprint of evaluation/configs/inference/ci.yaml (paths as written in the
# YAML, fixture file shas, full schedule), computed before adapter fields existed.
CI_FINGERPRINT = "42e060bd264469d9d88daf2300c1285c4a51d311b5ca1c26ceeed2bf804d6c87"


def _with_model(config: InferenceConfig, **changes: object) -> InferenceConfig:
    return dataclasses.replace(config, model=dataclasses.replace(config.model, **changes))


def _write(folder: Path, files: dict[str, bytes]) -> None:
    for name, content in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def test_adapter_sha_ignores_file_order_and_sees_content(tmp_path: Path) -> None:
    files = {"adapter_config.json": b"{}", "adapter_model.safetensors": b"abc", "sub/x.txt": b"x"}
    _write(tmp_path / "a", files)
    _write(tmp_path / "b", dict(reversed(list(files.items()))))
    assert adapter_sha256(tmp_path / "a") == adapter_sha256(tmp_path / "b")
    (tmp_path / "b" / "adapter_model.safetensors").write_bytes(b"abd")
    assert adapter_sha256(tmp_path / "a") != adapter_sha256(tmp_path / "b")


def test_check_config_refuses_half_set_adapter(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    for changes in ({"adapter_path": "x"}, {"adapter_sha256": "0" * 64}):
        with pytest.raises(ValueError, match="adapter_path.*adapter_sha256"):
            check_config(_with_model(cfg, **changes))


def test_check_config_refuses_adapter_with_quantization_or_dummy(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    adapter = {"adapter_path": "x", "adapter_sha256": "0" * 64}
    with pytest.raises(ValueError, match="dummy"):
        check_config(_with_model(cfg, **adapter))
    hf = _with_model(cfg, backend="hf_causal", quantization="4bit", **adapter)
    with pytest.raises(ValueError, match="quantization"):
        check_config(hf)


def _ci_inputs() -> tuple[InferenceConfig, list]:
    config = load_config(REPO / "evaluation/configs/inference/ci.yaml", InferenceConfig)
    resolved = dataclasses.replace(
        config, dataset_path=str(FIXTURES / config.dataset_path),
        manifest_path=str(FIXTURES / config.manifest_path))
    schedule = build_schedule(load_selected(resolved), config.context_cap, config.num_candidates)
    return config, schedule


def _ci_fingerprint(config: InferenceConfig, schedule: list) -> str:
    return compute_fingerprint(
        config, file_sha256(FIXTURES / config.dataset_path),
        file_sha256(FIXTURES / config.manifest_path), schedule,
        file_sha256(FIXTURES / "dummy_outputs.jsonl"))


def test_existing_fingerprint_unchanged() -> None:
    config, schedule = _ci_inputs()
    assert _ci_fingerprint(config, schedule) == CI_FINGERPRINT


def test_example_ids_sha_enters_fingerprint_only_when_set() -> None:
    config, schedule = _ci_inputs()
    resolved = dataclasses.replace(
        config, dataset_path=str(FIXTURES / config.dataset_path),
        manifest_path=str(FIXTURES / config.manifest_path))
    inputs = fingerprint_inputs(resolved, "d", "m", schedule, None)
    assert "example_ids_sha" not in inputs
    with_ids = fingerprint_inputs(resolved, "d", "m", schedule, None, example_ids_sha="a" * 64)
    assert with_ids["example_ids_sha"] == "a" * 64
    other = compute_fingerprint(resolved, "d", "m", schedule, None, example_ids_sha="b" * 64)
    assert other != compute_fingerprint(resolved, "d", "m", schedule, None, example_ids_sha="a" * 64)
    assert other != compute_fingerprint(resolved, "d", "m", schedule, None)


def test_adapter_sha_enters_fingerprint_and_path_does_not() -> None:
    config, schedule = _ci_inputs()
    a = _ci_fingerprint(_with_model(config, adapter_path="/colab/a", adapter_sha256="1" * 64), schedule)
    b = _ci_fingerprint(_with_model(config, adapter_path="/gcp/b", adapter_sha256="1" * 64), schedule)
    c = _ci_fingerprint(_with_model(config, adapter_path="/colab/a", adapter_sha256="2" * 64), schedule)
    assert a == b
    assert a != c
    assert a != CI_FINGERPRINT


@pytest.mark.torch
def test_generator_refuses_checksum_mismatch(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from nep_eval.generators.hf_causal import HFCausalGenerator

    _write(tmp_path / "adapter", {"adapter_config.json": b"{}"})
    model = ModelConfig(
        backend="hf_causal", model_id="not-downloaded", revision="0" * 40,
        tokenizer_id="not-downloaded", tokenizer_revision="0" * 40, precision="float32",
        quantization="none", adapter_path=str(tmp_path / "adapter"), adapter_sha256="0" * 64)
    with pytest.raises(ValueError, match="adapter checksum mismatch"):
        HFCausalGenerator(model, "cpu")


@pytest.mark.torch
def test_generator_loads_an_adapter_that_changes_the_model_and_refuses_one_left_at_zero(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from nep_eval.generators.hf_causal import HFCausalGenerator
    from train_fixtures import TINY_REVISION, tiny_model_dir

    model_dir = tiny_model_dir(tmp_path)

    def save_adapter(folder: Path, lora_b: float) -> Path:
        """Saves a LoRA adapter whose B weights all equal `lora_b`; 0 is the untrained state."""
        peft_model = get_peft_model(
            AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32),
            LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
        with torch.no_grad():
            for name, weight in peft_model.named_parameters():
                if "lora_B" in name:
                    weight.fill_(lora_b)
        peft_model.save_pretrained(folder)
        return folder

    def config(adapter: Path | None) -> ModelConfig:
        return ModelConfig(
            backend="hf_causal", model_id=str(model_dir), revision=TINY_REVISION, tokenizer_id=str(model_dir),
            tokenizer_revision=TINY_REVISION, precision="float32", quantization="none",
            adapter_path=None if adapter is None else str(adapter),
            adapter_sha256=None if adapter is None else adapter_sha256(adapter))

    # LoRA B starts at zero, so an adapter whose B is all zeros leaves the base model unchanged.
    with pytest.raises(ValueError, match="all zero"):
        HFCausalGenerator(config(save_adapter(tmp_path / "untrained", 0.0)), "cpu")

    trained = HFCausalGenerator(config(save_adapter(tmp_path / "trained", 0.1)), "cpu")
    base = HFCausalGenerator(config(None), "cpu")
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        assert not torch.allclose(trained.model(ids).logits, base.model(ids).logits)

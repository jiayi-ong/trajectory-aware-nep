"""Tests for checkpoints, run identity, verified copies and log truncation."""

import pytest

torch = pytest.importorskip("torch")

import dataclasses  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from nep_train.artifacts import (  # noqa: E402
    append_json,
    copy_run,
    is_complete_checkpoint,
    latest_checkpoint,
    mark_checkpoint,
    write_json,
)
from nep_train.checkpoint import (  # noqa: E402
    RunIdentityError,
    TrainState,
    append_segment,
    check_identity,
    identity_config,
    load_checkpoint,
    run_identity,
    save_checkpoint,
    truncate_log,
    write_identity,
)
from nep_train.config import load_family  # noqa: E402
from nep_train.paths import FamilyPaths  # noqa: E402
from train_fixtures import tiny_model_dir  # noqa: E402

pytestmark = pytest.mark.torch

QWEN = Path(__file__).parent.parent.parent / "training" / "configs" / "qwen.yaml"


def _fake_checkpoint(root: Path, step: int, complete: bool = True) -> Path:
    path = root / f"checkpoint-{step}"
    write_json(path / "state.json", {"step": step})
    if complete:
        mark_checkpoint(path)
    return path


def _setup(tmp_path: Path):  # noqa: ANN202
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir(tmp_path), torch_dtype=torch.float32)
    torch.manual_seed(0)
    model = get_peft_model(
        model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "v_proj"])
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.1)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    return model, optimizer, scaler


def _lora_weights(model) -> dict[str, torch.Tensor]:  # noqa: ANN001
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def _state(step: int) -> TrainState:
    return TrainState(step=step, examples_seen=step * 4, skipped_steps=0, elapsed_seconds=1.5, budget_examples=100)


def _train_step(model, optimizer) -> None:  # noqa: ANN001
    ids = torch.randint(0, 100, (2, 8))
    model(input_ids=ids, labels=ids).loss.backward()
    optimizer.step()
    optimizer.zero_grad()


def test_latest_checkpoint_skips_incomplete(tmp_path: Path) -> None:
    _fake_checkpoint(tmp_path, 9)
    _fake_checkpoint(tmp_path, 10, complete=False)
    assert latest_checkpoint(tmp_path) == tmp_path / "checkpoint-9"
    _fake_checkpoint(tmp_path, 10)
    assert latest_checkpoint(tmp_path) == tmp_path / "checkpoint-10"  # integer sort, not text


def test_tampered_checkpoint_is_not_complete(tmp_path: Path) -> None:
    path = _fake_checkpoint(tmp_path, 1)
    assert is_complete_checkpoint(path)
    (path / "state.json").write_text("{}", encoding="utf-8")
    assert not is_complete_checkpoint(path)


def test_save_keeps_two_newest(tmp_path: Path) -> None:
    model, optimizer, scaler = _setup(tmp_path)
    run = tmp_path / "run"
    for step in (1, 2, 3):
        save_checkpoint(run, model, optimizer, scaler, _state(step))
    assert sorted(p.name for p in run.glob("checkpoint-*")) == ["checkpoint-2", "checkpoint-3"]


def test_save_removes_interrupted_older_folder(tmp_path: Path) -> None:
    model, optimizer, scaler = _setup(tmp_path)
    run = tmp_path / "run"
    _fake_checkpoint(run, 1, complete=False)
    save_checkpoint(run, model, optimizer, scaler, _state(2))
    assert [p.name for p in run.glob("checkpoint-*")] == ["checkpoint-2"]


def test_save_load_round_trip_restores_weights_and_rng(tmp_path: Path) -> None:
    model, optimizer, scaler = _setup(tmp_path)
    _train_step(model, optimizer)  # gives the optimizer a non-empty state
    path = save_checkpoint(tmp_path / "run", model, optimizer, scaler, _state(5))
    saved_weights = _lora_weights(model)
    saved_opt = {k: {n: v.clone() for n, v in e.items()} for k, e in optimizer.state_dict()["state"].items()}
    assert saved_opt
    expected_draws = (random.random(), np.random.rand(), torch.rand(1).item())
    # The draws above come from the saved state. The step below moves every stream on.
    _train_step(model, optimizer)
    assert any(not torch.equal(saved_weights[n], w) for n, w in _lora_weights(model).items())
    state = load_checkpoint(path, model, optimizer, scaler)
    assert state == _state(5)
    loaded_opt = optimizer.state_dict()["state"]
    assert loaded_opt.keys() == saved_opt.keys()
    for key, entry in saved_opt.items():
        for name, value in entry.items():
            assert torch.equal(value, loaded_opt[key][name])
    for name, weight in _lora_weights(model).items():
        assert torch.equal(saved_weights[name], weight)
    assert (random.random(), np.random.rand(), torch.rand(1).item()) == expected_draws


def test_load_checkpoint_refuses_adapter_weights_the_model_lacks(tmp_path: Path) -> None:
    from safetensors.torch import load_file, save_file

    model, optimizer, scaler = _setup(tmp_path)
    path = save_checkpoint(tmp_path / "run", model, optimizer, scaler, _state(1))
    weights = load_file(str(path / "adapter" / "adapter_model.safetensors"))
    # The tiny model has 2 layers, so a layer-9 weight has no place in it. PEFT itself only warns.
    weights["base_model.model.model.layers.9.self_attn.q_proj.lora_A.weight"] = torch.zeros(4, 32)
    save_file(weights, str(path / "adapter" / "adapter_model.safetensors"))
    with pytest.raises(AssertionError, match="layers.9"):
        load_checkpoint(path, model, optimizer, scaler)


def test_precision_mismatch_named(tmp_path: Path) -> None:
    write_identity(tmp_path, "abc", "bfloat16")
    with pytest.raises(RunIdentityError, match="precision"):
        check_identity(tmp_path, "abc", "float16")


def test_identity_mismatch_refused(tmp_path: Path) -> None:
    write_identity(tmp_path, "abc", "bfloat16")
    check_identity(tmp_path, "abc", "bfloat16")
    with pytest.raises(RunIdentityError, match="identity"):
        check_identity(tmp_path, "xyz", "bfloat16")


def test_budget_change_keeps_identity() -> None:
    family = load_family(QWEN)
    bigger = dataclasses.replace(family, budget=dataclasses.replace(family.budget, gpu_hours=99.0))
    assert bigger != family
    one = run_identity(identity_config(family, "A", 0, 1e-4), "t", "o", "c")
    two = run_identity(identity_config(bigger, "A", 0, 1e-4), "t", "o", "c")
    assert one == two
    assert one != run_identity(identity_config(family, "A", 1, 1e-4), "t", "o", "c")


def test_copy_run_skips_incomplete_checkpoint_and_verifies(tmp_path: Path) -> None:
    source, destination = tmp_path / "local", tmp_path / "storage"
    write_json(source / "config.json", {"a": 1})
    _fake_checkpoint(source, 1)
    _fake_checkpoint(source, 2, complete=False)
    copy_run(source, destination)
    assert (destination / "config.json").exists()
    assert is_complete_checkpoint(destination / "checkpoint-1")
    assert not (destination / "checkpoint-2").exists()
    assert not list(destination.rglob("*.tmp"))
    with pytest.raises(ValueError):
        copy_run(source, source / "inside")


def test_copy_run_prunes_checkpoints_gone_from_source(tmp_path: Path) -> None:
    source, destination = tmp_path / "local", tmp_path / "storage"
    _fake_checkpoint(source, 1)
    _fake_checkpoint(source, 2)
    copy_run(source, destination)
    shutil.rmtree(source / "checkpoint-1")
    _fake_checkpoint(source, 3)
    copy_run(source, destination)
    assert sorted(p.name for p in destination.glob("checkpoint-*")) == ["checkpoint-2", "checkpoint-3"]


def test_truncate_log_drops_later_steps(tmp_path: Path) -> None:
    log = tmp_path / "metrics.jsonl"
    for step in (1, 2, 3, 4):
        append_json(log, {"step": step})
    assert truncate_log(log, 2) == 2
    assert log.read_text(encoding="utf-8").count("\n") == 2
    append_json(log, {"loss": 1.0})
    with pytest.raises(AssertionError):
        truncate_log(log, 2)


def test_append_segment_builds_a_list(tmp_path: Path) -> None:
    append_segment(tmp_path, {"gpu": "T4"})
    append_segment(tmp_path, {"gpu": "L4"})
    from nep_train.artifacts import load_json

    assert load_json(tmp_path / "environment.json") == [{"gpu": "T4"}, {"gpu": "L4"}]


def test_family_paths_create_nothing(tmp_path: Path) -> None:
    paths = FamilyPaths(tmp_path / "s", tmp_path / "l", "qwen")
    assert paths.runs_dir == tmp_path / "s" / "qwen" / "runs"
    assert paths.local_runs_dir == tmp_path / "l" / "qwen" / "runs"
    assert paths.scoring_complete == tmp_path / "s" / "qwen" / "scoring_complete.json"
    assert not (tmp_path / "s").exists()


def test_copy_run_from_empty_source_keeps_storage(tmp_path: Path) -> None:
    source, destination = tmp_path / "local", tmp_path / "storage"
    source.mkdir()
    _fake_checkpoint(destination, 1)
    _fake_checkpoint(destination, 2)
    copy_run(source, destination)
    assert sorted(p.name for p in destination.glob("checkpoint-*")) == ["checkpoint-1", "checkpoint-2"]


def test_truncate_log_drops_torn_last_line(tmp_path: Path) -> None:
    log = tmp_path / "metrics.jsonl"
    log.write_text('{"step": 1}\n{"step": 2}\n{"step": 3, "lo', encoding="utf-8")
    assert truncate_log(log, 5) == 1
    assert log.read_text(encoding="utf-8") == '{"step": 1}\n{"step": 2}\n'


def test_truncate_log_raises_on_bad_middle_line(tmp_path: Path) -> None:
    log = tmp_path / "metrics.jsonl"
    log.write_text('{"step": 1}\nnot json\n{"step": 3}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        truncate_log(log, 5)

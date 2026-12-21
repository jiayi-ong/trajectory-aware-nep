"""Tests for the data order and the resumable training loop (spec 5.4, 5.7, 7 and 8)."""

import pytest

torch = pytest.importorskip("torch")

import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
from collections.abc import Callable  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

import nep_train.train as train_module  # noqa: E402
from nep_eval.generators.adapter import adapter_sha256  # noqa: E402
from nep_train.artifacts import append_json, is_complete_checkpoint, load_json, write_json  # noqa: E402
from nep_train.checkpoint import RunIdentityError  # noqa: E402
from nep_train.config import FamilyConfig, load_family  # noqa: E402
from nep_train.loss import sft_step as real_sft_step  # noqa: E402
from nep_train.paths import FamilyPaths  # noqa: E402
from nep_train.plan import RunSpec  # noqa: E402
from nep_train.train import data_order, lr_at, train_run  # noqa: E402
from train_fixtures import tiny_model_dir, tiny_tokenizer  # noqa: E402

pytestmark = pytest.mark.torch

QWEN = Path(__file__).parent.parent.parent / "training" / "configs" / "qwen.yaml"
FENCE = "```"
LR = 1.0e-3
RUN = RunSpec("qwen-A-s0", "qwen", "A", 0, LR, 24)  # 6 steps of 4 over 12 rows: two passes


class _Disconnect(Exception):
    """Stands in for a session that dies in the middle of a step."""


@dataclasses.dataclass
class _Setup:
    tokenizer: Any
    make_model: Callable[[int], Any]
    rows: dict[str, dict[str, Any]]
    validation_rows: list[dict[str, Any]]


def _rows(count: int, prefix: str) -> list[dict[str, Any]]:
    """Hand-made rows: the first label line is changed, the second line and the fence are copied."""
    rows = []
    for i in range(count):
        changed_line = f"x = {i + 1}"
        target = f"{changed_line}\ny = {i}\n{FENCE}"
        rows.append(
            {
                "example_id": f"{prefix}{i:02d}",
                "prompt_text": f"File {i}.\n```python\nx = {i}\ny = {i}\n```\nNext:\n```python\n",
                "target_text": target,
                "changed_spans": [[4, len(changed_line)]],
            }
        )
    return rows


def _family(**changes: Any) -> FamilyConfig:
    family = load_family(QWEN)
    family = dataclasses.replace(
        family,
        device="cpu",
        precision="float32",
        effective_batch=4,
        microbatch=2,
        validation_interval_examples=8,
        checkpoint_interval_min=1.0e9,  # no time-based checkpoint unless a test asks for one
        lora=dataclasses.replace(family.lora, rank=4, alpha=8),
        optimizer=dataclasses.replace(family.optimizer, warmup_steps=2),
    )
    return dataclasses.replace(family, **changes)


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> _Setup:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model_dir = tiny_model_dir(tmp_path_factory.mktemp("model"))
    lora = _family().lora

    def make_model(seed: int) -> Any:
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
        torch.manual_seed(seed)
        config = LoraConfig(
            r=lora.rank, lora_alpha=lora.alpha, lora_dropout=lora.dropout, target_modules=lora.targets
        )
        return get_peft_model(model, config)

    rows = {row["example_id"]: row for row in _rows(12, "train-")}
    return _Setup(tiny_tokenizer(), make_model, rows, _rows(3, "val-"))


def _paths(root: Path) -> FamilyPaths:
    return FamilyPaths(root / "storage", root / "local", "qwen")


def _call(
    setup: _Setup,
    paths: FamilyPaths,
    spec: RunSpec,
    *,
    family: FamilyConfig | None = None,
    commit: str = "commit-1",
    make_model: Callable[[int], Any] | None = None,
    stop_after_steps: int | None = None,
) -> str:
    return train_run(
        spec,
        family or _family(),
        setup.rows,
        setup.validation_rows,
        make_model or setup.make_model,
        setup.tokenizer,
        paths,
        "table-sha",
        commit,
        {"platform": "test"},
        stop_after_steps=stop_after_steps,
        clock=itertools.count().__next__,  # advances by one "second" per call
    )


def _count_steps(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Wraps the real SFT step so a test can count how many steps a call trains."""
    calls: list[int] = []

    def counted(*args: Any, **kwargs: Any) -> dict[str, float]:
        calls.append(1)
        return real_sft_step(*args, **kwargs)

    monkeypatch.setattr(train_module, "sft_step", counted)
    return calls


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _adapter(paths: FamilyPaths, run_id: str) -> dict[str, torch.Tensor]:
    return load_file(str(paths.runs_dir / run_id / "final" / "adapter" / "adapter_model.safetensors"))


def _assert_same_adapter(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> None:
    assert a and a.keys() == b.keys()
    for name in a:
        assert torch.equal(a[name], b[name]), name
    # LoRA B starts at zero, so a non-zero B shows that training changed the weights.
    assert any(float(t.abs().max()) > 0 for name, t in a.items() if "lora_B" in name)


def _hashes(folder: Path) -> dict[str, str]:
    return {
        path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in folder.rglob("*")
        if path.is_file()
    }


def _checkpoints(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.glob("checkpoint-*"))


@pytest.fixture(scope="module")
def reference(tmp_path_factory: pytest.TempPathFactory, setup: _Setup) -> dict[str, torch.Tensor]:
    """The final adapter of RUN trained in one call, with no interruption."""
    paths = _paths(tmp_path_factory.mktemp("reference"))
    assert _call(setup, paths, RUN) == "finished"
    return _adapter(paths, RUN.run_id)


def _assert_complete_run_folder(run: Path, setup: _Setup) -> None:
    """Checks the spec 7 run folder of RUN after it finished, with fresh logs."""
    for name in ("config.json", "environment.json", "order.json", "identity.json", "finished.json"):
        assert (run / name).is_file(), name
    assert (run / "final" / "adapter_sha256.txt").is_file()
    assert load_json(run / "config.json")["spec"]["run_id"] == RUN.run_id
    assert load_json(run / "order.json") == data_order(sorted(setup.rows), RUN.seed, 2)
    assert _checkpoints(run) == ["checkpoint-6"]
    assert is_complete_checkpoint(run / "checkpoint-6")
    assert [m["step"] for m in _read_jsonl(run / "metrics.jsonl")] == [0, 1, 2, 3, 4, 5]
    assert [v["step"] for v in _read_jsonl(run / "validation.jsonl")] == [1, 3, 5]


def test_data_order_passes_and_determinism() -> None:
    ids = [f"e{i:02d}" for i in range(12)]
    order = data_order(ids, 0, 2)
    assert set(order) == {"seed", "passes", "pass_seeds", "anchor_ids"}
    assert order["pass_seeds"] == [0, [0, 1]]
    first, second = order["anchor_ids"][:12], order["anchor_ids"][12:]
    assert sorted(first) == sorted(second) == ids
    assert first != second
    assert first == np.random.default_rng(0).permutation(ids).tolist()
    assert second == np.random.default_rng([0, 1]).permutation(ids).tolist()
    assert data_order(list(reversed(ids)), 0, 2) == order  # arrival order does not matter
    assert data_order(ids, 1, 2) != order
    assert data_order(ids, 0, 1)["anchor_ids"] == first  # fewer passes read a prefix


def test_lr_warmup_then_constant() -> None:
    assert lr_at(0, 1.0, 4) == 0.25
    assert lr_at(2, 1.0, 4) == 0.75
    assert lr_at(3, 1.0, 4) == 1.0
    assert lr_at(100, 1.0, 4) == 1.0


def test_interrupted_run_is_bitwise_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setup: _Setup
) -> None:
    x, y = _paths(tmp_path / "x"), _paths(tmp_path / "y")
    assert _call(setup, x, RUN) == "finished"
    assert _call(setup, y, RUN, stop_after_steps=3) == "stopped"
    assert _checkpoints(y.runs_dir / RUN.run_id) == ["checkpoint-3"]
    shutil.rmtree(y.local_runs_dir / RUN.run_id)  # the session's local disk is gone
    calls = _count_steps(monkeypatch)
    assert _call(setup, y, RUN) == "finished"
    assert len(calls) == 3  # resumed at step 3, not restarted

    _assert_same_adapter(_adapter(x, RUN.run_id), _adapter(y, RUN.run_id))
    x_metrics = _read_jsonl(x.runs_dir / RUN.run_id / "metrics.jsonl")
    y_metrics = _read_jsonl(y.runs_dir / RUN.run_id / "metrics.jsonl")
    assert [m["step"] for m in y_metrics] == [0, 1, 2, 3, 4, 5]
    assert [m["first_position"] for m in y_metrics] == [0, 4, 8, 12, 16, 20]
    assert [m["train_nll"] for m in x_metrics] == [m["train_nll"] for m in y_metrics]

    run = x.runs_dir / RUN.run_id
    assert _checkpoints(run) == ["checkpoint-6"]  # the interval never came due: only the end
    finished = load_json(run / "finished.json")
    assert finished["steps"] == 6 and finished["examples_seen"] == 24 and finished["skipped_steps"] == 0
    assert set(finished) == {"steps", "examples_seen", "elapsed_seconds", "plateaued", "skipped_steps"}
    sha = (run / "final" / "adapter_sha256.txt").read_text(encoding="utf-8")
    assert sha == adapter_sha256(run / "final" / "adapter")
    assert len(load_json(y.runs_dir / RUN.run_id / "environment.json")) == 2


def test_resume_drops_log_lines_after_checkpoint(tmp_path: Path, setup: _Setup) -> None:
    paths = _paths(tmp_path)
    assert _call(setup, paths, RUN, stop_after_steps=3) == "stopped"
    run = paths.runs_dir / RUN.run_id
    # A later save that died mid-copy leaves storage logs ahead of its newest complete checkpoint.
    fake = {"step": 5, "examples_seen": 24, "changed": -1.0, "copied": -1.0, "all": -1.0}
    append_json(run / "validation.jsonl", fake)
    append_json(run / "metrics.jsonl", {"step": 3, "fake": True})
    assert _call(setup, paths, RUN) == "finished"
    metrics = _read_jsonl(run / "metrics.jsonl")
    validation = _read_jsonl(run / "validation.jsonl")
    assert [m["step"] for m in metrics] == [0, 1, 2, 3, 4, 5]
    assert not any("fake" in m for m in metrics)
    # Validation every 8 examples: after steps 1, 3 and 5 (5 is also the final step).
    assert [v["step"] for v in validation] == [1, 3, 5]
    assert [v["examples_seen"] for v in validation] == [8, 16, 24]
    assert all(v["changed"] > 0 for v in validation)


def test_continuation_starts_at_trial_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setup: _Setup
) -> None:
    paths = _paths(tmp_path)
    trial = RunSpec("qwen-A-s0-lr1e-03", "qwen", "A", 0, LR, 8)  # 2 steps
    main = RunSpec("qwen-A-s0", "qwen", "A", 0, LR, 16, continues_from=trial.run_id)
    assert _call(setup, paths, trial) == "finished"
    trial_dir, main_dir = paths.runs_dir / trial.run_id, paths.runs_dir / main.run_id
    before = _hashes(trial_dir)

    calls = _count_steps(monkeypatch)
    assert _call(setup, paths, main) == "finished"
    assert len(calls) == 2  # only steps 2 and 3 are new

    metrics = _read_jsonl(main_dir / "metrics.jsonl")
    assert [m["step"] for m in metrics] == [0, 1, 2, 3]
    assert metrics[:2] == _read_jsonl(trial_dir / "metrics.jsonl")
    assert metrics[2]["first_position"] == 8
    assert load_json(main_dir / "identity.json") == load_json(trial_dir / "identity.json")
    assert _hashes(trial_dir) == before
    assert load_json(main_dir / "finished.json")["examples_seen"] == 16
    assert load_json(main_dir / "config.json")["spec"]["continues_from"] == trial.run_id
    assert not (paths.runs_dir / f"{main.run_id}.partial").exists()

    # The constant learning rate makes a trial exactly the start of a full run (spec 5.6).
    fresh = _paths(tmp_path / "fresh")
    assert _call(setup, fresh, dataclasses.replace(main, continues_from=None)) == "finished"
    _assert_same_adapter(_adapter(paths, main.run_id), _adapter(fresh, main.run_id))


def test_skipped_step_threshold_stops(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, setup: _Setup) -> None:
    # An fp16 overflow gives an infinite gradient norm, and the scaler skips the step.
    def overflowing_step(*args: Any, **kwargs: Any) -> dict[str, float]:
        return {
            "train_nll": 1.0,
            "target_tokens": 10.0,
            "grad_norm": float("inf"),
            "loss_scale": 1.0,
            "skipped": 1.0,
        }

    monkeypatch.setattr(train_module, "sft_step", overflowing_step)
    paths = _paths(tmp_path)
    with pytest.raises(RuntimeError, match="skipped"):
        _call(setup, paths, RUN, family=_family(max_skipped_steps=2))
    metrics = _read_jsonl(paths.local_runs_dir / RUN.run_id / "metrics.jsonl")
    assert [m["skipped"] for m in metrics] == [True, True, True]
    assert [m["grad_norm"] for m in metrics] == [None, None, None]  # JSON has no infinity
    assert not (paths.runs_dir / RUN.run_id / "finished.json").exists()


def _no_model(seed: int) -> Any:
    raise AssertionError("make_model must not be called for a finished run")


def test_finished_run_returns_without_building_a_model(tmp_path: Path, setup: _Setup) -> None:
    paths = _paths(tmp_path)
    assert _call(setup, paths, RUN) == "finished"
    shutil.rmtree(paths.local_runs_dir)
    assert _call(setup, paths, RUN, make_model=_no_model) == "finished"
    assert not paths.local_runs_dir.exists()


def test_finished_run_from_another_commit_is_refused(tmp_path: Path, setup: _Setup) -> None:
    paths = _paths(tmp_path)
    assert _call(setup, paths, RUN, commit="commit-1") == "finished"
    with pytest.raises(RunIdentityError, match="identity"):
        _call(setup, paths, RUN, commit="commit-2", make_model=_no_model)


def test_identity_mismatch_on_resume_is_refused(tmp_path: Path, setup: _Setup) -> None:
    paths = _paths(tmp_path)
    assert _call(setup, paths, RUN, commit="commit-1", stop_after_steps=1) == "stopped"
    with pytest.raises(RunIdentityError, match="identity"):
        _call(setup, paths, RUN, commit="commit-2")


def test_disconnect_resumes_from_interval_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setup: _Setup
) -> None:
    reference = _paths(tmp_path / "reference")
    assert _call(setup, reference, RUN) == "finished"

    # The clock advances on every call, so an interval of 0 minutes makes every step due.
    family = _family(checkpoint_interval_min=0.0)
    calls: list[int] = []

    def dies_at_step_4(*args: Any, **kwargs: Any) -> dict[str, float]:
        calls.append(1)
        if len(calls) == 5:
            raise _Disconnect
        return real_sft_step(*args, **kwargs)

    monkeypatch.setattr(train_module, "sft_step", dies_at_step_4)
    paths = _paths(tmp_path / "run")
    with pytest.raises(_Disconnect):
        _call(setup, paths, RUN, family=family)
    assert _checkpoints(paths.runs_dir / RUN.run_id) == ["checkpoint-3", "checkpoint-4"]
    shutil.rmtree(paths.local_runs_dir / RUN.run_id)

    resumed_calls = _count_steps(monkeypatch)
    assert _call(setup, paths, RUN, family=family) == "finished"
    assert len(resumed_calls) == 2
    _assert_same_adapter(_adapter(reference, RUN.run_id), _adapter(paths, RUN.run_id))
    steps = [m["step"] for m in _read_jsonl(paths.runs_dir / RUN.run_id / "metrics.jsonl")]
    assert steps == [0, 1, 2, 3, 4, 5]


def test_storage_without_identity_starts_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setup: _Setup, reference: dict[str, torch.Tensor]
) -> None:
    paths = _paths(tmp_path)
    run = paths.runs_dir / RUN.run_id
    # The first copy to storage died after environment.json and before identity.json.
    write_json(run / "environment.json", [{"platform": "a session that died"}])
    calls = _count_steps(monkeypatch)
    assert _call(setup, paths, RUN) == "finished"
    assert len(calls) == 6
    _assert_complete_run_folder(run, setup)
    _assert_same_adapter(reference, _adapter(paths, RUN.run_id))


def test_storage_with_identity_but_no_checkpoint_starts_over(
    tmp_path: Path, setup: _Setup, reference: dict[str, torch.Tensor]
) -> None:
    paths = _paths(tmp_path)
    assert _call(setup, paths, RUN, stop_after_steps=1) == "stopped"
    run = paths.runs_dir / RUN.run_id
    # The first copy died after identity.json and the logs, before config, order and the
    # checkpoint's complete.json arrived. The stale metrics line of step 0 stays behind.
    for name in ("config.json", "order.json", "checkpoint-1/complete.json"):
        (run / name).unlink()
    with pytest.raises(RunIdentityError, match="identity"):
        _call(setup, paths, RUN, commit="commit-2")  # a mismatch is still refused
    assert _call(setup, paths, RUN) == "finished"
    _assert_complete_run_folder(run, setup)
    _assert_same_adapter(reference, _adapter(paths, RUN.run_id))


def test_continuation_with_a_different_identity_is_refused(tmp_path: Path, setup: _Setup) -> None:
    paths = _paths(tmp_path)
    trial = RunSpec("qwen-A-s0-lr1e-03", "qwen", "A", 0, LR, 8)
    main = RunSpec("qwen-A-s0", "qwen", "A", 0, LR, 16, continues_from=trial.run_id)
    assert _call(setup, paths, trial) == "finished"
    with pytest.raises(RunIdentityError, match="identity"):
        _call(setup, paths, main, commit="commit-2")
    assert not (paths.runs_dir / main.run_id).exists()
    assert not (paths.runs_dir / f"{main.run_id}.partial").exists()


def test_continuation_needs_a_trial_that_ends_on_a_validation_step(tmp_path: Path, setup: _Setup) -> None:
    paths = _paths(tmp_path)
    # 4 examples is not a multiple of the validation interval (8), so the trial's last check
    # would be one that a run trained from scratch never makes.
    trial = RunSpec("qwen-A-s0-lr1e-03", "qwen", "A", 0, LR, 4)
    main = RunSpec("qwen-A-s0", "qwen", "A", 0, LR, 16, continues_from=trial.run_id)
    assert _call(setup, paths, trial) == "finished"
    with pytest.raises(AssertionError, match="validation_interval_examples"):
        _call(setup, paths, main)
    assert not (paths.runs_dir / main.run_id).exists()


def test_resume_follows_storage_when_local_is_ahead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setup: _Setup, reference: dict[str, torch.Tensor]
) -> None:
    paths = _paths(tmp_path)
    assert _call(setup, paths, RUN, stop_after_steps=3) == "stopped"
    assert _call(setup, paths, RUN, stop_after_steps=4) == "stopped"
    local = paths.local_runs_dir / RUN.run_id
    assert is_complete_checkpoint(local / "checkpoint-4")
    # The local disk kept checkpoint-4 (as a GCP disk can), but storage never received it.
    shutil.rmtree(paths.runs_dir / RUN.run_id / "checkpoint-4")

    calls = _count_steps(monkeypatch)
    assert _call(setup, paths, RUN) == "finished"
    assert len(calls) == 3  # steps 3, 4 and 5: training continued from storage's checkpoint-3
    assert _checkpoints(local) == ["checkpoint-3", "checkpoint-6"]  # the local-only one is gone
    assert [m["step"] for m in _read_jsonl(paths.runs_dir / RUN.run_id / "metrics.jsonl")] == list(range(6))
    _assert_same_adapter(reference, _adapter(paths, RUN.run_id))

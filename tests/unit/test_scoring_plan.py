"""Tests for the scoring plan of 03_score and the notebook runner (spec 5.9, 5.10, 6.1)."""

import dataclasses
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import nbformat
import pytest
from nbclient.exceptions import CellExecutionError

from nep_eval.config import InferenceConfig, load_config
from nep_eval.generators.adapter import adapter_sha256
from nep_eval.inference.session import write_lock
from nep_train.artifacts import load_decision, write_json
from nep_train.config import load_family
from nep_train.paths import FamilyPaths
from nep_train.run_notebook import execute
from nep_train.scoring import (
    ScoredModel,
    ScoringSettings,
    draw_subset,
    is_conditional,
    model_config,
    projected_hours,
    require_settings,
    scoring_models,
    wait_for_stale_lock,
)

REPO = Path(__file__).resolve().parents[2]
QWEN = REPO / "training" / "configs" / "qwen.yaml"
SET = {
    "primary_trajectory_metric": "stable_f1_k4",
    "primary_end_state_metric": "edit_f1",
    "min_follow_up": 4,
    "subset_rule": "per_developer",
}


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


def _settings(**changes: object) -> ScoringSettings:
    return dataclasses.replace(ScoringSettings(**SET), **changes)


def test_scoring_settings_defaults() -> None:
    settings = ScoringSettings(None, None, None, None)
    assert (settings.hours_budget, settings.spare, settings.timing_examples, settings.on_overflow) == (
        12.0, 0.15, 100, "stop")


def test_committed_scoring_yaml_holds_the_decided_settings() -> None:
    settings = load_config(REPO / "training" / "configs" / "scoring.yaml", ScoringSettings)
    assert settings == ScoringSettings(
        "stable_f1_k4", "edit_f1", 4, "per_developer", hours_budget=6.0, on_overflow="subset")


def test_require_settings_refuses_unset_and_uncommitted(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    path = repo / "scoring.yaml"

    with pytest.raises(ValueError) as unset:
        require_settings(_settings(primary_end_state_metric=None, subset_rule=None), path, repo)
    assert "primary_end_state_metric" in str(unset.value) and "subset_rule" in str(unset.value)
    assert "min_follow_up" not in str(unset.value)

    path.write_text("set: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not committed"):  # untracked
        require_settings(_settings(), path, repo)

    _git(repo, "add", "scoring.yaml")
    _git(repo, "commit", "-q", "-m", "settings")
    assert require_settings(_settings(), path, repo) == _git(repo, "rev-parse", "HEAD")

    path.write_text("set: false\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not committed"):  # changed since the commit
        require_settings(_settings(), path, repo)


@pytest.mark.parametrize(
    "metric", ["durability", "survival", "rollback_at_h", "line_burden", "lead", "durability_h4", "lead_lines"])
def test_require_settings_refuses_conditional_metric(tmp_path: Path, metric: str) -> None:
    with pytest.raises(ValueError, match="conditional"):
        require_settings(_settings(primary_trajectory_metric=metric), tmp_path / "scoring.yaml", tmp_path)


def test_is_conditional_keeps_the_allowed_trajectory_metrics() -> None:
    assert not any(is_conditional(m) for m in ("stable_f1", "stable_f1_k4", "future_at_w", "edit_f1", "line_jaccard"))
    assert is_conditional("lead_lines") and is_conditional("rollback_at_h")


@pytest.mark.parametrize(
    "change", [{"subset_rule": "proportional"}, {"on_overflow": "wait"}, {"min_follow_up": 3}, {"min_follow_up": 0}])
def test_require_settings_refuses_unknown_choice(tmp_path: Path, change: dict) -> None:
    with pytest.raises(ValueError, match=next(iter(change))):
        require_settings(_settings(**change), tmp_path / "scoring.yaml", tmp_path)


def test_projected_hours() -> None:
    assert projected_hours(2.0, 1592, 7, 0.15) == pytest.approx(2.0 * 1592 * 7 * 1.15 / 3600)


def _pool() -> tuple[list[str], dict[str, str]]:
    """Twenty examples from four developers with 11, 5, 3 and 1 examples."""
    sizes = {"d1": 11, "d2": 5, "d3": 3, "d4": 1}
    developer_of = {f"{dev}t:{i}": dev for dev, size in sizes.items() for i in range(size)}
    return sorted(developer_of), developer_of


def test_draw_subset_per_developer_covers_all_developers() -> None:
    ids, developer_of = _pool()
    for seed in range(5):
        drawn = draw_subset(ids, developer_of, 4, "per_developer", seed)
        assert sorted(developer_of[i] for i in drawn) == ["d1", "d2", "d3", "d4"]
        assert drawn == sorted(drawn)
    # Past one round, developers with anchors left keep taking turns: d4 has one only.
    drawn = draw_subset(ids, developer_of, 10, "per_developer", 0)
    counts = {dev: sum(developer_of[i] == dev for i in drawn) for dev in ("d1", "d2", "d3", "d4")}
    assert counts == {"d1": 3, "d2": 3, "d3": 3, "d4": 1}
    assert len(set(drawn)) == 10
    assert draw_subset(ids, developer_of, 10, "per_developer", 0) == drawn


def test_draw_subset_uniform_is_reproducible_by_seed() -> None:
    ids, developer_of = _pool()
    first = draw_subset(ids, developer_of, 6, "uniform", 3)
    assert first == draw_subset(ids, developer_of, 6, "uniform", 3)
    assert first == sorted(first) and len(set(first)) == 6 and set(first) <= set(ids)
    assert any(draw_subset(ids, developer_of, 6, "uniform", seed) != first for seed in range(4, 10))


def test_draw_subset_refuses_bad_size_and_rule() -> None:
    ids, developer_of = _pool()
    with pytest.raises(ValueError):
        draw_subset(ids, developer_of, 21, "uniform", 0)
    with pytest.raises(ValueError):
        draw_subset(ids, developer_of, 0, "uniform", 0)
    with pytest.raises(ValueError):
        draw_subset(ids, developer_of, 3, "proportional", 0)


def _finish_run(runs_dir: Path, run_id: str) -> str:
    """Writes the files scoring_models reads: finished.json and a final adapter with its sha."""
    final = runs_dir / run_id / "final"
    (final / "adapter").mkdir(parents=True)
    (final / "adapter" / "adapter_config.json").write_text(json.dumps({"run": run_id}), encoding="utf-8")
    sha = adapter_sha256(final / "adapter")
    (final / "adapter_sha256.txt").write_text(sha, encoding="utf-8")
    (runs_dir / run_id / "finished.json").write_text("{}", encoding="utf-8")
    return sha


def test_scoring_models_drops_incomplete_pair(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    family = load_family(QWEN)
    paths = FamilyPaths(tmp_path, tmp_path / "local", "qwen")
    shas = {run_id: _finish_run(paths.runs_dir, run_id) for run_id in ("qwen-A-s0", "qwen-B-s0", "qwen-A-s2", "qwen-B-s2")}
    _finish_run(paths.runs_dir, "qwen-A-s1")
    (paths.runs_dir / "qwen-B-s1").mkdir()  # started, never finished

    models = scoring_models(family, paths)

    assert [m.name for m in models] == ["base", "A-s0", "B-s0", "A-s2", "B-s2"]
    assert models[0] == ScoredModel("base", None, None)
    for model in models[1:]:
        run_id = f"qwen-{model.name}"
        assert model.adapter_path == str(paths.runs_dir / run_id / "final" / "adapter")
        assert model.adapter_sha256 == shas[run_id]
    assert "seed 1" in capsys.readouterr().out


def test_scoring_models_refuses_a_changed_adapter(tmp_path: Path) -> None:
    family = load_family(QWEN)
    paths = FamilyPaths(tmp_path, tmp_path / "local", "qwen")
    for run_id in ("qwen-A-s0", "qwen-B-s0"):
        _finish_run(paths.runs_dir, run_id)
    (paths.runs_dir / "qwen-B-s0" / "final" / "adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="qwen-B-s0"):
        scoring_models(family, paths)


def test_model_config_sets_condition_adapter_and_example_ids(tmp_path: Path) -> None:
    base = load_config(REPO / "training" / "configs" / "inference_qwen.yaml", InferenceConfig)
    ids_path = tmp_path / "ids.json"

    trained = model_config(base, ScoredModel("A-s0", "/storage/qwen/runs/qwen-A-s0/final/adapter", "a" * 64),
                           ids_path, "qwen")
    assert trained.condition_id == "qwen-A-s0"
    assert trained.example_ids_path == str(ids_path)
    assert trained.model.adapter_path == "/storage/qwen/runs/qwen-A-s0/final/adapter"
    assert trained.model.adapter_sha256 == "a" * 64
    assert dataclasses.replace(trained, condition_id=base.condition_id, example_ids_path=None,
                               model=base.model) == base  # nothing else changes

    untrained = model_config(base, ScoredModel("base", None, None), ids_path, "qwen")
    assert untrained.condition_id == "qwen-base"
    assert (untrained.model.adapter_path, untrained.model.adapter_sha256) == (None, None)


def _notebook(path: Path, cells: list[str]) -> Path:
    notebook = nbformat.v4.new_notebook()
    notebook.cells = [nbformat.v4.new_code_cell(source) for source in cells]
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbformat.write(notebook, path)
    return path


def test_run_notebook_saves_copy_on_error(tmp_path: Path) -> None:
    source = _notebook(tmp_path / "in.ipynb", ['FAIL = False\nprint("settings")',
                                                'import os\nprint(os.getcwd())',
                                                'if FAIL:\n    raise RuntimeError("boom")'])
    out = tmp_path / "logs" / "out.ipynb"

    with pytest.raises(CellExecutionError, match="boom"):
        execute(source, out, {"FAIL = False": "FAIL = True"})

    executed = nbformat.read(out, as_version=4)
    assert executed.cells[0].outputs[0]["text"] == "settings\n"
    # The kernel ran in the notebook's folder.
    assert Path(executed.cells[1].outputs[0]["text"].strip()).resolve() == tmp_path.resolve()
    assert executed.cells[2].outputs[0]["ename"] == "RuntimeError"
    assert nbformat.read(source, as_version=4).cells[0].source == 'FAIL = False\nprint("settings")'

    with pytest.raises(AssertionError, match="occurs 0 times"):
        execute(source, out, {"MISSING = 1": "MISSING = 2"})


def test_run_notebook_command_exits_1_on_a_cell_error(tmp_path: Path) -> None:
    source = _notebook(tmp_path / "in.ipynb", ['raise RuntimeError("boom")'])
    out = tmp_path / "out.ipynb"
    result = subprocess.run([sys.executable, "-m", "nep_train.run_notebook", str(source), str(out)],
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert "boom" in result.stderr
    assert nbformat.read(out, as_version=4).cells[0].outputs[0]["ename"] == "RuntimeError"


T0 = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


class FakeClock:
    """A clock that moves only when `sleep` is called."""

    def __init__(self, start: datetime) -> None:
        self.time = start
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.time += timedelta(seconds=seconds)


def test_wait_for_stale_lock_waits_until_the_heartbeat_is_older_than_the_timeout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_lock(tmp_path, "dead-session", T0)
    clock = FakeClock(T0 + timedelta(minutes=27.5))

    wait_for_stale_lock(tmp_path, 30, now=clock.now, sleep=clock.sleep)

    assert clock.sleeps == [60.0, 60.0, 60.0]  # at 27.5, 28.5 and 29.5 minutes; free at 30.5
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 3 and "dead-session" in printed[0] and "waiting 2.5 more minutes" in printed[0]


def test_wait_for_stale_lock_returns_at_once_without_a_live_lock(tmp_path: Path) -> None:
    clock = FakeClock(T0)
    wait_for_stale_lock(tmp_path / "no_run_yet", 30, now=clock.now, sleep=clock.sleep)
    wait_for_stale_lock(tmp_path, 30, now=clock.now, sleep=clock.sleep)  # a run folder without LOCK
    write_lock(tmp_path, "dead-session", T0 - timedelta(minutes=31))
    wait_for_stale_lock(tmp_path, 30, now=clock.now, sleep=clock.sleep)  # a stale LOCK
    assert clock.sleeps == []


def test_load_decision_refuses_a_file_of_another_table(tmp_path: Path) -> None:
    path = tmp_path / "smoke.json"
    write_json(path, {"examples_per_hour": 9000.0, "table_sha256": "a" * 64})
    assert load_decision(path, "a" * 64)["examples_per_hour"] == 9000.0
    with pytest.raises(ValueError, match="belongs to another table.*must be deleted"):
        load_decision(path, "b" * 64)
    write_json(path, {"examples_per_hour": 9000.0})  # written before tables were recorded
    with pytest.raises(ValueError, match="belongs to another table"):
        load_decision(path, "a" * 64)

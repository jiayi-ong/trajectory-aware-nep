"""End-to-end tests of the trajectory-analysis stages with a fake Claude client (design 6.14).

The fixture has six groups in two Parquet files:
- g2a, g2b: 2 snapshots each (eligible);
- g4: 4 snapshots, S3 restores S1 (eligible);
- g1: 1 snapshot (too_few_snapshots);
- glong: 3 snapshots, 90,000 characters in total (too_long);
- gbad: 2 rows share an edit_completion_id with different code (validation_error, V_ID_CONFLICT).
With coverage 1.0 and no per-stratum floor, exactly the three eligible groups are sampled.
"""
import dataclasses
import importlib.util
import json
import logging
import os
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from nep_eval.provenance import REPO_DIR
from nep_eval.store import read_jsonl
from nep_traj_analysis import prompts, run_files, stages
from nep_traj_analysis.config import TrajectoryAnalysisConfig, load_analysis_config
from nep_traj_analysis.run_files import (
    LOGGER_NAME, assert_aggregate_only, file_key, read_csv, read_metadata, run_paths,
)
from nep_traj_analysis.stages import run_annotate, run_pool, run_prepare, run_synthesize
from nep_traj_analysis.statistics import STATISTICS_TABLES
from nep_traj_analysis.synthesis import load_cumulative_results, load_run_results
from traj_helpers import (
    FakeClient, fake_synthesis_response, fake_trajectory_response, final, traj_rows, write_parquet,
)

EXAMPLE = REPO_DIR / "llm-trajectory-analysis" / "configs" / "example.yaml"
SCRIPT = REPO_DIR / "llm-trajectory-analysis" / "scripts" / "run.py"
ELIGIBLE = {"g2a", "g2b", "g4"}


def write_fixture(data_dir: Path) -> None:
    """Writes the six fixture groups to two Parquet files."""
    gbad = traj_rows("gbad", ["x = 1\n", "x = 2\n"])
    gbad[1]["edit_completion_id"] = gbad[0]["edit_completion_id"]
    write_parquet(data_dir, "part-0.parquet",
                  traj_rows("g2a", ["a = 1\n", "a = 2\n"]) + traj_rows("g4", ["b\n", "c\n", "d\n", "c\n"]) + gbad)
    long_text = "y" * 30_000 + "\n"
    write_parquet(data_dir, "part-1.parquet",
                  traj_rows("g2b", ["def f():\n    pass\n", "def f():\n    return 1\n"]) + traj_rows("g1", ["z\n"])
                  + traj_rows("glong", [long_text, long_text[:-2] + "\n", long_text]))


def make_config(tmp_path: Path) -> TrajectoryAnalysisConfig:
    """Writes a run config whose folders all live under tmp_path, and loads it."""
    raw = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    raw.update(run_id="test_run", dataset_dir=str(tmp_path / "data"), output_root=str(tmp_path / "out"),
               results_root=str(tmp_path / "results"))
    raw["sampling"].update(coverage_ratio=1.0, min_per_stratum=0)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    write_fixture(tmp_path / "data")
    return load_analysis_config(path)


def answer(params: dict, broken_for: int | None = None) -> object:
    """Answers a trajectory prompt from its header and outcome headings, and a synthesis prompt from its group IDs.

    For a trajectory with `broken_for` snapshots, the answer cites S10, which does not exist.
    """
    text = params["messages"][0]["content"]
    if "# Trajectory summaries" in text:
        group_ids = re.findall(r'"group_id": "([^"]+)"', text)
        return final("end_turn", json.dumps(fake_synthesis_response(sorted(set(group_ids)))))
    n = int(re.match(r"Number of snapshots: (\d+)", text).group(1))
    response = fake_trajectory_response(n, re.findall(r"^### (O\d+) ", text, re.MULTILINE))
    if n == broken_for:
        response["transitions"][0]["evidence_refs"].append("S10")
    return final("end_turn", json.dumps(response))


@pytest.fixture
def cfg(tmp_path: Path) -> TrajectoryAnalysisConfig:
    """A config and fixture data in tmp_path."""
    return make_config(tmp_path)


def test_prepare_outputs(cfg: TrajectoryAnalysisConfig) -> None:
    """prepare drops the right groups, samples the eligible ones and writes their prompts."""
    paths = run_prepare(cfg)
    groups = read_csv(paths.raw_dir / "groups.csv")
    assert dict(zip(groups["group_id"], groups["drop_reason"].fillna(""))) == {
        "g2a": "", "g2b": "", "g4": "", "g1": "too_few_snapshots", "glong": "too_long", "gbad": "validation_error"}
    assert set(groups.loc[groups["sampled"], "group_id"]) == ELIGIBLE
    assert (paths.results_dir / "validation_summary.csv").exists()
    assert (paths.results_dir / "columns.csv").read_bytes() == (paths.raw_dir / "columns.csv").read_bytes()
    assert sorted(p.name for p in (paths.raw_dir / "prompts").iterdir()) == sorted(
        f"{file_key(g)}.txt" for g in ELIGIBLE)
    assert set(read_csv(paths.raw_dir / "snapshots.csv")["group_id"]) == ELIGIBLE
    transitions = read_csv(paths.raw_dir / "transitions.csv")
    assert len(transitions) == 1 + 1 + 3
    assert bool(transitions.query("group_id == 'g4' and transition_id == 'T3'")["restores_earlier"].iloc[0])
    meta = read_metadata(paths)
    assert meta["stages"]["prepare"]["n_groups"] == 6 and meta["stages"]["prepare"]["n_eligible"] == 3
    assert set(meta["versions"]["prompts"]) == {"trajectory_v1", "synthesis_v1"}
    assert meta["dataset"]["files"][0]["name"] == "part-0.parquet"
    with pytest.raises(FileExistsError):
        run_prepare(cfg)


def test_annotate_end_to_end(cfg: TrajectoryAnalysisConfig) -> None:
    """annotate calls once per sampled group and writes the five tables and one report each."""
    paths = run_prepare(cfg)
    fake = FakeClient(answer)
    run_annotate(cfg, client=fake)
    raw = paths.raw_dir
    assert fake.calls == 3
    assert "_file_key" not in fake.params[0] and "thinking" not in fake.params[0]
    # The trajectory schema is too large for the API grammar, so it travels in the system prompt.
    assert all("format" not in p["output_config"] and "<output_schema>" in p["system"] for p in fake.params)
    sent = {p["messages"][0]["content"] for p in fake.params}
    saved = {p.read_bytes().decode("utf-8") for p in (raw / "prompts").iterdir()}
    assert sent == saved
    assert set(read_csv(raw / "llm_segments.csv")["group_id"]) == ELIGIBLE
    for name in ("contexts", "links", "annotations", "recommendations"):
        assert (raw / f"llm_{name}.csv").exists()
    assert len(list((raw / "reports").glob("*.md"))) == 3
    records, _ = read_jsonl(raw / "responses.jsonl")
    assert all(r["prompt_name"] == "trajectory_v1" and r["file_key"] == file_key(r["group_id"]) for r in records)
    annotate = read_metadata(paths)["stages"]["annotate"]
    assert annotate["status_counts"] == {"ok": 3} and len(annotate["sessions"]) == 1


def test_annotate_rerun_is_noop(cfg: TrajectoryAnalysisConfig) -> None:
    """A second annotate makes no calls and rebuilds identical tables (review focus 5)."""
    paths = run_prepare(cfg)
    fake = FakeClient(answer)
    run_annotate(cfg, client=fake)
    before = (paths.raw_dir / "llm_annotations.csv").read_bytes()
    run_annotate(cfg, client=fake)
    assert fake.calls == 3 and (paths.raw_dir / "llm_annotations.csv").read_bytes() == before
    assert len(read_metadata(paths)["stages"]["annotate"]["sessions"]) == 2


def test_annotate_refuses_changed_prompt(cfg: TrajectoryAnalysisConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """A prompt edited after prepare is refused by name (review focus 5)."""
    run_prepare(cfg)
    real = prompts.load_prompt
    monkeypatch.setattr(prompts, "load_prompt",
                        lambda name, *a: dataclasses.replace(real(name, *a), sha256="0" * 64))
    with pytest.raises(ValueError, match="trajectory_v1"):
        run_annotate(cfg, client=FakeClient(answer))


def test_annotate_refuses_changed_config(cfg: TrajectoryAnalysisConfig) -> None:
    """A config that changes outputs (here the model) is refused on resume."""
    run_prepare(cfg)
    changed = dataclasses.replace(cfg, llm=dataclasses.replace(cfg.llm, model="claude-sonnet-5-5"))
    with pytest.raises(ValueError, match="llm.model"):
        run_annotate(changed, client=FakeClient(answer))


def test_annotate_before_prepare_fails(cfg: TrajectoryAnalysisConfig) -> None:
    """annotate needs prepare's outputs."""
    with pytest.raises(FileNotFoundError, match="prepare"):
        run_annotate(cfg, client=FakeClient(answer))


def test_invalid_refs_recorded_not_resampled(cfg: TrajectoryAnalysisConfig) -> None:
    """An answer citing a missing snapshot is invalid_output with its reason, and is not called again."""
    paths = run_prepare(cfg)
    fake = FakeClient(lambda p: answer(p, broken_for=4))
    run_annotate(cfg, client=fake)
    run_annotate(cfg, client=fake)
    records, _ = read_jsonl(paths.raw_dir / "responses.jsonl")
    g4 = [r for r in records if r["group_id"] == "g4"]
    assert fake.calls == 3 and len(g4) == 1
    assert g4[0]["status"] == "invalid_output" and "S10" in g4[0]["error_message"]
    assert "g4" not in set(read_csv(paths.raw_dir / "llm_segments.csv")["group_id"])
    report = (paths.raw_dir / "reports" / f"{file_key('g4')}.md").read_text(encoding="utf-8")
    assert "unknown: no valid LLM response (status invalid_output)" in report


def load_script() -> object:
    """Imports scripts/run.py as a module."""
    spec = importlib.util.spec_from_file_location("traj_run_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_prepare(tmp_path: Path) -> None:
    """The script runs a stage from a config path and writes the run log."""
    make_config(tmp_path)
    module = load_script()
    try:
        assert module.main(["--config", str(tmp_path / "config.yaml"), "--stage", "prepare"]) == 0
    finally:
        log = logging.getLogger(LOGGER_NAME)
        for handler in list(log.handlers):
            handler.close()
            log.removeHandler(handler)
    paths = run_paths(load_analysis_config(tmp_path / "config.yaml"))
    assert "validate:" in (paths.raw_dir / "run.log").read_text(encoding="utf-8")
    assert isinstance(pd.read_csv(paths.raw_dir / "groups.csv"), pd.DataFrame)


def test_synthesize_end_to_end(cfg: TrajectoryAnalysisConfig) -> None:
    """synthesize writes aggregate-only results and the report, from one call, and refuses to run twice."""
    paths = run_prepare(cfg)
    fake = FakeClient(answer)
    run_annotate(cfg, client=fake)
    run_synthesize(cfg, client=fake)
    assert fake.calls == 4
    assert fake.params[-1]["output_config"]["format"]["type"] == "json_schema"   # the synthesis schema compiles
    assert "<output_schema>" not in fake.params[-1]["system"]
    sent = fake.params[-1]["messages"][0]["content"]
    assert "### formatting_rules" in sent and "def f()" not in sent and "user-secret" not in sent
    assert "boundary_points" not in sent      # the per-transition table never reaches the model
    results = load_run_results(paths.results_dir)
    assert set(STATISTICS_TABLES) <= set(results)
    points = results["boundary_points"]
    assert len(points) > 0 and "transition_id" not in points.columns
    assert set(points["boundary_label"]) <= {"none", "phase_boundary", "context_switch"}
    assert "boundary_points" not in results["report"]
    assert "## LLM interpretation (synthesis_v1)" in results["report"]
    assert f"| g4 | {file_key('g4')} | representative |" in results["report"]
    assert set(results["validation_summary"]["population"]) == {"all", "sampled"}
    for csv in paths.results_dir.glob("*.csv"):
        assert_aggregate_only(pd.read_csv(csv), csv.name)
    assert "def f()" not in results["report"] and "user-secret" not in results["report"]
    assert results["coverage"].set_index("stratum").loc["all", "n_ok"] == 3
    synth = read_metadata(paths)["stages"]["synthesize"]
    assert synth["status"] == "ok" and synth["reused_response"] is False
    with pytest.raises(FileExistsError, match="cross_trajectory_report.md"):
        run_synthesize(cfg, client=fake)


def test_synthesize_reuses_response_for_same_input(cfg: TrajectoryAnalysisConfig) -> None:
    """After the report is deleted, an unchanged input reuses the saved answer instead of paying again."""
    paths = run_prepare(cfg)
    fake = FakeClient(answer)
    run_annotate(cfg, client=fake)
    run_synthesize(cfg, client=fake)
    first = (paths.results_dir / "validation_summary.csv").read_bytes()
    (paths.results_dir / "cross_trajectory_report.md").unlink()
    run_synthesize(cfg, client=fake)
    assert fake.calls == 4 and read_metadata(paths)["stages"]["synthesize"]["reused_response"] is True
    assert (paths.results_dir / "validation_summary.csv").read_bytes() == first


def test_synthesize_before_annotate_fails(cfg: TrajectoryAnalysisConfig) -> None:
    """synthesize needs annotate's outputs."""
    run_prepare(cfg)
    with pytest.raises(FileNotFoundError, match="annotate"):
        run_synthesize(cfg, client=FakeClient(answer))


def test_synthesize_with_no_ok_groups_makes_no_call(cfg: TrajectoryAnalysisConfig) -> None:
    """Review focus 3: with no valid trajectory answer, the tables and report are written and nothing is paid for."""
    paths = run_prepare(cfg)
    fake = FakeClient(lambda p: final("refusal", ""))
    run_annotate(cfg, client=fake)
    run_synthesize(cfg, client=fake)
    assert fake.calls == 3
    results = load_run_results(paths.results_dir)
    assert results["coverage"].set_index("stratum").loc["all", "n_refusal"] == 3
    assert "unknown: no valid synthesis response (status not attempted)" in results["report"]
    assert not (paths.raw_dir / "synthesis_responses.jsonl").exists()
    assert read_metadata(paths)["stages"]["synthesize"]["status"] == "not attempted"


def annotated_run(cfg: TrajectoryAnalysisConfig, run_id: str,
                  broken_for: int | None = None) -> TrajectoryAnalysisConfig:
    """Prepares and annotates the fixture as another run in the same folders; every run samples all 3 groups."""
    config = dataclasses.replace(cfg, run_id=run_id)
    run_prepare(config)
    run_annotate(config, client=FakeClient(lambda p: answer(p, broken_for=broken_for)))
    return config


def test_pool_of_one_run_equals_its_synthesize(cfg: TrajectoryAnalysisConfig) -> None:
    """Pooling a single run recomputes exactly the tables synthesize wrote for it."""
    paths = run_prepare(cfg)
    fake = FakeClient(answer)
    run_annotate(cfg, client=fake)
    run_synthesize(cfg, client=fake)
    run_pool(cfg)
    assert fake.calls == 4   # pooling makes no call
    cumulative = paths.results_dir / "cumulative"
    for name in (*STATISTICS_TABLES, "validation_summary", "boundary_points"):
        assert (cumulative / f"{name}.csv").read_bytes() == (paths.results_dir / f"{name}.csv").read_bytes(), name
    meta = load_cumulative_results(cumulative)["metadata"]
    assert meta["through_run_id"] == "test_run" and [r["run_id"] for r in meta["runs"]] == ["test_run"]
    assert meta["duplicates"] == [] and meta["skipped_runs"] == {}


def test_pool_counts_each_trajectory_once(cfg: TrajectoryAnalysisConfig) -> None:
    """Two runs sample the same 3 groups; g4 failed in run_a, so run_b supplies it and run_a the other two."""
    annotated_run(cfg, "run_a", broken_for=4)
    run_b = annotated_run(cfg, "run_b")
    run_pool(run_b)
    cumulative = run_paths(run_b).results_dir / "cumulative"
    results = load_cumulative_results(cumulative)
    coverage = results["coverage"].set_index("stratum").loc["all"]
    assert (coverage["n_sampled"], coverage["n_ok"], coverage["n_invalid_output"]) == (3, 3, 0)
    meta = results["metadata"]
    assert {r["run_id"]: (r["n_sampled"], r["n_ok"], r["n_supplied"]) for r in meta["runs"]} == {
        "run_a": (3, 2, 2), "run_b": (3, 3, 1)}
    assert {d["group_id"]: (d["runs"], d["kept"]) for d in meta["duplicates"]} == {
        "g2a": (["run_a", "run_b"], "run_a"), "g2b": (["run_a", "run_b"], "run_a"),
        "g4": (["run_a", "run_b"], "run_b")}
    assert meta["n_sampled"] == 3 and meta["n_ok"] == 3
    # Cost counts every call of both runs: that money was spent.
    assert results["cost_summary"].set_index("metric").loc["calls", "value"] == 6
    points = results["boundary_points"]
    assert "transition_id" not in points.columns
    assert points.groupby("group_id").size().to_dict() == {"g2a": 1, "g2b": 1, "g4": 3}
    for csv in cumulative.glob("*.csv"):
        assert_aggregate_only(pd.read_csv(csv), csv.name)


def test_pool_records_provenance_before_writing(cfg: TrajectoryAnalysisConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Provenance is read before the stage writes, so its own new files do not make the repository look changed."""
    annotated_run(cfg, "test_run")
    out_dir = run_paths(cfg).results_dir / "cumulative"
    seen = []

    def fake_provenance(repo_dir: Path) -> dict:
        seen.append(out_dir.exists())
        return {"git_commit": "abc", "git_dirty": False}

    monkeypatch.setattr(stages, "collect_provenance", fake_provenance)
    run_pool(cfg)
    assert seen == [False]
    assert load_cumulative_results(out_dir)["metadata"]["provenance"] == {"git_commit": "abc", "git_dirty": False}


def test_pool_refuses_to_overwrite(cfg: TrajectoryAnalysisConfig) -> None:
    """Like the other stages, pool never overwrites its outputs."""
    annotated_run(cfg, "test_run")
    run_pool(cfg)
    with pytest.raises(FileExistsError, match="cumulative"):
        run_pool(cfg)


def test_pool_before_annotate_fails(cfg: TrajectoryAnalysisConfig) -> None:
    """The run the pool is named after must have finished annotate."""
    run_prepare(cfg)
    with pytest.raises(FileNotFoundError, match="annotate"):
        run_pool(cfg)


def test_cli_pool(cfg: TrajectoryAnalysisConfig, tmp_path: Path) -> None:
    """The script runs the pool stage, without loading the .env file (pool makes no API calls)."""
    annotated_run(cfg, "test_run")
    module = load_script()
    assert "pool" in module.STAGES and "pool" not in module.API_STAGES
    try:
        assert module.main(["--config", str(tmp_path / "config.yaml"), "--stage", "pool"]) == 0
    finally:
        log = logging.getLogger(LOGGER_NAME)
        for handler in list(log.handlers):
            handler.close()
            log.removeHandler(handler)
    assert (run_paths(cfg).results_dir / "cumulative" / "pool_metadata.yaml").exists()


def test_metadata_records_dataset_dir_as_configured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A relative dataset_dir is stored as written, not as the resolved local absolute path."""
    monkeypatch.setattr(run_files, "REPO_DIR", tmp_path)
    raw = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    raw.update(run_id="rel_run", dataset_dir="data", output_root="out", results_root="results")
    raw["sampling"].update(coverage_ratio=1.0, min_per_stratum=0)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    write_fixture(tmp_path / "data")
    paths = run_prepare(load_analysis_config(tmp_path / "config.yaml"))
    assert paths.results_dir == tmp_path / "results" / "rel_run"
    assert read_metadata(paths)["dataset"]["dir"] == "data"


def test_env_file_sets_only_missing_variables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The .env file fills in variables the environment lacks; a variable already set in the shell wins."""
    module = load_script()
    for name in ("NEP_TEST_FROM_FILE", "NEP_TEST_FROM_SHELL"):
        monkeypatch.setenv(name, "")   # registers the variable so monkeypatch removes it after the test
    monkeypatch.delenv("NEP_TEST_FROM_FILE")
    monkeypatch.setenv("NEP_TEST_FROM_SHELL", "shell")
    env_file = tmp_path / ".env"
    env_file.write_text('# credentials\nNEP_TEST_FROM_FILE="file value"\nNEP_TEST_FROM_SHELL=file\n', encoding="utf-8")
    assert module.load_env_file(env_file) == ["NEP_TEST_FROM_FILE"]
    assert os.environ["NEP_TEST_FROM_FILE"] == "file value" and os.environ["NEP_TEST_FROM_SHELL"] == "shell"
    assert module.load_env_file(tmp_path / "missing.env") == []
    assert module.ENV_FILE == REPO_DIR / ".env" and module.API_STAGES == {"annotate", "synthesize"}

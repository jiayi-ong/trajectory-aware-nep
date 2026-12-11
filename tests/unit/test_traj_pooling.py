"""Tests for pooling several runs into one cumulative sample. Expected values are derived by hand."""
import pandas as pd
import pytest

from nep_traj_analysis.pooling import choose_sources, pool_groups, select_runs, take_rows


def meta(prompt_sha: str = "a" * 64, model: str = "claude-opus-5-5", annotated: bool = True) -> dict:
    """The parts of a run_metadata.yaml that decide whether runs can be pooled."""
    return {
        "dataset": {"version": "d1"},
        "config": {"sampling": {"min_snapshots": 2, "max_trajectory_chars": 80000, "strata_edges": [2, 4, 9, 22]},
                   "llm": {"model": model, "effort": "high", "trajectory_prompt": "trajectory_v1"}},
        "versions": {"validation": "validation_v1", "format_rules": "fmt_candidates_v1",
                     "vocabularies": "provisional_v0", "prompts": {"trajectory_v1": prompt_sha, "synthesis_v1": "b"}},
        "stages": {"prepare": {}, **({"annotate": {}} if annotated else {})},
    }


def test_select_runs_pools_compatible_runs_up_to_through() -> None:
    """Runs after the through-run are not part of 'to date'; they are neither pooled nor reported as skipped."""
    metas = {"run_0003": meta(), "run_0001": meta(), "run_0002": meta()}
    assert select_runs(metas, "run_0002") == (["run_0001", "run_0002"], {})


def test_select_runs_skips_and_names_differences() -> None:
    """A different instrument or an unfinished annotate stage skips the run, and the reason says why."""
    metas = {"run_0001": meta(prompt_sha="c" * 64, model="claude-sonnet-5-5"), "run_0002": meta(annotated=False),
             "run_0003": meta()}
    pooled, skipped = select_runs(metas, "run_0003")
    assert pooled == ["run_0003"]
    assert set(skipped) == {"run_0001", "run_0002"}
    assert "config.llm.model" in skipped["run_0001"] and "trajectory_prompt_sha256" in skipped["run_0001"]
    assert "dataset.version" not in skipped["run_0001"]
    assert "annotate" in skipped["run_0002"]


def test_select_runs_needs_an_annotated_through_run() -> None:
    """The run the pool is named after must exist and have finished annotate."""
    with pytest.raises(FileNotFoundError, match="annotate"):
        select_runs({"run_0001": meta(), "run_0002": meta(annotated=False)}, "run_0002")
    with pytest.raises(FileNotFoundError, match="run_0009"):
        select_runs({"run_0001": meta()}, "run_0009")


def test_choose_sources() -> None:
    """The earliest ok answer wins; without one, the latest run with any answer; without that, the latest sampler."""
    sampled = {"r2": {"a", "b", "c", "e", "f", "g"}, "r1": {"a", "b", "c", "d", "g"}}
    latest = {
        "r1": {"a": {"status": "ok"}, "b": {"status": "invalid_output"}, "c": {"status": "refusal"},
               "d": {"status": "ok"}, "g": {"status": "api_error"}},
        "r2": {"a": {"status": "ok"}, "b": {"status": "ok"}, "c": {"status": "api_error"}, "e": {"status": "ok"}},
    }
    assert choose_sources(sampled, latest) == {
        "a": "r1",   # ok in both: the earlier run
        "b": "r2",   # failed in r1, ok in r2
        "c": "r2",   # failed in both: the latest run with an answer
        "d": "r1",   # sampled once
        "e": "r2",   # sampled once
        "f": "r2",   # sampled once, never attempted
        "g": "r1",   # failed in r1, not attempted in r2: r1 is the latest run with an answer
    }


def population(sampled: set[str], stratum_of_g3: str = "[4,9)") -> pd.DataFrame:
    """Four groups of one population; g4 is not eligible."""
    return pd.DataFrame({
        "group_id": ["g1", "g2", "g3", "g4"],
        "stratum": ["[2,4)", "[2,4)", stratum_of_g3, "[4,9)"],
        "eligible": [True, True, True, False],
        "sampled": [g in sampled for g in ("g1", "g2", "g3", "g4")],
        "inclusion_prob": [0.5, 0.5, 1.0, float("nan")],
    })


def test_pool_groups_takes_the_union_of_the_samples() -> None:
    """sampled is the union; inclusion_prob is dropped because the union has none of its own."""
    pooled = pool_groups({"r1": population({"g1"}), "r2": population({"g1", "g3"})}, "r2")
    assert list(pooled.loc[pooled["sampled"], "group_id"]) == ["g1", "g3"]
    assert "inclusion_prob" not in pooled.columns


def test_pool_groups_refuses_different_populations() -> None:
    """Runs whose eligibility or strata disagree are not samples of the same population."""
    with pytest.raises(ValueError, match="r1"):
        pool_groups({"r1": population({"g1"}, stratum_of_g3="[9,22)"), "r2": population({"g3"})}, "r2")


def test_take_rows_keeps_each_group_from_its_source_run() -> None:
    """Group a appears in both runs; only r1's rows are kept."""
    frames = {"r1": pd.DataFrame({"group_id": ["a", "a", "b"], "run": "r1"}),
              "r2": pd.DataFrame({"group_id": ["a", "c"], "run": "r2"})}
    rows = take_rows(frames, {"a": "r1", "b": "r1", "c": "r2"})
    assert list(zip(rows["group_id"], rows["run"])) == [("a", "r1"), ("a", "r1"), ("b", "r1"), ("c", "r2")]

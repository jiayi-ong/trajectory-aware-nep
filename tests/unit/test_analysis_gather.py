"""Tests for gathering, selecting and checking scored folders (design 6.7.2-6.7.4)."""

from pathlib import Path

import pandas as pd
import pytest

from analysis_fixtures import write_fake_scored
from nep_eval.analysis.checks import check_paired_comparable, differing_fields
from nep_eval.analysis.gather import (
    condition_labels, load_evidence, load_examples, metric_info, read_scoring_metadata,
    scan_scored, select_scored,
)
from nep_eval.analysis.output import SELECTION_ALLOWED_COLUMNS, prepare_analysis_dir, shareable_path
from nep_eval.scoring.tables import assert_code_free

METRICS_USED = ["edit_f1", "stable_f1_k3"]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    write_fake_scored(tmp_path, "runA", "cap3")
    write_fake_scored(tmp_path, "runB", "cap5")
    write_fake_scored(tmp_path, "runA", "cap3", predictions="no_change")
    return tmp_path


def test_scan_and_select(root: Path) -> None:
    index = scan_scored(root)
    assert len(index) == 3
    assert set(index["predictions"]) == {"model", "no_change"}
    assert index.loc[index["predictions"] == "no_change", "condition_id"].iloc[0] == "no_change"
    assert index["metric_names"].iloc[0] == "edit_f1,stable_f1_k3"
    assert index["decoding"].iloc[0] == '{"temperature": 0.0}'
    assert (index["scored_key"] == index["run_id"] + "/" + index["scoring_id"]).all()

    chosen = select_scored(index, {"condition_id": "cap3"}, None, include_baseline=True)
    assert list(chosen["run_id"]) == ["runA"] and len(chosen) == 1
    model_row = index[(index["run_id"] == "runB")].iloc[0]
    pair = [(model_row["run_id"], model_row["scoring_id"])]
    assert list(select_scored(index, None, pair, True)["run_id"]) == ["runB"]
    assert len(select_scored(index, None, None, True)) == 3
    assert len(select_scored(index, None, None, False)) == 2          # baseline dropped
    with pytest.raises(ValueError, match="both"):
        select_scored(index, {"condition_id": "cap3"}, pair, True)
    with pytest.raises(ValueError, match="empty"):
        select_scored(index, {"condition_id": "nope"}, None, True)
    with pytest.raises(ValueError, match="no_such_column"):
        select_scored(index, {"no_such_column": 1}, None, True)


def test_scan_empty_root_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        scan_scored(tmp_path)


def test_condition_labels_collision(root: Path) -> None:
    index = scan_scored(root)
    labels = condition_labels(index, {})
    baseline_key = index.loc[index["predictions"] == "no_change", "scored_key"].iloc[0]
    assert labels[baseline_key] == "no_change"
    assert sorted(labels.values()) == ["no_change", "runA", "runB"]
    custom = condition_labels(index, {baseline_key: "base"})
    assert custom[baseline_key] == "base"
    two_baselines = pd.concat([index[index["predictions"] == "no_change"]] * 2, ignore_index=True)
    two_baselines.loc[1, "scored_key"] = "other/key"
    with pytest.raises(ValueError, match="no_change"):
        condition_labels(two_baselines, {})


def test_loaders_and_metric_info(root: Path) -> None:
    index = scan_scored(root)
    row = index[index["run_id"] == "runB"].iloc[0]
    folder = Path(row["path"])
    metadata = read_scoring_metadata(folder)
    assert metadata["run_id"] == "runB"
    assert len(load_examples(folder)) == 18
    assert set(load_evidence(folder, "edit_f1")["example_id"]) == set(load_examples(folder)["example_id"])
    info = metric_info(metadata)
    assert set(info) == set(METRICS_USED)
    assert set(info["stable_f1_k3"]) == {"key", "version", "params", "direction", "primary", "unit", "population"}
    assert info["stable_f1_k3"]["params"] == {"k": 3, "gap_allowance": 0}   # defaults are filled in
    assert info["edit_f1"]["direction"] == "higher"


def _metadata_by_key(index: pd.DataFrame) -> dict[str, dict]:
    return {row["scored_key"]: read_scoring_metadata(Path(row["path"])) for _, row in index.iterrows()}


def test_check_paired_comparable_names_field(tmp_path: Path) -> None:
    write_fake_scored(tmp_path, "runA", "c1")
    write_fake_scored(tmp_path, "runB", "c2")
    index = scan_scored(tmp_path)
    metadata = _metadata_by_key(index)
    check_paired_comparable(index, metadata, METRICS_USED)      # comparable: no error

    changed = index.copy()
    changed.loc[1, "dataset_sha"] = "sha-b"
    with pytest.raises(ValueError, match="dataset_sha"):
        check_paired_comparable(changed, metadata, METRICS_USED)

    # runC names its metric stable_f1_k2, so stable_f1_k2 is absent in runD.
    other = tmp_path / "other"
    write_fake_scored(other, "runC", "c3", k=2)
    write_fake_scored(other, "runD", "c4", k=3)
    index2 = scan_scored(other)
    with pytest.raises(ValueError, match="stable_f1_k2"):
        check_paired_comparable(index2, _metadata_by_key(index2), ["stable_f1_k2"])


def test_check_paired_comparable_params_differ(tmp_path: Path) -> None:
    write_fake_scored(tmp_path, "runA", "c1", k=3)
    write_fake_scored(tmp_path, "runB", "c2", k=3)
    index = scan_scored(tmp_path)
    metadata = _metadata_by_key(index)
    key_b = index.iloc[1]["scored_key"]
    # Give runB the same metric name but different params.
    metric = metadata[key_b]["identity"]["metrics"][1]
    metric["params"] = {"k": 2}
    with pytest.raises(ValueError, match="stable_f1_k3"):
        check_paired_comparable(index, metadata, METRICS_USED)


def test_differing_fields_only_varying(tmp_path: Path) -> None:
    write_fake_scored(tmp_path, "runA", "c1")
    write_fake_scored(tmp_path, "runB", "c2")
    index = scan_scored(tmp_path)
    differing = differing_fields(index)
    assert "condition_id" in differing.columns and "run_id" in differing.columns
    assert "dataset_sha" not in differing.columns and "model_id" not in differing.columns
    assert len(differing) == 2


def test_prepare_analysis_dir(tmp_path: Path) -> None:
    fresh = tmp_path / "fresh"
    prepare_analysis_dir(fresh)
    assert (fresh / "tables").is_dir() and (fresh / "figures").is_dir()
    only_nb = tmp_path / "nb"
    only_nb.mkdir()
    (only_nb / "analysis.ipynb").write_text("{}")
    (only_nb / ".ipynb_checkpoints").mkdir()
    prepare_analysis_dir(only_nb)
    assert (only_nb / "tables").is_dir()
    other = tmp_path / "other"
    other.mkdir()
    (other / "notes.txt").write_text("x")
    with pytest.raises(FileExistsError, match="notes.txt"):
        prepare_analysis_dir(other)


def test_selection_allow_list(root: Path) -> None:
    """selection.csv (the index rows without path, plus label) passes its allow-list; the absolute path does not."""
    selection = scan_scored(root)
    selection.insert(0, "label", ["a", "b", "c"])
    assert_code_free(selection.drop(columns=["path"]), "selection", allowed=SELECTION_ALLOWED_COLUMNS)
    with pytest.raises(ValueError, match="path"):
        assert_code_free(selection, "selection", allowed=SELECTION_ALLOWED_COLUMNS)


def test_shareable_path(tmp_path: Path) -> None:
    """Paths are written relative to the repository, or with the home folder as ~, never absolute."""
    repo = tmp_path / "repo"
    assert shareable_path(repo, repo) == "."
    assert shareable_path(repo / "outputs" / "ci" / "analysis", repo) == "outputs/ci/analysis"
    assert shareable_path(Path.home() / "data" / "scored", repo) == "~/data/scored"


def test_shareable_path_outside_repo_and_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A path outside both the repository and the home folder is cut to its final folder name.

    Examples are a scored root on another drive or on Colab's Drive mount.
    tmp_path may itself sit inside the real home folder, so the test puts the
    home folder beside the repository instead.
    """
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    repo = tmp_path / "repo"
    assert shareable_path(tmp_path / "content" / "drive" / "nep-eval" / "scored", repo) == "scored"
    assert shareable_path(Path.home() / "data" / "scored", repo) == "~/data/scored"  # the home branch still applies


def test_metric_info_refuses_changed_registry_version(root: Path) -> None:
    index = scan_scored(root)
    metadata = read_scoring_metadata(Path(index.iloc[0]["path"]))
    metadata["identity"]["metrics"][0]["version"] = "old_version"
    with pytest.raises(ValueError, match="edit_f1.*old_version"):
        metric_info(metadata)

"""Tests for nep_data.export: nep_eval trajectory records (protocol DR-12)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nep_data.export import stream_language, trajectory_record, write_export_once
from nep_eval.data import file_sha256, load_trajectories


def test_the_language_is_the_most_frequent_grammar():
    assert stream_language(pd.Series(["javascript", "typescript", "typescript", None])) == "typescript"


def test_a_tie_between_grammars_is_broken_alphabetically():
    assert stream_language(pd.Series(["typescript", "javascript"])) == "javascript"


def test_a_stream_without_a_grammar_is_plain_text():
    assert stream_language(pd.Series([None, None], dtype=object)) == "text"


def test_a_record_loads_with_nep_eval(tmp_path: Path):
    record = trajectory_record("stream_7", "dev", None, "train", "python", {"stream_id": np.int64(7)},
                               ["a\n", "a\nb\n"], [{"multiplicity": np.int64(2), "member_keys": np.array(["k1", "k2"])},
                                                   {"multiplicity": 1, "drops": np.bool_(False)}])
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    [trajectory] = load_trajectories(path)
    assert trajectory.trajectory_id == "stream_7" and trajectory.content(1) == "a\nb\n"
    assert trajectory.steps[0].files[0].file_id == "stream_7"
    assert trajectory.steps[0].metadata == {"multiplicity": 2, "member_keys": ["k1", "k2"]}
    assert trajectory.metadata == {"stream_id": 7}


def test_a_record_needs_two_states():
    with pytest.raises(AssertionError):
        trajectory_record("s", "dev", None, "train", "python", {}, ["a\n"], [{}])


def _staged_export(folder: Path, commit: str) -> tuple[Path, dict]:
    """A one-line trajectories file waiting to be exported, and its manifest."""
    staging = folder / "staging.jsonl"
    staging.write_text("{}\n", encoding="utf-8")
    return staging, {"trajectories_sha256": file_sha256(staging), "horizons": [1, 2], "source_git_commits": {"export": commit}}


def test_a_new_export_is_written(tmp_path: Path):
    staging, manifest = _staged_export(tmp_path, "c1")
    assert write_export_once(staging, tmp_path / "v1", manifest, pd.DataFrame({"a": [1]}))
    assert {p.name for p in (tmp_path / "v1").iterdir()} == {"trajectories.jsonl", "manifest.yaml", "anchors.parquet"}
    assert not staging.exists()


def test_the_same_export_again_leaves_the_files_untouched(tmp_path: Path):
    anchors = pd.DataFrame({"a": [1, 2]})
    staging, manifest = _staged_export(tmp_path, "c1")
    write_export_once(staging, tmp_path / "v1", manifest, anchors)
    before = {p.name: (file_sha256(p), p.stat().st_mtime_ns) for p in (tmp_path / "v1").iterdir()}
    staging, manifest = _staged_export(tmp_path, "c2")                  # only the commit differs
    assert not write_export_once(staging, tmp_path / "v1", manifest, anchors)
    assert {p.name: (file_sha256(p), p.stat().st_mtime_ns) for p in (tmp_path / "v1").iterdir()} == before
    assert not staging.exists()


def test_other_anchors_under_the_same_version_are_refused(tmp_path: Path):
    staging, manifest = _staged_export(tmp_path, "c1")
    write_export_once(staging, tmp_path / "v1", manifest, pd.DataFrame({"a": [1, 2]}))
    staging, manifest = _staged_export(tmp_path, "c1")
    with pytest.raises(ValueError, match="anchors"):
        write_export_once(staging, tmp_path / "v1", manifest, pd.DataFrame({"a": [1, 3]}))
    assert pd.read_parquet(tmp_path / "v1" / "anchors.parquet")["a"].tolist() == [1, 2]


def test_another_manifest_under_the_same_version_is_refused(tmp_path: Path):
    staging, manifest = _staged_export(tmp_path, "c1")
    write_export_once(staging, tmp_path / "v1", manifest, pd.DataFrame({"a": [1]}))
    staging, manifest = _staged_export(tmp_path, "c1")
    with pytest.raises(ValueError, match="manifest"):
        write_export_once(staging, tmp_path / "v1", {**manifest, "horizons": [1]}, pd.DataFrame({"a": [1]}))

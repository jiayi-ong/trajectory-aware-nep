"""Tests for run folders, metadata, logging and the aggregate-only guard (design 6.11)."""
import dataclasses
import hashlib
import re
from pathlib import Path

import pandas as pd
import pytest

from nep_eval.provenance import REPO_DIR
from nep_traj_analysis.config import load_analysis_config
from nep_traj_analysis.run_files import (
    RunPaths, assert_aggregate_only, check_resume_config, file_key, read_csv, read_metadata,
    resolve, run_paths, set_stage, setup_logging, write_csv, write_metadata, write_text,
)

EXAMPLE = REPO_DIR / "llm-trajectory-analysis" / "configs" / "example.yaml"


def test_resolve_relative_and_absolute(tmp_path: Path) -> None:
    """Relative paths are anchored at the repository root, so the working directory does not matter."""
    assert resolve("outputs/x") == REPO_DIR / "outputs" / "x"
    assert resolve(str(tmp_path)) == tmp_path


def test_run_paths_use_run_id() -> None:
    """Both run folders are named by the run ID."""
    config = load_analysis_config(EXAMPLE)
    paths = run_paths(config)
    assert paths.raw_dir == REPO_DIR / "outputs" / "llm-trajectory-analysis" / config.run_id
    assert paths.results_dir == REPO_DIR / "llm-trajectory-analysis" / "results" / config.run_id


def test_file_key_is_safe_and_stable() -> None:
    """A group ID with characters that are unsafe in file names maps to a fixed hash-based name."""
    key = file_key("a/b:c CON")
    assert key == "g_" + hashlib.sha256("a/b:c CON".encode("utf-8")).hexdigest()[:16]
    assert re.fullmatch(r"g_[0-9a-f]{16}", key)


def test_metadata_identical_in_both_folders(tmp_path: Path) -> None:
    """The metadata file has the same bytes in the raw and the results folder."""
    paths = RunPaths(tmp_path / "raw", tmp_path / "res")
    write_metadata(paths, {"run_id": "r", "stages": {}})
    set_stage(paths, "prepare", {"n_groups": 3})
    raw_bytes = (paths.raw_dir / "run_metadata.yaml").read_bytes()
    assert raw_bytes == (paths.results_dir / "run_metadata.yaml").read_bytes()
    assert read_metadata(paths)["stages"]["prepare"] == {"n_groups": 3}


def test_check_resume_config_ignores_allowed_fields() -> None:
    """Pacing and labelling fields may change on resume; anything else is refused by name."""
    config = load_analysis_config(EXAMPLE)
    saved = dataclasses.asdict(config)
    changed = dataclasses.replace(
        config,
        description="other",
        llm=dataclasses.replace(config.llm, concurrency=8, max_cost_usd=99.0),
    )
    check_resume_config(saved, changed)
    other_model = dataclasses.replace(config, llm=dataclasses.replace(config.llm, model="claude-sonnet-5-5"))
    with pytest.raises(ValueError, match="llm.model"):
        check_resume_config(saved, other_model)


def test_assert_aggregate_only() -> None:
    """Tables with code, rationale, description or row-level ID columns are refused."""
    assert_aggregate_only(pd.DataFrame({"tag": ["x"], "n": [1], "group_id": ["g"]}), "ok")
    for bad in ["rationale", "user_id", "transition_id", "relation_description", "edit_full_file"]:
        with pytest.raises(ValueError, match=bad):
            assert_aggregate_only(pd.DataFrame({bad: [1]}), "t")


def test_write_text_uses_lf(tmp_path: Path) -> None:
    """Text files are written with LF line endings on every platform."""
    write_text(tmp_path / "sub" / "x.md", "a\nb\n")
    assert (tmp_path / "sub" / "x.md").read_bytes() == b"a\nb\n"


def test_write_csv_uses_lf_and_no_index(tmp_path: Path) -> None:
    """CSV files are written with LF line endings and without the pandas index."""
    write_csv(tmp_path / "t.csv", pd.DataFrame({"a": [1, 2]}))
    assert (tmp_path / "t.csv").read_bytes() == b"a\n1\n2\n"


def test_setup_logging_writes_file_without_duplicate_handlers(tmp_path: Path) -> None:
    """The run log is written as UTF-8, and a second setup does not double every line."""
    log = setup_logging(tmp_path)
    log = setup_logging(tmp_path)
    log.info("é once")
    for handler in log.handlers:
        handler.flush()
    text = (tmp_path / "run.log").read_text(encoding="utf-8")
    assert text.count("é once") == 1
    for handler in list(log.handlers):
        handler.close()
        log.removeHandler(handler)


def test_read_csv_keeps_ids_as_text(tmp_path: Path) -> None:
    """IDs that look like numbers or missing-value words survive a write and read unchanged."""
    df = pd.DataFrame({"group_id": ["001", "NA", "None"], "snapshot_id": ["S0", "S1", "S2"],
                       "gap_s": [1.5, float("nan"), 2.0], "note": ["", "x", "null"]})
    write_csv(tmp_path / "t.csv", df)
    back = read_csv(tmp_path / "t.csv")
    assert list(back["group_id"]) == ["001", "NA", "None"]
    assert pd.isna(back.loc[1, "gap_s"]) and back.loc[0, "gap_s"] == 1.5
    assert pd.isna(back.loc[0, "note"]) and back.loc[2, "note"] == "null"

"""Tests for nep_data.runs: saving a finished data-engineering run."""
import json
import os
from pathlib import Path

import pytest

from nep_data.runs import changed_files, copy_documents, copy_files, folder_hashes, relink

COPIED = {"notebooks", "findings", "figures", "protocol.md"}


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


@pytest.fixture
def source(tmp_path: Path) -> dict[str, Path]:
    return {"states/a.parquet": _write(tmp_path / "live" / "states" / "a.parquet", "one"),
            "labels/run_1/labels.csv": _write(tmp_path / "outputs" / "run_1" / "labels.csv", "two")}


def test_files_are_copied_under_their_new_names(source: dict[str, Path], tmp_path: Path):
    copy_files(source, tmp_path / "saved")
    assert (tmp_path / "saved" / "states" / "a.parquet").read_text(encoding="utf-8") == "one"
    assert set(folder_hashes(tmp_path / "saved")) == {"states/a.parquet", "labels/run_1/labels.csv"}


def test_a_saved_run_is_never_overwritten(source: dict[str, Path], tmp_path: Path):
    copy_files(source, tmp_path / "saved")
    _write(source["states/a.parquet"], "changed")
    with pytest.raises(FileExistsError):
        copy_files(source, tmp_path / "saved")
    assert (tmp_path / "saved" / "states" / "a.parquet").read_text(encoding="utf-8") == "one"


def test_copied_files_are_read_only(source: dict[str, Path], tmp_path: Path):
    copy_files(source, tmp_path / "saved")
    copied = tmp_path / "saved" / "states" / "a.parquet"
    assert copied.exists() and not os.access(copied, os.W_OK)


def test_a_missing_source_file_leaves_no_partial_copy(source: dict[str, Path], tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        copy_files({**source, "x": tmp_path / "absent"}, tmp_path / "saved")
    assert not (tmp_path / "saved").exists()


def test_an_untouched_folder_has_no_changed_files(source: dict[str, Path], tmp_path: Path):
    copy_files(source, tmp_path / "saved")
    assert changed_files(tmp_path / "saved", folder_hashes(tmp_path / "saved")) == []


def test_a_changed_byte_a_missing_file_and_a_new_file_are_found(tmp_path: Path):
    for name in ["kept", "edited", "removed"]:
        _write(tmp_path / "saved" / name, "text")
    recorded = folder_hashes(tmp_path / "saved")
    _write(tmp_path / "saved" / "edited", "texT")
    (tmp_path / "saved" / "removed").unlink()
    _write(tmp_path / "saved" / "added", "text")
    assert changed_files(tmp_path / "saved", recorded) == ["added", "edited", "removed"]


@pytest.mark.parametrize("document, target, expected", [
    ("notebooks/a.ipynb", "../../docs/d.md", "../../../../docs/d.md"),          # leaves data_engineering/
    ("protocol.md", "../eda/f.md#part", "../../../eda/f.md#part"),
    ("protocol.md", "exploration/README.md", "../../exploration/README.md"),   # a part that is not copied
    ("notebooks/a.ipynb", "../figures/f.svg", "../figures/f.svg"),             # copied with the run
    ("findings/a.md", "../protocol.md", "../protocol.md"),
    ("notebooks/a.ipynb", "https://example.org/x", "https://example.org/x"),
    ("notebooks/a.ipynb", "#section", "#section"),
])
def test_only_links_that_leave_the_saved_folder_are_corrected(document: str, target: str, expected: str):
    assert relink(f"see [this]({target}) and `x[0](1)`", document, COPIED) == f"see [this]({expected}) and `x[0](1)`"


def test_documents_are_copied_with_corrected_links(tmp_path: Path):
    live, saved = tmp_path / "live", tmp_path / "live" / "runs" / "r1"
    _write(live / "notebooks" / "a.ipynb", json.dumps({"cells": [
        {"cell_type": "markdown", "source": ["# é\n", "[doc](../../docs/d.md)"]},
        {"cell_type": "code", "source": ["f = {'a': g}['a'](../../docs)"]}]}))
    _write(live / "protocol.md", "[old](exploration/README.md)")
    _write(live / "figures" / "f.svg", "<svg/>")
    _write(live / "exploration" / "README.md", "not copied")

    copy_documents(live, saved, ["notebooks", "protocol.md", "figures"])

    cells = json.loads((saved / "notebooks" / "a.ipynb").read_text(encoding="utf-8"))["cells"]
    assert cells[0]["source"] == ["# é\n", "[doc](../../../../docs/d.md)"]
    assert cells[1]["source"] == ["f = {'a': g}['a'](../../docs)"]
    assert (saved / "protocol.md").read_text(encoding="utf-8") == "[old](../../exploration/README.md)"
    assert (saved / "figures" / "f.svg").read_text(encoding="utf-8") == "<svg/>"
    assert not (saved / "exploration").exists()


def test_documents_of_a_saved_run_are_never_overwritten(tmp_path: Path):
    live, saved = tmp_path / "live", tmp_path / "live" / "runs" / "r1"
    _write(live / "protocol.md", "new")
    _write(saved / "protocol.md", "saved")
    with pytest.raises(FileExistsError):
        copy_documents(live, saved, ["protocol.md"])
    assert (saved / "protocol.md").read_text(encoding="utf-8") == "saved"


def test_a_skipped_document_is_not_copied(tmp_path: Path):
    live, saved = tmp_path / "live", tmp_path / "live" / "runs" / "r1"
    _write(live / "results" / "kept.csv", "a")
    _write(live / "results" / "skipped.csv", "a")
    copy_documents(live, saved, ["results"], skip={"results/skipped.csv"})
    assert [p.name for p in (saved / "results").iterdir()] == ["kept.csv"]

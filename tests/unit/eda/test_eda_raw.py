"""Tests for nep_eda.raw: loading the raw DECODE Parquet files and the snapshot table."""
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from nep_eda.raw import REQUIRED_COLUMNS, load_raw, snapshot_table


def make_rows(specs: list[tuple[str, str, int, str]]) -> pd.DataFrame:
    """Builds raw rows from (group ID, edit ID, edit timestamp, file text) tuples; other columns get fixed values."""
    rows = []
    for group_id, edit_id, timestamp, text in specs:
        rows.append({
            "outcome_completion_id": group_id, "outcome_timestamp": 100, "edit_completion_id": edit_id,
            "edit_timestamp": timestamp, "is_outcome": False, "user_id": "u1", "model": "m1",
            "outcome": "x", "outcome_snippet": "x", "outcome_full_snippet": "x", "outcome_full_file": "x\n",
            "edit_snippet": None, "edit_full_file": text, "edit_full_snippet": None,
        })
    return pd.DataFrame(rows, columns=list(REQUIRED_COLUMNS))


def test_version_scheme(tmp_path: Path) -> None:
    make_rows([("g1", "e1", 200, "a\n")]).to_parquet(tmp_path / "b.parquet")
    make_rows([("g2", "e2", 300, "b\n")]).to_parquet(tmp_path / "a.parquet")
    rows, dataset = load_raw(tmp_path)

    listing = "".join(
        f"{name}:{hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()}\n" for name in ("a.parquet", "b.parquet"))
    assert dataset["version"] == hashlib.sha256(listing.encode("utf-8")).hexdigest()
    assert [f["name"] for f in dataset["files"]] == ["a.parquet", "b.parquet"]
    # Files are read in name order, and every row carries its locator.
    assert rows["edit_completion_id"].tolist() == ["e2", "e1"]
    assert rows[["source_file", "source_row"]].values.tolist() == [["a.parquet", 0], ["b.parquet", 0]]


def test_missing_column_raises(tmp_path: Path) -> None:
    make_rows([("g1", "e1", 200, "a\n")]).drop(columns="model").to_parquet(tmp_path / "a.parquet")
    with pytest.raises(ValueError, match="model"):
        load_raw(tmp_path)


def test_no_parquet_files_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path)


def test_snapshot_table_keeps_earliest_row() -> None:
    rows = make_rows([("g1", "e1", 200, "first copy\n"), ("g2", "e1", 200, "second copy\n"),
                      ("g2", "e2", 300, "b\n")])
    rows["source_file"] = ["b.parquet", "a.parquet", "a.parquet"]
    rows["source_row"] = [0, 5, 6]
    snapshots = snapshot_table(rows)

    assert snapshots["edit_completion_id"].tolist() == ["e1", "e2"]
    e1 = snapshots.set_index("edit_completion_id").loc["e1"]
    # The earliest raw row is the first by (source_file, source_row): a.parquet row 5.
    assert e1["edit_full_file"] == "second copy\n"
    assert (e1["n_rows"], e1["n_groups"]) == (2, 2)

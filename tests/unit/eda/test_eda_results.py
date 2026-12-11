"""Tests for nep_eda.results: aggregate-only tables and the provenance record."""
import json
from pathlib import Path

import pandas as pd
import pytest

from nep_eda.results import MAX_LABEL_CHARS, assumption_status, save_provenance, save_table
from nep_eval.provenance import REPO_DIR


def test_save_table_writes_lf(tmp_path: Path) -> None:
    path = tmp_path / "t.csv"
    save_table(pd.DataFrame({"kind": ["a", "b"], "count": [1, 2]}), path)
    assert path.read_bytes() == b"kind,count\na,1\nb,2\n"


def test_save_table_refuses_long_text(tmp_path: Path) -> None:
    table = pd.DataFrame({"label": ["x" * (MAX_LABEL_CHARS + 1)]})
    with pytest.raises(ValueError, match="longer than"):
        save_table(table, tmp_path / "t.csv")


@pytest.mark.parametrize("value", [
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",  # 64 hex characters
    "1e04e82a-05c6-4ed6-b9ba-244e1a598671",                              # a UUID
    "0123456789abcdef0123456789abcdef",                                  # 32 hex characters
])
def test_save_table_refuses_ids(tmp_path: Path, value: str) -> None:
    with pytest.raises(ValueError, match="ID"):
        save_table(pd.DataFrame({"label": [value]}), tmp_path / "t.csv")


def test_save_table_refuses_ids_in_column_names(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ID"):
        save_table(pd.DataFrame({"1e04e82a-05c6-4ed6-b9ba-244e1a598671": [1]}), tmp_path / "t.csv")


def test_provenance_paths_relative(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    settings = {"RAW_DIR": REPO_DIR / "data" / "raw" / "decode", "SEED": 7}
    dataset = {"version": "abc", "files": [{"name": "a.parquet", "sha256": "f", "rows": 1}]}
    record = save_provenance(path, settings, dataset)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == record
    assert saved["settings"] == {"RAW_DIR": "data/raw/decode", "SEED": 7}
    assert saved["dataset"]["version"] == "abc"
    assert "git_commit" in saved


def test_save_table_max_chars_override(tmp_path: Path) -> None:
    statement = "y" * (MAX_LABEL_CHARS + 50)
    save_table(pd.DataFrame({"statement": [statement]}), tmp_path / "t.csv", max_chars=200)
    assert statement in (tmp_path / "t.csv").read_text(encoding="utf-8")


@pytest.mark.parametrize("n_exceptions, denominator, expected", [
    (0, 100, "holds"),
    (1, 1000, "holds with exceptions"),   # 0.1 % of cases
    (10, 1000, "fails"),                  # exactly 1 %: no longer an exception
    (0, 0, "cannot test"),                # nothing to test
])
def test_assumption_status(n_exceptions: int, denominator: int, expected: str) -> None:
    assert assumption_status(n_exceptions, denominator) == expected

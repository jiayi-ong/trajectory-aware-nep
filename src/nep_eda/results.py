"""Writing the committed outputs of an EDA notebook: aggregate tables and the provenance record.

Committed outputs must be aggregates only (eda/README.md): counts, rates and distributions, never code text,
snippet text or IDs. `save_table` enforces the two rules that can be checked mechanically.
"""
import json
import re
from pathlib import Path

import pandas as pd

from nep_eval.provenance import REPO_DIR, collect_provenance

# A string cell longer than this is treated as free text, not a label, and refused.
MAX_LABEL_CHARS = 80
# An assumption with exceptions in fewer than this share of its cases "holds with exceptions"; from here on it fails.
MAX_EXCEPTION_SHARE = 0.01
# Every DECODE ID (group, snapshot and developer) is lowercase hex, with or without dashes, of 32 to 86 characters.
_ID_PATTERN = re.compile(r"[0-9a-f-]{32,}")


def _check_strings(values: list[str], where: str, max_chars: int) -> None:
    """Raises ValueError if any string is longer than max_chars or has the shape of a DECODE ID."""
    for value in values:
        if len(value) > max_chars:
            raise ValueError(f"{where}: a string of {len(value)} characters is longer than {max_chars}")
        if _ID_PATTERN.fullmatch(value):
            raise ValueError(f"{where}: a value has the shape of a DECODE ID")


def save_table(table: pd.DataFrame, path: Path, max_chars: int = MAX_LABEL_CHARS) -> None:
    """Writes an aggregate table as UTF-8 CSV with LF line endings, after checking that it holds no text or IDs.

    Args:
        table: The table. Its index is not written; reset it first if it carries information.
        path: The CSV file to write.
        max_chars: The longest string allowed. Raise it only for tables of sentences written in the notebook
            itself, such as the assumptions table, never for values taken from the data.

    Raises:
        ValueError: If a column name or a string cell is longer than `max_chars`, or looks like an ID.
    """
    _check_strings([str(c) for c in table.columns], "column names", max_chars)
    for column in table.columns:
        strings = [v for v in table[column].tolist() if isinstance(v, str)]
        _check_strings(strings, f"column {column!r}", max_chars)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")


def assumption_status(n_exceptions: int, denominator: int) -> str:
    """Names how well an assumption holds, from the number of cases that break it.

    The rule is the same in every notebook: "holds" with no exception; "holds with exceptions" when the exceptions
    are fewer than `MAX_EXCEPTION_SHARE` of the cases; "fails" otherwise; "cannot test" when there are no cases.

    Args:
        n_exceptions: Cases that break the assumption.
        denominator: All cases the assumption speaks about.

    Returns:
        One of "holds", "holds with exceptions", "fails" or "cannot test".
    """
    if denominator == 0:
        return "cannot test"
    if n_exceptions == 0:
        return "holds"
    return "holds with exceptions" if n_exceptions / denominator < MAX_EXCEPTION_SHARE else "fails"


def _relative(value: object) -> object:
    """Writes a path inside the repository relative to it (with forward slashes); leaves other values as they are."""
    if isinstance(value, Path):
        try:
            return value.resolve().relative_to(REPO_DIR).as_posix()
        except ValueError:
            return value.as_posix()
    return value


def save_provenance(path: Path, settings: dict, dataset: dict) -> dict:
    """Saves what is needed to reproduce a notebook run: code version, environment, data version and settings.

    Args:
        path: The JSON file to write.
        settings: The notebook's parameters, by name. Paths are stored relative to the repository, so the record
            does not carry a personal folder name.
        dataset: The description returned by `load_raw` (version and files).

    Returns:
        The record that was written.
    """
    record = collect_provenance(REPO_DIR)
    record["dataset"] = dataset
    record["settings"] = {name: _relative(value) for name, value in settings.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return record

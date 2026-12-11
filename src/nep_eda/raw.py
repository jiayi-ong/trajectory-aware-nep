"""Loading the raw DECODE rows, and the one-row-per-snapshot table.

A raw row is one (group, snapshot) pair: `outcome_completion_id` names the group (the trajectory that follows one
accepted AI completion) and `edit_completion_id` names the snapshot. The same snapshot can appear in several groups.
"""
import hashlib
from pathlib import Path

import pandas as pd

# The 14 columns of the DECODE Parquet files, in file order.
REQUIRED_COLUMNS = (
    "outcome_completion_id", "outcome_timestamp", "edit_completion_id", "edit_timestamp", "is_outcome", "user_id",
    "model", "outcome", "outcome_snippet", "outcome_full_snippet", "outcome_full_file", "edit_snippet",
    "edit_full_file", "edit_full_snippet",
)


def _sha256_file(path: Path) -> str:
    """Returns the SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_raw(raw_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Reads every Parquet file in a folder, in file-name order, and adds row locators.

    The dataset version is the SHA-256 of the lines "name:sha256" (one per file, each ending in a newline). This is
    the same scheme as `nep_traj_analysis.decode.load_dataset`, so a version printed here can be compared with the
    version recorded by the data-engineering notebooks.

    Args:
        raw_dir: The folder holding the DECODE `*.parquet` files.

    Returns:
        The concatenated rows with `source_file` (file name) and `source_row` (row number inside that file) added,
        and a description: `version` and `files` (each file's name, SHA-256 and row count).

    Raises:
        FileNotFoundError: If the folder has no Parquet files.
        ValueError: If a file lacks one of the required columns.
    """
    paths = sorted(raw_dir.glob("*.parquet"), key=lambda p: p.name)
    if not paths:
        raise FileNotFoundError(f"no *.parquet files in {raw_dir}")
    frames, files = [], []
    for path in paths:
        frame = pd.read_parquet(path)
        missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"{path.name} is missing required columns: {', '.join(missing)}")
        frame["source_file"] = path.name
        frame["source_row"] = range(len(frame))
        frames.append(frame)
        files.append({"name": path.name, "sha256": _sha256_file(path), "rows": len(frame)})
    rows = pd.concat(frames, ignore_index=True)
    listing = "".join(f"{f['name']}:{f['sha256']}\n" for f in files)
    dataset = {"version": hashlib.sha256(listing.encode("utf-8")).hexdigest(), "files": files}
    return rows, dataset


def snapshot_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Keeps one row per snapshot (`edit_completion_id`).

    The fields that belong to the snapshot are taken from its earliest raw row, by (`source_file`, `source_row`).
    Notebook 02 shows that timestamp, AI-completion flag and developer never differ between the copies of a
    snapshot; the file text differs for a few copies (notebook 03 counts them), and this table simply keeps the
    earliest one. No redaction rule is applied.

    Args:
        rows: Raw rows with `source_file` and `source_row`, as returned by `load_raw`.

    Returns:
        Columns `edit_completion_id`, `user_id`, `edit_timestamp`, `is_outcome`, `edit_full_file`, `source_file`,
        `source_row`, `n_rows` (raw rows holding the snapshot) and `n_groups` (distinct groups holding it), sorted by
        `edit_completion_id`.
    """
    earliest = (rows.sort_values(["edit_completion_id", "source_file", "source_row"])
                .drop_duplicates("edit_completion_id"))
    counts = rows.groupby("edit_completion_id").agg(n_rows=("source_row", "size"),
                                                    n_groups=("outcome_completion_id", "nunique"))
    table = earliest[["edit_completion_id", "user_id", "edit_timestamp", "is_outcome", "edit_full_file",
                      "source_file", "source_row"]].merge(counts, left_on="edit_completion_id", right_index=True,
                                                          validate="one_to_one")
    return table.sort_values("edit_completion_id").reset_index(drop=True)

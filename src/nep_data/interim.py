"""Intermediate tables passed from one data-engineering notebook to the next.

Each notebook writes its tables as Parquet into its own folder under the
interim root (gitignored), with a provenance.json. A later notebook reads them
only through read_table, which checks that every input was built from the same
raw dataset version. This keeps each notebook runnable from a fresh kernel,
with its inputs declared, as the eda/ and data_engineering/ READMEs require.
"""
import json
from pathlib import Path

import pandas as pd

__all__ = ["PROVENANCE_FILE", "read_provenance", "read_table", "write_tables"]

PROVENANCE_FILE = "provenance.json"


def write_tables(folder: Path, tables: dict[str, pd.DataFrame], provenance: dict) -> None:
    """Writes each table as <name>.parquet, then provenance.json, into one folder.

    Args:
        folder: The notebook's interim folder; created if missing.
        tables: Table name to DataFrame.
        provenance: Must hold "dataset_version"; any other entries (config,
            git state, input versions) are saved as given.

    Raises:
        ValueError: If provenance lacks "dataset_version".
    """
    if "dataset_version" not in provenance:
        raise ValueError("provenance must hold 'dataset_version'")
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_parquet(folder / f"{name}.parquet", index=False)
    record = {**provenance, "tables": {name: len(frame) for name, frame in tables.items()}}
    (folder / PROVENANCE_FILE).write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")


def read_provenance(folder: Path) -> dict:
    """Reads the provenance.json of one interim folder.

    Raises:
        FileNotFoundError: If the folder has no provenance.json, which means the
            notebook that writes it has not been run.
    """
    return json.loads((folder / PROVENANCE_FILE).read_text(encoding="utf-8"))


def read_table(folder: Path, name: str, dataset_version: str) -> pd.DataFrame:
    """Reads one table, after checking it was built from the expected dataset version.

    Args:
        folder: The interim folder that holds the table.
        name: The table name, without ".parquet".
        dataset_version: The raw dataset version the caller expects.

    Returns:
        The table.

    Raises:
        ValueError: If the folder was built from another dataset version, or
            does not list the table.
    """
    provenance = read_provenance(folder)
    if provenance["dataset_version"] != dataset_version:
        raise ValueError(
            f"{folder.name}: built from dataset {provenance['dataset_version'][:12]}, "
            f"expected {dataset_version[:12]}; re-run the notebook that writes it"
        )
    if name not in provenance["tables"]:
        raise ValueError(f"{folder.name}: no table {name!r}; it has {sorted(provenance['tables'])}")
    return pd.read_parquet(folder / f"{name}.parquet")

"""Run folders, run metadata, logging and file helpers (design 6.11 and 6.13).

Every run has two folders named by its run ID:
- the raw folder (gitignored) holds row-level, code-bearing and large files;
- the results folder (committable) holds aggregate tables, plus one per-transition
  table of numeric features (statistics.boundary_points), with no code and no
  transition or developer IDs.

All text is written as UTF-8 with LF line endings, so files are identical on
Windows and macOS.
"""
import dataclasses
import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

import pandas as pd
import yaml

from nep_eval.provenance import REPO_DIR, collect_provenance
from nep_traj_analysis.config import RESUME_IGNORED_FIELDS, TrajectoryAnalysisConfig

METADATA_FILE = "run_metadata.yaml"
# The pool stage writes results/<run_id>/cumulative/, with this file in place of the run metadata.
CUMULATIVE_DIR = "cumulative"
POOL_METADATA_FILE = "pool_metadata.yaml"
LOGGER_NAME = "nep_traj_analysis"

# Columns that must never reach the results folder: code text, model prose,
# developer IDs and row-level identifiers (design 6.11). Group IDs are allowed.
DENYLIST_COLUMNS = frozenset({
    "user_id", "rationale", "formatting_note", "evidence", "snapshot_id", "transition_id",
    "edit_completion_id", "source_row",
    "edit_full_file", "edit_full_snippet", "edit_snippet",
    "outcome", "outcome_snippet", "outcome_full_snippet", "outcome_full_file",
})


@dataclass(frozen=True)
class RunPaths:
    """The two folders of one run."""

    raw_dir: Path
    results_dir: Path


def resolve(path_text: str) -> Path:
    """Returns an absolute path; a relative path is taken from the repository root."""
    path = Path(path_text)
    return path if path.is_absolute() else REPO_DIR / path


def run_paths(config: TrajectoryAnalysisConfig) -> RunPaths:
    """Returns the raw and results folders of a run."""
    return RunPaths(
        raw_dir=resolve(config.output_root) / config.run_id,
        results_dir=resolve(config.results_root) / config.run_id,
    )


def file_key(group_id: str) -> str:
    """Maps a group ID to a short name that is safe as a file name on every platform.

    Group IDs may contain characters such as "/" or ":" or be reserved names on
    Windows, so they are never used as file names directly.
    """
    return "g_" + hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:16]


def write_text(path: Path, text: str) -> None:
    """Writes UTF-8 text with LF line endings, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    """Writes a table as UTF-8 CSV with LF line endings and no index column."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def read_csv(path: Path) -> pd.DataFrame:
    """Reads a table written by write_csv, keeping ID columns as text.

    Only empty cells count as missing, so IDs such as "001", "NA" or "None"
    are read back exactly as written.
    """
    header = pd.read_csv(path, nrows=0, encoding="utf-8").columns
    id_columns = {c: str for c in header if c.endswith("_id") or c in ("file_key", "target_ref", "evidence_refs")}
    return pd.read_csv(path, encoding="utf-8", dtype=id_columns, keep_default_na=False, na_values=[""])


def build_metadata(config: TrajectoryAnalysisConfig, dataset: dict, versions: dict) -> dict:
    """Builds the run metadata written at the end of the prepare stage.

    Args:
        config: The run config.
        dataset: The dataset description from decode.load_dataset.
        versions: Rule, vocabulary and prompt versions.

    Returns:
        The metadata dict; each later stage adds its own entry under "stages".
    """
    provenance = collect_provenance(REPO_DIR)
    # nep_eval.provenance does not list anthropic, so it is recorded here.
    try:
        provenance["anthropic_version"] = importlib_metadata.version("anthropic")
    except importlib_metadata.PackageNotFoundError:
        provenance["anthropic_version"] = None
    return {
        "run_id": config.run_id,
        "description": config.description,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": dataclasses.asdict(config),
        "provenance": provenance,
        "dataset": dataset,
        "versions": versions,
        "stages": {},
    }


def write_metadata(paths: RunPaths, metadata: dict) -> None:
    """Writes the same metadata file to both run folders."""
    text = yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True)
    write_text(paths.raw_dir / METADATA_FILE, text)
    write_text(paths.results_dir / METADATA_FILE, text)


def read_metadata(paths: RunPaths) -> dict:
    """Reads the metadata from the raw folder."""
    return yaml.safe_load((paths.raw_dir / METADATA_FILE).read_text(encoding="utf-8"))


def set_stage(paths: RunPaths, stage: str, section: dict) -> None:
    """Records one stage's summary in the metadata of both folders."""
    metadata = read_metadata(paths)
    metadata["stages"][stage] = section
    write_metadata(paths, metadata)


def _flatten(value: object, prefix: str = "") -> dict[str, object]:
    """Flattens nested dicts into dotted keys, for example "llm.model"."""
    if not isinstance(value, dict):
        return {prefix: value}
    flat: dict[str, object] = {}
    for key, inner in value.items():
        flat.update(_flatten(inner, f"{prefix}.{key}" if prefix else str(key)))
    return flat


def check_resume_config(saved_config: dict, config: TrajectoryAnalysisConfig) -> None:
    """Refuses to continue a run whose config changed in a way that affects outputs.

    Args:
        saved_config: The config dict stored in run_metadata.yaml.
        config: The config of the current session.

    Raises:
        ValueError: Listing every changed dotted key outside RESUME_IGNORED_FIELDS.
    """
    saved = _flatten(saved_config)
    current = _flatten(dataclasses.asdict(config))
    changed = sorted(
        key for key in set(saved) | set(current)
        if key not in RESUME_IGNORED_FIELDS and saved.get(key) != current.get(key)
    )
    if changed:
        raise ValueError(f"config differs from the saved run config in: {', '.join(changed)}")


def setup_logging(raw_dir: Path) -> logging.Logger:
    """Sends log lines to the console and to raw_dir/run.log.

    Calling it again replaces the handlers, so lines are never written twice.
    """
    log = logging.getLogger(LOGGER_NAME)
    for handler in list(log.handlers):
        handler.close()
        log.removeHandler(handler)
    raw_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(raw_dir / "run.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    return log


def assert_aggregate_only(df: pd.DataFrame, name: str) -> None:
    """Refuses a table that could carry code, model prose or row-level identifiers.

    Args:
        df: A table about to be written to the results folder.
        name: The table name, for the error message.

    Raises:
        ValueError: If a column is denylisted or ends in "_description".
    """
    for column in df.columns:
        if column in DENYLIST_COLUMNS or str(column).endswith("_description"):
            raise ValueError(f"table {name} has column {column}, which is not allowed in the results folder")

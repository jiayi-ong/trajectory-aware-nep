"""Loading the raw DECODE Parquet set and forming ordered trajectories (design 6.3).

Raw columns are never modified. Parsed values go into new columns:
`edit_ts_parsed`, `outcome_ts_parsed` and `is_outcome_parsed`.

A trajectory is one `outcome_completion_id` group. Its rows are ordered by
parsed `edit_timestamp`, with ties broken by `edit_completion_id`, and become
snapshots S0, S1, ... No row is ever dropped from a sequence.
"""
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nep_traj_analysis.run_files import file_key

# The DECODE fields, in the order of the analysis spec's field table.
ID_COLUMNS = ("outcome_completion_id", "edit_completion_id")
REQUIRED_COLUMNS = (
    "outcome_completion_id", "edit_completion_id",
    "edit_timestamp", "outcome_timestamp", "is_outcome",
    "user_id", "model",
    "edit_full_file", "edit_full_snippet", "edit_snippet",
    "outcome", "outcome_snippet", "outcome_full_snippet", "outcome_full_file",
)

TIMESTAMP_REPRS = (
    "epoch_s", "epoch_ms", "datetime_naive", "datetime_tz", "string_naive", "string_tz", "mixed", "empty",
)
TIMESTAMP_COLUMNS = {"edit_timestamp": "edit_ts_parsed", "outcome_timestamp": "outcome_ts_parsed"}

# Representations whose instants are absolute (UTC known) versus local and unknown.
_AWARE_REPRS = {"epoch_s", "epoch_ms", "datetime_tz", "string_tz"}
_NAIVE_REPRS = {"datetime_naive", "string_naive"}

# A time of day followed by "Z" or a numeric offset such as +08:00 or -0500.
_ZONE_SUFFIX = re.compile(r"\d{2}:\d{2}(:\d{2}(\.\d+)?)?\s*(Z|[+-]\d{2}:?\d{2})$")

# Epoch magnitudes: seconds since 1970 stay below 1e11 until the year 5138;
# milliseconds for any date after 1973 lie in [1e11, 1e14).
_EPOCH_MS_LOW = 1e11
_EPOCH_MS_HIGH = 1e14


class MixedTimestampError(ValueError):
    """Raised when a timestamp column mixes representations (rule V_TS_MIXED_REPR)."""


@dataclass(frozen=True)
class Snapshot:
    """One recorded file state. It deliberately has no timestamp field."""

    snapshot_id: str
    edit_completion_id: str
    is_ai_completion: bool | None
    edit_full_file: str
    edit_snippet: str | None
    outcome_variant_id: str | None


@dataclass(frozen=True)
class Trajectory:
    """One ordered group, as shown to the LLM. It deliberately has no timestamps or IDs of people."""

    group_id: str
    file_key: str
    snapshots: tuple[Snapshot, ...]
    outcome_variants: tuple[tuple[str, str], ...]
    ambiguous_pairs: tuple[tuple[str, str], ...]


def _sha256_file(path: Path) -> str:
    """Returns the SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_dataset(dataset_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Reads every Parquet file in a folder and adds source locators.

    Args:
        dataset_dir: The folder holding the DECODE `*.parquet` files.

    Returns:
        The concatenated rows with `source_file` and `source_row` added, and a
        dataset description: folder, version (SHA-256 of the file list) and
        each file's name, SHA-256 and row count.

    Raises:
        FileNotFoundError: If the folder has no Parquet files.
        ValueError: If a file lacks a required column.
        TypeError: If an ID column holds non-text values (nulls are allowed and flagged later).
    """
    paths = sorted(dataset_dir.glob("*.parquet"), key=lambda p: p.name)
    if not paths:
        raise FileNotFoundError(f"no *.parquet files in {dataset_dir}")
    frames, files = [], []
    for path in paths:
        frame = pd.read_parquet(path)
        missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"{path.name} is missing required columns: {', '.join(missing)}")
        frame["source_file"] = path.name
        frame["source_row"] = np.arange(len(frame))
        frames.append(frame)
        files.append({"name": path.name, "sha256": _sha256_file(path), "rows": len(frame)})
    df = pd.concat(frames, ignore_index=True)
    # IDs are compared as text everywhere downstream (validation flags store str(id)). A numeric ID column
    # would silently miss its own validation errors, so it is refused here instead of being converted.
    for column in ID_COLUMNS:
        values = df[column].dropna()
        non_text = values[[not isinstance(v, str) for v in values]]
        if len(non_text):
            raise TypeError(f"{column} must hold text IDs (or nulls); found {len(non_text):,} values of type "
                            f"{type(non_text.iloc[0]).__name__} (column dtype {df[column].dtype})")
    listing ="".join(f"{f['name']}:{f['sha256']}\n" for f in files)
    dataset = {
        "dir": str(dataset_dir),
        "version": hashlib.sha256(listing.encode("utf-8")).hexdigest(),
        "files": files,
    }
    return df, dataset


def _value_kind(value: object) -> str:
    """Classifies one non-null timestamp value into a representation."""
    if isinstance(value, (bool, np.bool_)):
        return "other"
    if isinstance(value, (int, float, np.integer, np.floating)):
        if value < _EPOCH_MS_LOW:
            return "epoch_s"
        return "epoch_ms" if value < _EPOCH_MS_HIGH else "other"
    if isinstance(value, pd.Timestamp):
        return "datetime_tz" if value.tz is not None else "datetime_naive"
    if isinstance(value, str):
        return "string_tz" if _ZONE_SUFFIX.search(value.strip()) else "string_naive"
    return "other"


def _value_kinds(values: pd.Series) -> pd.Series:
    """Returns the representation of every non-null value."""
    return values.dropna().map(_value_kind)


def detect_timestamp_repr(values: pd.Series) -> str:
    """Detects how a timestamp column is represented.

    Numbers below 1e11 are epoch seconds and numbers in [1e11, 1e14) are epoch
    milliseconds. Strings ending in "Z" or an offset are zone-aware. Nulls are
    ignored. Any mix of kinds is "mixed", which stops the run rather than guessing.

    Args:
        values: A raw timestamp column.

    Returns:
        One of TIMESTAMP_REPRS.
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        return "datetime_tz" if getattr(values.dt, "tz", None) is not None else "datetime_naive"
    kinds = set(_value_kinds(values))
    if not kinds:
        return "empty"
    if len(kinds) == 1 and kinds != {"other"}:
        return kinds.pop()
    return "mixed"


def parse_timestamps(values: pd.Series, repr_: str) -> pd.Series:
    """Parses a timestamp column into naive datetime64[ns].

    Epoch and zone-aware values are converted to UTC and then made naive.
    Naive values are kept as recorded; v1 uses only order and differences,
    so a consistent unknown time zone changes no measure (design 6.4).
    Strings must be ISO 8601; anything else becomes NaT and is flagged by
    V_TS_UNPARSEABLE rather than guessed (for example day/month order).

    Args:
        values: A raw timestamp column.
        repr_: Its representation from detect_timestamp_repr.

    Returns:
        A naive datetime64[ns] series with the same index; failures are NaT.
    """
    if repr_ == "mixed":
        raise MixedTimestampError("cannot parse a column with mixed timestamp representations")
    if repr_ == "empty":
        return pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    if repr_ in ("epoch_s", "epoch_ms"):
        numbers = pd.to_numeric(values, errors="coerce")
        parsed = pd.to_datetime(numbers, unit="s" if repr_ == "epoch_s" else "ms", errors="coerce")
    elif repr_ in ("datetime_tz", "string_tz"):
        parsed = pd.to_datetime(values, errors="coerce", utc=True, format="ISO8601").dt.tz_localize(None)
    else:
        parsed = pd.to_datetime(values, errors="coerce", format="ISO8601")
    return parsed.astype("datetime64[ns]")


def _parse_one_bool(value: object) -> bool | None:
    """Parses one is_outcome value, or returns None if it is not a known spelling."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        return {"true": True, "True": True, "false": False, "False": False}.get(value)
    # Floats are accepted because a Parquet integer column with nulls is read as float.
    if isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
        return bool(value)
    return None


def parse_bool(values: pd.Series) -> pd.Series:
    """Parses is_outcome: True, "true", "True" and 1 are True; False, "false", "False" and 0 are False.

    Anything else, including null, becomes None and is flagged by V_BOOL_UNPARSEABLE.
    """
    return pd.Series([_parse_one_bool(v) for v in values], index=values.index, dtype=object)


def add_parsed_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Adds parsed timestamp and boolean columns, leaving the raw columns unchanged.

    Args:
        df: The rows from load_dataset.

    Returns:
        A copy with `edit_ts_parsed`, `outcome_ts_parsed` and `is_outcome_parsed`,
        and the detected representation of each timestamp column.

    Raises:
        MixedTimestampError: If a column mixes representations, or one column is
            zone-aware while the other is naive, so edit and outcome times
            could not be compared (rule V_TS_MIXED_REPR: stop and ask).
    """
    out = df.copy()
    reprs: dict[str, str] = {}
    for raw, parsed in TIMESTAMP_COLUMNS.items():
        repr_ = detect_timestamp_repr(out[raw])
        if repr_ == "mixed":
            counts = _value_kinds(out[raw]).value_counts().to_dict()
            raise MixedTimestampError(f"V_TS_MIXED_REPR: {raw} mixes representations {counts}")
        reprs[raw] = repr_
        out[parsed] = parse_timestamps(out[raw], repr_)
    found = set(reprs.values())
    if found & _AWARE_REPRS and found & _NAIVE_REPRS:
        raise MixedTimestampError(f"V_TS_MIXED_REPR: zone-aware and naive timestamp columns {reprs}")
    out["is_outcome_parsed"] = parse_bool(out["is_outcome"])
    return out, reprs


def order_rows(df: pd.DataFrame, valid_group: pd.Series) -> pd.DataFrame:
    """Orders the rows of every valid group and numbers them from 0.

    Rows are sorted by group, parsed edit time (NaT last) and edit ID. Equal
    times are kept in edit-ID order and reported as ambiguous, never dropped.

    Args:
        df: Rows with parsed columns.
        valid_group: True for rows whose group ID is usable (no V_ID_MISSING on
            outcome_completion_id).

    Returns:
        The kept rows, ordered, with an integer `snapshot_index` per group.
    """
    kept = df[valid_group.astype(bool)]
    ordered = kept.sort_values(
        ["outcome_completion_id", "edit_ts_parsed", "edit_completion_id"], na_position="last", kind="mergesort",
    ).reset_index(drop=True)
    ordered["snapshot_index"] = ordered.groupby("outcome_completion_id", sort=False).cumcount()
    return ordered


def outcome_variant_ids(texts: list[str | None]) -> list[str | None]:
    """Numbers distinct non-null outcome texts O1, O2, ... in order of first appearance."""
    ids: dict[str, str] = {}
    result: list[str | None] = []
    for text in texts:
        if text is None or (isinstance(text, float) and np.isnan(text)):
            result.append(None)
            continue
        if text not in ids:
            ids[text] = f"O{len(ids) + 1}"
        result.append(ids[text])
    return result


def _none_if_null(value: object) -> object:
    """Turns pandas missing values into None."""
    return None if value is None or (not isinstance(value, str) and pd.isna(value)) else value


def build_trajectory(group_rows: pd.DataFrame) -> Trajectory:
    """Builds the LLM-facing view of one ordered group.

    Args:
        group_rows: The rows of one group, as ordered by order_rows.

    Returns:
        The trajectory: snapshots, distinct outcome variants (`outcome_full_file`)
        and consecutive snapshot pairs with equal timestamps.
    """
    group_id = str(group_rows["outcome_completion_id"].iloc[0])
    outcomes = [_none_if_null(v) for v in group_rows["outcome_full_file"]]
    variant_ids = outcome_variant_ids(outcomes)
    snapshots = []
    for position, (row, variant_id) in enumerate(zip(group_rows.itertuples(index=False), variant_ids)):
        snapshots.append(Snapshot(
            snapshot_id=f"S{position}",
            edit_completion_id=str(row.edit_completion_id),
            is_ai_completion=row.is_outcome_parsed,
            edit_full_file=row.edit_full_file,
            edit_snippet=_none_if_null(row.edit_snippet),
            outcome_variant_id=variant_id,
        ))
    variants: dict[str, str] = {}
    for text, variant_id in zip(outcomes, variant_ids):
        if variant_id is not None and variant_id not in variants:
            variants[variant_id] = text
    times = list(group_rows["edit_ts_parsed"])
    ambiguous = tuple(
        (f"S{i - 1}", f"S{i}") for i in range(1, len(times))
        if not pd.isna(times[i]) and times[i] == times[i - 1]
    )
    return Trajectory(
        group_id=group_id,
        file_key=file_key(group_id),
        snapshots=tuple(snapshots),
        outcome_variants=tuple(variants.items()),
        ambiguous_pairs=ambiguous,
    )

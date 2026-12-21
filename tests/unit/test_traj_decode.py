"""Tests for loading DECODE Parquet files and forming trajectories (design 6.3)."""
from pathlib import Path

import pandas as pd
import pytest

from nep_traj_analysis.decode import (
    REQUIRED_COLUMNS, MixedTimestampError, add_parsed_columns, build_trajectory,
    detect_timestamp_repr, load_dataset, order_rows, outcome_variant_ids, parse_bool, parse_timestamps,
)
from traj_helpers import decode_row, write_parquet


def test_required_columns_in_spec_order() -> None:
    """The 14 required fields follow the analysis spec's field table."""
    assert REQUIRED_COLUMNS[:3] == ("outcome_completion_id", "edit_completion_id", "edit_timestamp")
    assert len(REQUIRED_COLUMNS) == 14 and REQUIRED_COLUMNS[-1] == "outcome_full_file"


def test_load_sorted_files_and_locators(tmp_path: Path) -> None:
    """Files are read in name order and every row keeps its file and row position."""
    write_parquet(tmp_path, "b.parquet", [decode_row(edit_completion_id="e3")])
    write_parquet(tmp_path, "a.parquet", [decode_row(edit_completion_id="e1"), decode_row(edit_completion_id="e2")])
    df, info = load_dataset(tmp_path)
    assert list(df["edit_completion_id"]) == ["e1", "e2", "e3"]
    assert list(df["source_file"]) == ["a.parquet", "a.parquet", "b.parquet"]
    assert list(df["source_row"]) == [0, 1, 0]
    assert [f["name"] for f in info["files"]] == ["a.parquet", "b.parquet"]
    assert [f["rows"] for f in info["files"]] == [2, 1]
    assert len(info["version"]) == 64


def test_no_files_raises(tmp_path: Path) -> None:
    """An empty dataset folder stops the run."""
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path)


def test_missing_column_raises(tmp_path: Path) -> None:
    """A file without a required column stops the run and names the column."""
    row = decode_row()
    del row["edit_snippet"]
    write_parquet(tmp_path, "a.parquet", [row])
    with pytest.raises(ValueError, match="edit_snippet"):
        load_dataset(tmp_path)


@pytest.mark.parametrize("values, expected", [
    ([1_700_000_000, 1_700_000_060], "epoch_s"),
    ([1_700_000_000_000, 1_700_000_060_000], "epoch_ms"),
    ([1_700_000_000, 1_700_000_000_000], "mixed"),
    (["2024-01-01T10:00:00", "2024-01-01T10:01:00"], "string_naive"),
    (["2024-01-01T10:00:00Z", "2024-01-01T10:01:00+08:00"], "string_tz"),
    (["2024-01-01T10:00:00Z", "2024-01-01T10:01:00"], "mixed"),
    ([None, None], "empty"),
])
def test_detect_timestamp_repr(values: list, expected: str) -> None:
    """Each representation is recognized, and a mix is reported instead of guessed."""
    assert detect_timestamp_repr(pd.Series(values, dtype=object)) == expected


def test_tz_aware_inputs() -> None:
    """Zone-aware datetimes and offset strings are converted to naive UTC (review focus 1)."""
    s = pd.Series(pd.to_datetime(["2024-01-01T10:00:00Z", "2024-01-01T10:01:00Z"], utc=True))
    assert detect_timestamp_repr(s) == "datetime_tz"
    parsed = parse_timestamps(s, "datetime_tz")
    assert parsed.dt.tz is None and parsed.iloc[0] == pd.Timestamp("2024-01-01 10:00:00")
    assert parsed.dtype == "datetime64[ns]"
    off = pd.Series(["2024-01-01T18:00:00+08:00"])
    assert parse_timestamps(off, "string_tz").iloc[0] == pd.Timestamp("2024-01-01 10:00:00")


def test_epoch_parsing_is_utc() -> None:
    """Epoch seconds and milliseconds give the same naive UTC instant."""
    seconds = parse_timestamps(pd.Series([1_700_000_000]), "epoch_s").iloc[0]
    millis = parse_timestamps(pd.Series([1_700_000_000_000]), "epoch_ms").iloc[0]
    assert seconds == millis == pd.Timestamp("2023-11-14 22:13:20")


def test_unparseable_string_becomes_nat() -> None:
    """A value that does not parse becomes NaT instead of raising."""
    parsed = parse_timestamps(pd.Series(["not a time", "2024-01-01T00:00:00"]), "string_naive")
    assert pd.isna(parsed.iloc[0]) and parsed.iloc[1] == pd.Timestamp("2024-01-01")


def test_parse_bool() -> None:
    """Only the documented spellings of true and false are accepted."""
    out = parse_bool(pd.Series([True, "false", 1, 0, "True", None, "yes"], dtype=object))
    assert list(out) == [True, False, True, False, True, None, None]


def test_mixed_timestamps_stop() -> None:
    """Seconds mixed with milliseconds stop the run, naming the column."""
    df = pd.DataFrame([decode_row(edit_timestamp=1_700_000_000), decode_row(edit_timestamp=1_700_000_000_000)])
    with pytest.raises(MixedTimestampError, match="edit_timestamp"):
        add_parsed_columns(df)


def test_add_parsed_columns_keeps_raw() -> None:
    """Parsed values go into new columns and the raw columns are unchanged."""
    df = pd.DataFrame([decode_row(is_outcome="true")])
    out, reprs = add_parsed_columns(df)
    assert reprs == {"edit_timestamp": "epoch_s", "outcome_timestamp": "epoch_s"}
    assert out.loc[0, "is_outcome"] == "true" and out.loc[0, "is_outcome_parsed"] is True
    assert out.loc[0, "edit_ts_parsed"] == pd.Timestamp("2023-11-14 22:13:20")


def test_order_rows_ties_broken_by_edit_id_and_ambiguous_pairs() -> None:
    """Rows are ordered by time, then edit ID; equal times are kept and reported as ambiguous."""
    rows = [
        decode_row(outcome_completion_id="g", edit_completion_id="e2", edit_timestamp=5),
        decode_row(outcome_completion_id="g", edit_completion_id="e1", edit_timestamp=5),
        decode_row(outcome_completion_id="g", edit_completion_id="e0", edit_timestamp=9),
    ]
    df, _ = add_parsed_columns(pd.DataFrame(rows))
    ordered = order_rows(df, pd.Series(True, index=df.index))
    assert list(ordered["edit_completion_id"]) == ["e1", "e2", "e0"]
    assert list(ordered["snapshot_index"]) == [0, 1, 2]
    trajectory = build_trajectory(ordered)
    assert trajectory.ambiguous_pairs == (("S0", "S1"),)
    assert [s.snapshot_id for s in trajectory.snapshots] == ["S0", "S1", "S2"]


def test_order_rows_drops_only_invalid_groups() -> None:
    """Rows outside the valid-group mask are left out; all other rows are kept."""
    rows = [decode_row(outcome_completion_id="a", edit_completion_id="x"),
            decode_row(outcome_completion_id="null", edit_completion_id="y")]
    df, _ = add_parsed_columns(pd.DataFrame(rows))
    ordered = order_rows(df, pd.Series([True, False], index=df.index))
    assert list(ordered["edit_completion_id"]) == ["x"]


def test_outcome_variant_ids() -> None:
    """Distinct outcome texts are numbered O1, O2 in order of first appearance."""
    assert outcome_variant_ids(["x", "y", None, "x"]) == ["O1", "O2", None, "O1"]


def test_trajectory_has_no_timestamps() -> None:
    """Snapshots carry no timestamp, so prompts cannot leak timing (design decision 7)."""
    df, _ = add_parsed_columns(pd.DataFrame([decode_row(outcome_completion_id="g", is_outcome=True)]))
    trajectory = build_trajectory(order_rows(df, pd.Series(True, index=df.index)))
    snapshot = trajectory.snapshots[0]
    assert not any("time" in field or "ts" == field[-2:] for field in vars(snapshot))
    assert snapshot.is_ai_completion is True and snapshot.outcome_variant_id == "O1"
    assert trajectory.outcome_variants == (("O1", "def f():\n    return 2\n"),)
    assert trajectory.file_key.startswith("g_")


@pytest.mark.parametrize("column", ["outcome_completion_id", "edit_completion_id"])
def test_non_text_ids_fail_fast(tmp_path: Path, column: str) -> None:
    """Numeric IDs would not match the text IDs in the validation flags, so loading refuses them by name."""
    write_parquet(tmp_path, "part-0.parquet", [decode_row(**{column: 7}), decode_row(**{column: None})])
    with pytest.raises(TypeError, match=column):
        load_dataset(tmp_path)

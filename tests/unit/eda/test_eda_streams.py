"""Tests for nep_eda.streams: joining groups that share snapshots into streams."""
import pandas as pd
import pytest

from nep_eda.streams import build_streams


def make_rows(specs: list[tuple[str, str, int, str]]) -> pd.DataFrame:
    """Builds the columns build_streams reads from (group ID, edit ID, edit timestamp, developer) tuples."""
    return pd.DataFrame(specs, columns=["outcome_completion_id", "edit_completion_id", "edit_timestamp", "user_id"])


def test_streams_join_overlapping_groups() -> None:
    rows = make_rows([("g1", "e1", 10, "u1"), ("g1", "e2", 20, "u1"), ("g2", "e2", 20, "u1"), ("g2", "e3", 30, "u1"),
                      ("g3", "e4", 5, "u2")])
    streams = build_streams(rows)

    members = streams.groupby("stream_id")["edit_completion_id"].apply(list).to_dict()
    # Streams are numbered by their first timestamp: e4 (t=5) comes before e1 (t=10).
    assert members == {0: ["e4"], 1: ["e1", "e2", "e3"]}
    assert streams["stream_pos"].tolist() == [0, 0, 1, 2]


def test_stream_positions_order_by_time_then_id() -> None:
    # e2 and e1 tie at t=20; the tie is broken by the edit ID, not by row order.
    rows = make_rows([("g1", "e3", 10, "u1"), ("g1", "e2", 20, "u1"), ("g1", "e1", 20, "u1")])
    streams = build_streams(rows)
    assert streams["edit_completion_id"].tolist() == ["e3", "e1", "e2"]
    assert streams["stream_pos"].tolist() == [0, 1, 2]


def test_repeated_id_in_group_counted_once() -> None:
    rows = make_rows([("g1", "e1", 10, "u1"), ("g1", "e1", 10, "u1"), ("g1", "e2", 20, "u1")])
    streams = build_streams(rows)
    assert streams["edit_completion_id"].tolist() == ["e1", "e2"]


def test_streams_cross_developer_raises() -> None:
    rows = make_rows([("g1", "e1", 10, "u1"), ("g1", "e2", 20, "u1"), ("g2", "e2", 20, "u1"), ("g2", "e3", 30, "u2")])
    with pytest.raises(ValueError, match="developer"):
        build_streams(rows)


def test_snapshot_copies_disagreeing_raises() -> None:
    rows = make_rows([("g1", "e1", 10, "u1"), ("g2", "e1", 11, "u1")])
    with pytest.raises(ValueError, match="copies"):
        build_streams(rows)

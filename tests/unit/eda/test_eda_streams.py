"""Tests for nep_eda.streams: joining groups that share snapshots into streams."""
import pandas as pd
import pytest

from nep_eda.streams import build_streams, stitch_streams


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


def test_stitch_streams_joins_clean_continuations_only() -> None:
    rows = make_rows([
        ("g0", "e1", 10, "u1"), ("g0", "g1", 20, "u1"),   # piece A ends with snapshot g1: the request of group g1
        ("g1", "e3", 30, "u1"), ("g1", "e4", 40, "u1"),   # piece B: g1's rows, after A ends -> stitched to A
        ("h0", "f1", 10, "u2"), ("h0", "h1", 30, "u2"),   # piece C (t 10..30) holds the request of h1 ...
        ("h1", "f3", 20, "u2"), ("h1", "f4", 40, "u2"),   # ... piece D (t 20..40) overlaps C -> kept apart
        ("k0", "k1", 50, "u3"), ("k0", "k2", 60, "u3"),   # the request of k1 is in k1's own piece
        ("k1", "k2", 60, "u3"), ("k1", "k3", 70, "u3"),
    ])
    stitched, links = stitch_streams(build_streams(rows), rows)
    members = stitched.groupby("stream_id")["edit_completion_id"].apply(list).to_dict()
    assert members == {0: ["e1", "g1", "e3", "e4"], 1: ["f1", "h1"], 2: ["f3", "f4"], 3: ["k1", "k2", "k3"]}
    assert stitched.groupby("stream_id")["stream_pos"].apply(list).to_dict()[0] == [0, 1, 2, 3]
    assert stitched.groupby("stream_id")["piece_id"].nunique().tolist() == [2, 1, 1, 1]
    assert dict(zip(links["edit_completion_id"], links["link_status"])) == {
        "g1": "stitched", "h1": "overlapping", "k1": "same piece"}

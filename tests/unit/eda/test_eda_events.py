"""Tests for nep_eda.events: each group's y0, its place in the stream, and the stream steps that contain it."""
import pandas as pd

from nep_eda.events import label_steps, place_events, resolve_outcomes


def make_rows(specs: list[tuple[str, str, int, str | None, str]]) -> pd.DataFrame:
    """Rows from (group, edit ID, outcome timestamp, outcome text, outcome file) tuples; snippets equal the outcome."""
    return pd.DataFrame([
        {"outcome_completion_id": g, "edit_completion_id": e, "outcome_timestamp": t, "outcome": o,
         "outcome_snippet": o, "outcome_full_snippet": o, "outcome_full_file": f}
        for g, e, t, o, f in specs])


def test_resolve_outcomes_sources() -> None:
    rows = make_rows([
        ("g1", "e1", 100, "o1", "Y1"), ("g1", "e1b", 90, "o1", "Y1"),   # own value; two outcome times: keep the earliest
        ("g1", "s1", 100, "o2", "Y2"), ("g2", "s1", 50, "o1", "Y1"),    # s1 is shared: g2 is recovered as (o2, Y2)
        ("g3", "e3", 70, "o3", "Y3"), ("g3", "e3b", 70, "o3", "Y3"),    # g3's unshared rows disagree:
        ("g3", "e4", 70, "o3", "Y3b"),                                  # the variant on more rows represents it
        ("g4", "s2", 60, "o4", "Y4"), ("g5", "s2", 60, "o5", "Y5"),     # two unknown holders: nothing to recover
    ])
    resolved = resolve_outcomes(rows).set_index("outcome_completion_id")
    assert resolved["y0_source"].to_dict() == {"g1": "own", "g2": "recovered", "g3": "representative",
                                               "g4": "unknown", "g5": "unknown"}
    assert resolved.loc["g1", "outcome_timestamp"] == 90
    assert resolved.loc["g2", ["y0", "completion"]].tolist() == ["Y2", "o2"]
    assert resolved.loc["g3", ["y0", "completion"]].tolist() == ["Y3", "o3"]
    assert resolved.loc["g4", ["y0", "completion"]].isna().all()


def test_resolve_outcomes_marks_conflicts() -> None:
    rows = make_rows([
        ("g1", "e1", 10, "a", "A"),
        ("g1", "s1", 10, "x", "X"), ("g2", "s1", 20, "a", "A"),   # g2's y0 would be X here ...
        ("g1", "s2", 10, "z", "Z"), ("g2", "s2", 20, "a", "A"),   # ... and Z here
    ])
    resolved = resolve_outcomes(rows).set_index("outcome_completion_id")
    assert resolved.loc["g2", "y0_source"] == "conflict"
    assert pd.isna(resolved.loc["g2", "y0"])


def test_resolve_outcomes_drops_recoveries_that_a_later_snapshot_contradicts() -> None:
    rows = make_rows([
        ("g1", "e1", 10, "a", "A"), ("g1", "s1", 10, "a", "A"), ("g2", "s1", 20, "x", "X"),   # g2 -> X
        ("g5", "e5", 10, "e", "E"), ("g5", "s4", 10, "e", "E"), ("g4", "s4", 30, "w", "W"),   # g4 -> W
        ("g2", "s3", 20, "x", "X"), ("g4", "s3", 30, "v", "V"),   # s3 holds X and V: no room for g4's W
    ])
    resolved = resolve_outcomes(rows).set_index("outcome_completion_id")
    assert resolved.loc["g2", "y0_source"] == "recovered"
    assert resolved.loc["g4", "y0_source"] == "contradicted"
    assert pd.isna(resolved.loc["g4", "y0"])


def test_place_events() -> None:
    snapshots = pd.DataFrame({
        "stream_id": [0, 0, 0, 0, 0],
        "stream_pos": [0, 1, 2, 3, 4],
        "edit_completion_id": ["g3", "e2", "g2", "e3", "e4"],   # g3 and g2 are the requests of those groups
        "edit_timestamp": [10, 15, 20, 20, 30],
        "edit_full_file": ["A", "A2", "B", "B", "C"],
    })
    events = pd.DataFrame({"outcome_completion_id": ["g1", "g2", "g3", "g4"], "stream_id": [0, 0, 0, 0],
                           "outcome_timestamp": [5, 20, 25, 40]})
    placed = place_events(snapshots, events).set_index("outcome_completion_id")
    # An event goes after every snapshot recorded at or before its time: ties go first.
    assert placed["prev_pos"].tolist() == [-1, 3, 3, 4]
    assert placed["next_pos"].tolist() == [0, 4, 4, 5]
    assert placed["tie"].tolist() == [False, True, False, False]
    assert placed["request_pos"].tolist() == [-1, 2, 0, -1]     # -1: the request is not before it in the stream
    # g2's request is followed only by a repeat of itself; g3's by a changed snapshot, so its y0 is stale.
    assert placed["stale"].tolist() == [False, False, True, False]


def test_label_steps() -> None:
    items = pd.DataFrame({
        "stream_id": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        "kind": ["snapshot", "event", "snapshot", "event", "snapshot", "snapshot", "event", "event", "snapshot",
                 "snapshot", "snapshot"],
        "event_status": [None, "resolved", None, "unresolved", None, None, "resolved", "stale", None, None, None],
        "possible_ai_after": [False, False, False, False, True, False, False, False, False, True, False],
    })
    steps = label_steps(items)
    assert list(zip(steps["source"], steps["target"])) == [(0, 1), (1, 2), (2, 4), (4, 5), (5, 6), (6, 8), (9, 10)]
    assert steps["label"].tolist() == [
        "AI insertion seen",       # snapshot -> y0
        "developer step",          # y0 -> next snapshot
        "AI insertion unseen",     # spans an acceptance whose y0 is not known
        "possible AI insertion",   # out of a marked snapshot whose acceptance is not placed in this stream
        "AI insertion seen",       # snapshot -> y0
        "AI insertion unseen",     # y0 -> snapshot across a stale acceptance
        "possible AI insertion",   # a new stream starts its own chain
    ]

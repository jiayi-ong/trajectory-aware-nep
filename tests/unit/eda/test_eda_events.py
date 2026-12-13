"""Tests for nep_eda.events: each group's y0, its place in the stream, and the stream steps that contain it."""
import pandas as pd

from nep_eda.events import place_events, resolve_outcomes, transition_events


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


def test_place_events() -> None:
    snapshots = pd.DataFrame({"stream_id": [0, 0, 0], "stream_pos": [0, 1, 2], "edit_timestamp": [10, 20, 30]})
    events = pd.DataFrame({"stream_id": [0, 0, 0, 0], "outcome_timestamp": [5, 20, 25, 35]})
    placed = place_events(snapshots, events)
    assert placed["prev_pos"].tolist() == [-1, 0, 1, 2]   # -1: no snapshot before the event
    assert placed["next_pos"].tolist() == [0, 1, 2, 3]    # 3: no snapshot after it (the stream has 3)
    assert placed["tie"].tolist() == [False, True, False, False]


def test_transition_events_uses_the_last_event_of_a_slot() -> None:
    snapshots = pd.DataFrame({"stream_id": [0, 0, 0, 0], "stream_pos": [0, 1, 2, 3],
                              "edit_timestamp": [10, 20, 30, 40]})
    events = pd.DataFrame({
        "outcome_completion_id": ["a", "b", "c", "d", "e"],
        "stream_id": [0, 0, 0, 0, 0],
        "outcome_timestamp": [5, 15, 25, 26, 35],
        "resolved": [True, True, True, False, False],
    })
    steps = transition_events(snapshots, place_events(snapshots, events))
    # Event a comes before the first snapshot and splits no step. The step 0 -> 1 holds b; 1 -> 2 holds c then d,
    # and d (unresolved) comes last; 2 -> 3 holds e (unresolved).
    assert steps["stream_pos"].tolist() == [1, 2, 3]
    assert steps["n_events"].tolist() == [1, 2, 1]
    assert steps["step_class"].tolist() == ["event, last resolved", "event, last unresolved", "event, last unresolved"]


def test_transition_events_without_events() -> None:
    snapshots = pd.DataFrame({"stream_id": [0, 0], "stream_pos": [0, 1], "edit_timestamp": [10, 20]})
    events = pd.DataFrame({"outcome_completion_id": ["a"], "stream_id": [0], "outcome_timestamp": [5],
                           "resolved": [True]})
    steps = transition_events(snapshots, place_events(snapshots, events))
    assert steps["step_class"].tolist() == ["no event"]
    assert steps["n_events"].tolist() == [0]

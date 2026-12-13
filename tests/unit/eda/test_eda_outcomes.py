"""Tests for nep_eda.outcomes: a group's own outcome fields, read from rows that no other group holds."""
import pandas as pd

from nep_eda.outcomes import (OUTCOME_FIELDS, contradicted, leftover, own_outcomes, recover_by_elimination,
                              shared_copies, texts_without)


def make_rows(specs: list[tuple[str, str, str | None, str]]) -> pd.DataFrame:
    """Rows from (group ID, edit ID, outcome text, outcome file) tuples; both snippets equal the outcome text."""
    return pd.DataFrame([
        {"outcome_completion_id": g, "edit_completion_id": e, "outcome": o, "outcome_snippet": o,
         "outcome_full_snippet": o, "outcome_full_file": f}
        for g, e, o, f in specs])


def test_own_outcomes_statuses() -> None:
    rows = make_rows([
        ("g1", "e1", "a", "A"), ("g1", "e2", "a", "A"), ("g1", "s1", "b", "B"),  # s1 is shared with g2
        ("g2", "s1", "a", "A"), ("g2", "e3", "b", "B"),
        ("g3", "e4", "c", "C"), ("g3", "e5", "d", "D"),                           # its unshared rows disagree
        ("g4", "s2", "x", "X"), ("g5", "s2", "y", "Y"),                           # every row of g4 is shared
    ])
    own = own_outcomes(rows).set_index("outcome_completion_id")

    assert own["own_status"].to_dict() == {"g1": "unique", "g2": "unique", "g3": "multiple", "g4": "undefined",
                                           "g5": "undefined"}
    # The shared row s1 carries g2's outcome in g1 and g1's in g2; the own value ignores it.
    assert own.loc["g1", list(OUTCOME_FIELDS)].tolist() == ["a", "a", "a", "A"]
    assert own.loc["g2", "outcome_full_file"] == "B"
    assert own.loc["g1", "n_unshared_rows"] == 2
    assert own.loc["g3", list(OUTCOME_FIELDS)].isna().all()
    assert own.loc["g4", "n_unshared_rows"] == 0


def test_null_outcome_is_a_value() -> None:
    rows = make_rows([("g1", "e1", None, "A"), ("g1", "e2", None, "A")])
    own = own_outcomes(rows).set_index("outcome_completion_id")
    assert own.loc["g1", "own_status"] == "unique"
    assert pd.isna(own.loc["g1", "outcome"])
    assert own.loc["g1", "outcome_full_file"] == "A"


def test_texts_without_removes_each_occurrence_once() -> None:
    assert texts_without("ab-ab", "ab") == ["-ab", "ab-"]
    assert texts_without("aaa", "aa") == ["a", "a"]  # overlapping occurrences each count
    assert texts_without("abc", "x") == []


def test_shared_copies_lists_each_holder_once_in_row_order() -> None:
    rows = make_rows([
        ("g1", "s1", "a", "A"), ("g2", "s1", None, "B"), ("g1", "s1", "z", "Z"),  # g1's second s1 row is a repeat
        ("g1", "e1", "a", "A"),                                                   # unshared: not listed
    ])
    copies = shared_copies(rows, ["outcome", "outcome_full_file"], null="<null>")
    assert list(copies) == ["s1"]
    holders, values = copies["s1"]
    assert holders == ["g1", "g2"]
    assert values == {"outcome": ["a", "<null>"], "outcome_full_file": ["A", "B"]}


def test_leftover() -> None:
    assert leftover(["A", "B", "C"], ["A", "C"]) == "B"
    assert leftover(["A", "A"], ["A"]) == "A"          # a value two holders share
    assert leftover(["A", "B"], ["C"]) is None          # a known value is not among the copies


def test_recover_by_elimination() -> None:
    known = {"g1": "A"}
    copies = [
        (["g1", "g2"], ["B", "A"]),        # g2 is the only unknown holder: B
        (["g2", "g3"], ["C", "B"]),        # g3 can be recovered once g2 is: C, in the second round
        (["g1", "g4"], ["A", "D"]),        # g4 gets D here ...
        (["g1", "g4"], ["A", "E"]),        # ... and E here: a conflict
        (["g1", "g5"], ["X", "Y"]),        # g1's own value is missing among the copies: no answer for g5
        (["g6", "g7"], ["F", "G"]),        # two unknown holders: no answer
    ]
    recovered, conflicts, rounds, inconsistent = recover_by_elimination(copies, known)
    assert recovered == {"g2": "B", "g3": "C"}
    assert conflicts == {"g4"}
    assert rounds == 2
    assert inconsistent == 1                 # the g5 snapshot: a known value missing among the copies


def test_contradicted_blames_only_recovered_values() -> None:
    copies = [
        (["g1", "g2", "g3"], ["A", "B", "C"]),   # g3's recovered X is not among the copies
        (["g1", "g4"], ["A", "D"]),              # g4's recovered A would be a second A: only one is there
        (["g5", "g6"], ["E", "F"]),              # g5 own E, g6 recovered F: consistent
        (["g7", "g8"], ["G", "H"]),              # own values alone disagree with the copies: nobody to blame
    ]
    own = {"g1": "A", "g5": "E", "g7": "Z"}
    recovered = {"g2": "B", "g3": "X", "g4": "A", "g6": "F"}
    assert contradicted(copies, own, recovered) == {"g3", "g4"}

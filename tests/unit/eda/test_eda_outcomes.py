"""Tests for nep_eda.outcomes: a group's own outcome fields, read from rows that no other group holds."""
import pandas as pd

from nep_eda.outcomes import OUTCOME_FIELDS, own_outcomes, texts_without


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

"""Tests for the data validation rules and summary (design 6.4)."""
from pathlib import Path

import pandas as pd
import pytest

from nep_traj_analysis.decode import add_parsed_columns, load_dataset
from nep_traj_analysis.validation import (
    FLAG_COLUMNS, RULES, SUMMARY_COLUMNS, column_profile, is_missing_id, summarize, validate,
)
from traj_helpers import decode_row, write_parquet


def frame(rows: list[dict]) -> pd.DataFrame:
    """Builds a parsed frame from DECODE rows, with source locators."""
    df = pd.DataFrame(rows)
    df["source_file"] = "a.parquet"
    df["source_row"] = range(len(df))
    return add_parsed_columns(df)[0]


def test_sixteen_rules_in_design_order() -> None:
    """The rule table matches design 6.4: 16 stable IDs with fixed severities."""
    assert len(RULES) == 16
    assert RULES[0].rule_id == "V_ID_MISSING" and RULES[-1].rule_id == "V_SYNTAX_NOT_CHECKED"
    severity = {r.rule_id: r.severity for r in RULES}
    assert severity["V_ID_CONFLICT"] == "error" and severity["V_ID_DUPLICATE"] == "warning"
    assert severity["V_NO_AI_COMPLETION"] == "info"


def test_is_missing_id() -> None:
    """Null, blank and placeholder IDs are missing; anything else is not."""
    values = pd.Series([None, " ", "null", "N/A", "abc", "0"], dtype=object)
    assert list(is_missing_id(values)) == [True, True, True, True, False, False]


@pytest.mark.parametrize("rule_id, rows", [
    ("V_ID_MISSING", [decode_row(edit_completion_id="null")]),
    ("V_TS_UNPARSEABLE", [decode_row(edit_timestamp="not a time", outcome_timestamp="2024-01-02T00:00:00"),
                          decode_row(edit_timestamp="2024-01-01T00:00:00", outcome_timestamp="2024-01-02T00:00:00")]),
    ("V_CODE_MISSING", [decode_row(edit_full_file=None)]),
    ("V_BOOL_UNPARSEABLE", [decode_row(is_outcome="yes")]),
    ("V_ID_CONFLICT", [decode_row(edit_completion_id="e"), decode_row(edit_completion_id="e", edit_full_file="other")]),
    ("V_ID_DUPLICATE", [decode_row(edit_completion_id="e"), decode_row(edit_completion_id="e")]),
    ("V_ID_CROSS_GROUP", [decode_row(outcome_completion_id="g1", edit_completion_id="e"),
                          decode_row(outcome_completion_id="g2", edit_completion_id="e")]),
    ("V_TS_TIE", [decode_row(edit_completion_id="a", edit_timestamp=5), decode_row(edit_completion_id="b", edit_timestamp=5)]),
    ("V_META_USER", [decode_row(edit_completion_id="a", user_id="u1"), decode_row(edit_completion_id="b", user_id="u2")]),
    ("V_META_MODEL", [decode_row(edit_completion_id="a", model="m1"), decode_row(edit_completion_id="b", model="m2")]),
    ("V_SNIPPET_EDIT", [decode_row(edit_full_file="abc", edit_snippet="zzz")]),
    ("V_OUTCOME_ROW", [decode_row(outcome_full_file="abc", outcome_snippet="zzz")]),
    ("V_NO_AI_COMPLETION", [decode_row(is_outcome=False)]),
    ("V_EDIT_AFTER_OUTCOME", [decode_row(edit_timestamp=10, outcome_timestamp=5)]),
])
def test_rule_triggers(rule_id: str, rows: list[dict]) -> None:
    """Each rule fires on a row set built to break it."""
    flags = validate(frame(rows))
    assert list(flags.columns) == list(FLAG_COLUMNS)
    assert rule_id in set(flags["rule_id"])


def test_clean_row_triggers_only_dataset_info() -> None:
    """A valid row raises only the dataset-level note that syntax is not checked."""
    assert set(validate(frame([decode_row(is_outcome=True)]))["rule_id"]) == {"V_SYNTAX_NOT_CHECKED"}


def test_conflict_is_not_duplicate() -> None:
    """Rows sharing an edit ID with different content are a conflict only."""
    rows = [decode_row(edit_completion_id="e"), decode_row(edit_completion_id="e", edit_full_file="other")]
    rule_ids = set(validate(frame(rows))["rule_id"])
    assert "V_ID_CONFLICT" in rule_ids and "V_ID_DUPLICATE" not in rule_ids


def test_placeholder_in_code_is_not_missing() -> None:
    """A file whose text is "None" is counted as a placeholder but not as missing code."""
    df = frame([decode_row(edit_full_file="None", edit_snippet="None", edit_full_snippet="None")])
    assert "V_CODE_MISSING" not in set(validate(df)["rule_id"])
    profile = column_profile(df, {"edit_timestamp": "epoch_s", "outcome_timestamp": "epoch_s"})
    assert profile.set_index("column").loc["edit_full_file", "n_placeholder"] == 1


def test_column_profile_counts() -> None:
    """The profile counts nulls, blanks and timestamp parse failures per raw column."""
    rows = [decode_row(edit_timestamp="not a time", outcome_timestamp="2024-01-02T00:00:00", edit_snippet=None),
            decode_row(edit_timestamp="2024-01-01T00:00:00", outcome_timestamp="2024-01-02T00:00:00", edit_snippet=" ")]
    df = frame(rows)
    profile = column_profile(df, {"edit_timestamp": "string_naive", "outcome_timestamp": "string_naive"}).set_index("column")
    assert profile.loc["edit_snippet", "n_null"] == 1 and profile.loc["edit_snippet", "n_empty"] == 1
    assert profile.loc["edit_timestamp", "timestamp_repr"] == "string_naive"
    assert profile.loc["edit_timestamp", "n_parse_failures"] == 1


def test_evidence_never_contains_code() -> None:
    """Evidence describes the problem without quoting code."""
    flags = validate(frame([decode_row(edit_full_file="abc", edit_snippet="SECRET_CODE",
                                       outcome_full_file="xyz", outcome_snippet="SECRET_CODE")]))
    assert not flags["evidence"].str.contains("SECRET_CODE").any()


def test_summary_denominators() -> None:
    """Row rules divide by rows, group rules by groups, and every rule has a row."""
    rows = [
        decode_row(outcome_completion_id="g1", edit_completion_id="a", edit_timestamp=5),
        decode_row(outcome_completion_id="g1", edit_completion_id="b", edit_timestamp=5, edit_snippet="zzz"),
        decode_row(outcome_completion_id="g2", edit_completion_id="c", edit_timestamp=9),
    ]
    flags = validate(frame(rows))
    s = summarize(flags, n_rows=3, n_groups=2, population="all")
    assert list(s.columns) == list(SUMMARY_COLUMNS) and len(s) == 16
    s = s.set_index("rule_id")
    assert (s.loc["V_SNIPPET_EDIT", "denominator"], s.loc["V_SNIPPET_EDIT", "rate"]) == (3, 1 / 3)
    assert (s.loc["V_TS_TIE", "denominator_kind"], s.loc["V_TS_TIE", "rate"]) == ("groups", 0.5)
    assert s.loc["V_ID_CONFLICT", "n_affected"] == 0
    assert (s.loc["V_SYNTAX_NOT_CHECKED", "denominator_kind"], s.loc["V_SYNTAX_NOT_CHECKED", "n_affected"]) == ("dataset", 1)


def test_summary_zero_denominator_is_nan() -> None:
    """With no rows the row and group rates are NaN, not a division error."""
    s = summarize(validate(frame([decode_row()])).iloc[0:0], n_rows=0, n_groups=0, population="sampled")
    assert s.loc[s["denominator_kind"] != "dataset", "rate"].isna().all()


def test_parquet_nulls_are_flagged_not_crashing(tmp_path: Path) -> None:
    """Nulls read back from Parquet are flagged, not raised (review focus 2)."""
    write_parquet(tmp_path, "a.parquet", [decode_row(edit_snippet=None, is_outcome=None, user_id=None)])
    df, _ = load_dataset(tmp_path)
    df, _ = add_parsed_columns(df)
    flags = validate(df)
    assert "V_BOOL_UNPARSEABLE" in set(flags["rule_id"])
    assert "V_SNIPPET_EDIT" not in set(flags["rule_id"])

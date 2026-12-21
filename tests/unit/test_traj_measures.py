"""Tests for the deterministic tables and candidate formatting rules (design 6.5).

Expected values are derived by hand in the comments.
"""
import math

import pandas as pd
import pytest

from nep_eval.diffs import line_work
from nep_traj_analysis.measures import (
    FORMAT_RULES, GROUP_MEASURE_COLUMNS, SNAPSHOT_COLUMNS, TRANSITION_COLUMNS,
    char_similarity, group_measures, normalized_churn, snapshot_table, transition_table,
)
from traj_helpers import decode_row, ordered_frame, traj_rows


def test_normalized_churn() -> None:
    """line_work divided by the lines of both texts; NaN when both are empty."""
    assert normalized_churn("a\nb\n", "a\nc\n") == 0.5        # one replaced line: work 2 / 4 lines
    assert normalized_churn("", "x\n") == 1.0                 # work 1 / 1 line
    assert math.isnan(normalized_churn("", ""))


@pytest.mark.parametrize("a, b, only", [
    ("x = 1  \r\ny\n", "x = 1\ny\n", {"fmt_trailing": True, "fmt_intraline": True, "fmt_all_ws": True}),
    ("x  =  1\n", "x = 1\n", {"fmt_trailing": False, "fmt_intraline": True, "fmt_all_ws": True}),
    ("if a:\n    b\n", "if a:\nb\n", {"fmt_trailing": False, "fmt_intraline": False, "fmt_all_ws": True}),
    ("a\n\nb\n", "a\nb\n", {"fmt_trailing": False, "fmt_intraline": False, "fmt_all_ws": True}),
    ("a\n", "b\n", {"fmt_trailing": False, "fmt_intraline": False, "fmt_all_ws": False}),
])
def test_formatting_rules(a: str, b: str, only: dict[str, bool]) -> None:
    """A change is formatting-only under a rule when the normalized texts are equal."""
    for rule, expected in only.items():
        norm = FORMAT_RULES[rule]
        assert (line_work(a, b) > 0 and norm(a) == norm(b)) is expected, rule


def test_intraline_keeps_indentation() -> None:
    """fmt_intraline collapses inner whitespace but keeps the leading indentation."""
    assert FORMAT_RULES["fmt_intraline"]("    x  =\t1  \n") == "    x = 1\n"


def test_char_similarity() -> None:
    """rapidfuzz ratio / 100: 2 * 2 matching chars / 6 chars."""
    assert char_similarity("abc", "abd") == pytest.approx(4 / 6)


def test_transition_table_restoration_and_formatting() -> None:
    """S2 restores S0; T1 is 60 s after S0 and changes one line (work 2)."""
    t = transition_table(ordered_frame(traj_rows("g", ["a\n", "b\n", "a\n"]))).set_index("transition_id")
    assert list(t.columns) == [c for c in TRANSITION_COLUMNS if c != "transition_id"]
    assert list(t.index) == ["T1", "T2"]
    assert t.loc["T2", "restores_earlier"] and t.loc["T2", "nearest_earlier_id"] == "S0"
    assert t.loc["T2", "nearest_earlier_similarity"] == 1.0 and not t.loc["T1", "restores_earlier"]
    assert t.loc["T1", "nearest_earlier_id"] == "" and math.isnan(t.loc["T1", "nearest_earlier_similarity"])
    assert t.loc["T1", "gap_s"] == 60.0
    assert (t.loc["T1", "lines_added"], t.loc["T1", "lines_removed"], t.loc["T1", "line_work"]) == (1, 1, 2)
    assert t.loc["T1", "fmt_trailing_substantive_line_work"] == 2 and not t.loc["T1", "fmt_trailing_only"]
    assert (t.loc["T1", "from_snapshot"], t.loc["T1", "to_snapshot"]) == ("S0", "S1")


def test_repeated_state_is_not_a_restoration() -> None:
    """S2 equals S0 and S1; T2 changes nothing, so it restores nothing."""
    t = transition_table(ordered_frame(traj_rows("g", ["a\n", "a\n", "a\n"]))).set_index("transition_id")
    assert not t.loc["T2", "restores_earlier"] and t.loc["T2", "line_work"] == 0
    assert math.isnan(t.loc["T2", "normalized_churn"]) is False and t.loc["T2", "normalized_churn"] == 0.0


def test_nearest_earlier_ties_go_to_earliest() -> None:
    """S3 is equally similar to S0 and S1 (both identical to it); the earliest wins."""
    t = transition_table(ordered_frame(traj_rows("g", ["a\n", "a\n", "b\n", "a\n"]))).set_index("transition_id")
    assert t.loc["T3", "nearest_earlier_id"] == "S0"


def test_snapshot_table_ids_and_flags() -> None:
    """Snapshot IDs, duplicates, outcome variants and similarity to the final snapshot."""
    rows = traj_rows("g", ["x", "x", "y"])
    rows[0]["outcome_full_file"], rows[1]["outcome_full_file"], rows[2]["outcome_full_file"] = "o", None, "o"
    for row in rows:
        row["outcome_snippet"] = row["outcome_full_snippet"] = "o"
    s = snapshot_table(ordered_frame(rows))
    assert list(s.columns) == list(SNAPSHOT_COLUMNS)
    assert list(s["snapshot_id"]) == ["S0", "S1", "S2"]
    assert list(s["identical_to_prev"]) == [False, True, False]
    assert s.loc[0, "outcome_variant_id"] == s.loc[2, "outcome_variant_id"] == "O1"
    assert pd.isna(s.loc[1, "outcome_variant_id"])
    assert s.loc[0, "edit_snippet_in_file"] == True  # noqa: E712 (object column)
    assert s.loc[2, "sim_to_final"] == 1.0 and s.loc[0, "sim_to_final"] == 0.0
    assert s.loc[0, "outcome_row_consistent"] == True and s.loc[1, "outcome_row_consistent"] is None  # noqa: E712
    assert math.isnan(s.loc[0, "gap_s"]) and s.loc[1, "gap_s"] == 60.0
    assert list(s["chars"]) == [1, 1, 1] and list(s["lines"]) == [1, 1, 1]


def test_group_measures_counts() -> None:
    """Three rows, two distinct states, one consecutive duplicate, one tied pair, 120 s span."""
    rows = traj_rows("g", ["x", "x", "y"])
    for row, ts in zip(rows, [0, 0, 120]):
        row["edit_timestamp"] = ts
    flags = pd.DataFrame([
        {"group_id": "g", "severity": "warning"}, {"group_id": "g", "severity": "error"},
        {"group_id": "other", "severity": "error"}, {"group_id": None, "severity": "info"},
    ])
    g = group_measures(ordered_frame(rows), flags)
    assert list(g.columns) == list(GROUP_MEASURE_COLUMNS)
    r = g.iloc[0]
    assert (r.n_rows, r.n_unique_snapshots, r.n_consecutive_duplicates, r.total_chars) == (3, 2, 1, 3)
    assert (r.n_timestamp_ties, r.span_s) == (1, 120.0)
    assert (r.n_validation_errors, r.n_validation_warnings) == (1, 1)
    assert (r.n_user_ids, r.n_models, r.n_ai_completions, r.n_outcome_variants_outcome_full_file) == (1, 1, 0, 1)
    assert r.file_key.startswith("g_")


def test_group_measures_one_row_per_group() -> None:
    """Every group gets exactly one row, in group order."""
    rows = traj_rows("b", ["x"]) + traj_rows("a", ["y", "z"])
    g = group_measures(ordered_frame(rows), pd.DataFrame(columns=["group_id", "severity"]))
    assert list(g["group_id"]) == ["a", "b"] and list(g["n_rows"]) == [2, 1]


def test_missing_code_counts_as_zero_chars() -> None:
    """A null edit_full_file adds no characters instead of raising."""
    g = group_measures(ordered_frame([decode_row(outcome_completion_id="g", edit_full_file=None)]),
                       pd.DataFrame(columns=["group_id", "severity"]))
    assert g.iloc[0]["total_chars"] == 0

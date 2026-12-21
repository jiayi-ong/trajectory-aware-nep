"""Tests for the per-trajectory Markdown report (design 6.9, annotate step 4)."""
import pandas as pd

from nep_traj_analysis.annotations import build_tables
from nep_traj_analysis.measures import transition_table
from nep_traj_analysis.reports import REPORT_SECTIONS, markdown_table, render_trajectory_report
from traj_helpers import fake_trajectory_response, ordered_frame, traj_rows

BASE = {"run_id": "r", "group_id": "g", "prompt_name": "trajectory_v1", "prompt_sha": "abc"}
GROUP = {"group_id": "g", "file_key": "g_0123456789abcdef", "n_rows": 3, "total_chars": 6}
FLAGS = pd.DataFrame([{"rule_id": "V_TS_TIE", "severity": "warning", "group_id": "g", "field": "edit_timestamp",
                       "evidence": "2 rows share an edit_timestamp with another row"},
                      {"rule_id": "V_TS_TIE", "severity": "warning", "group_id": "other", "field": "edit_timestamp",
                       "evidence": "not this group"}])


def ok_record() -> dict:
    """An ok record for a three-snapshot trajectory."""
    return {"group_id": "g", "attempt_index": 0, "status": "ok", "parsed": fake_trajectory_response(3, ["O1"])}


def transitions() -> pd.DataFrame:
    """The deterministic transition table of the same three snapshots."""
    return transition_table(ordered_frame(traj_rows("g", ["a\n", "b\n", "a\n"])))


def test_sections_in_order_for_ok_record() -> None:
    """The title comes first, then every fixed section in order, each filled from the tables."""
    record = ok_record()
    text = render_trajectory_report(GROUP, FLAGS, transitions(), build_tables([record], {"g": BASE}), record)
    assert text.startswith("# Trajectory g (g_0123456789abcdef)\n")
    positions = [text.index(f"## {s}") for s in REPORT_SECTIONS]
    assert positions == sorted(positions)
    assert "V_TS_TIE" in text and "not this group" not in text
    assert "| T2 |" in text and "refactor" in text and "matches_final" in text and "flag_only" in text
    assert "whether all snapshots are one file" in text and "status: ok" in text
    assert "unknown: no valid LLM response" not in text


def test_failed_record_marks_unknown() -> None:
    """Without a valid answer, every section after the first says why it is unknown."""
    empty = build_tables([], {})
    text = render_trajectory_report(GROUP, FLAGS, transitions(), empty, {"status": "refusal"})
    assert text.count("unknown: no valid LLM response (status refusal)") == len(REPORT_SECTIONS) - 1
    assert "V_TS_TIE" in text
    text = render_trajectory_report(GROUP, FLAGS, transitions(), empty, None)
    assert "unknown: no valid LLM response (status not attempted)" in text


def test_invalid_output_shows_reasons() -> None:
    """The reasons an answer was rejected appear in the integrity section."""
    record = {"status": "invalid_output", "error_message": "transitions[0].evidence_refs cites S10"}
    text = render_trajectory_report(GROUP, FLAGS, transitions(), build_tables([], {}), record)
    assert "cites S10" in text


def test_markdown_table_escapes() -> None:
    """Pipes are escaped and line breaks inside cells become spaces."""
    assert markdown_table(pd.DataFrame({"a": ["x|y\nz"]})) == "| a |\n|---|\n| x\|y z |"


def test_markdown_table_formats_numbers_and_missing() -> None:
    """Floats are rounded to 3 decimals and missing values are blank."""
    df = pd.DataFrame({"a": [1 / 3, float("nan")], "b": [1, 2]})
    assert markdown_table(df) == "| a | b |\n|---|---|\n| 0.333 | 1 |\n|  | 2 |"


def test_markdown_table_empty() -> None:
    """An empty table is shown as "(no rows)"."""
    assert markdown_table(pd.DataFrame(columns=["a"])) == "(no rows)"

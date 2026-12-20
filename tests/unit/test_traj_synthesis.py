"""Tests for the synthesis prompt input and the cross-trajectory report (design 6.10, steps 2 and 3)."""
import json
from pathlib import Path

import pandas as pd
import pytest

from nep_traj_analysis.annotations import TABLE_COLUMNS
from nep_traj_analysis.prompts import load_prompt
from nep_traj_analysis.run_files import write_csv, write_text
from nep_traj_analysis.statistics import STATISTICS_TABLES
from nep_traj_analysis.synthesis import (
    REPORT_TABLES, SYNTHESIS_FIELDS, load_cumulative_results, load_run_results, render_cross_report, render_synthesis,
    report_section, trajectory_summaries,
)
from traj_helpers import fake_synthesis_response

GROUPS = pd.DataFrame([{"group_id": "g1", "stratum": "[2,4)", "file_key": "g_aaa"},
                       {"group_id": "g2", "stratum": "[4,9)", "file_key": "g_bbb"}])
META = {"run_id": "r1", "description": "a test run",
        "config": {"output_root": "outputs/llm-trajectory-analysis",
                   "llm": {"model": "claude-opus-5-5", "effort": "high"}},
        "versions": {"prompts": {"trajectory_v1": "a" * 64, "synthesis_v1": "b" * 64}}}


def rows(name: str, records: list[dict]) -> pd.DataFrame:
    """An LLM table; unspecified columns are blank."""
    return pd.DataFrame(records, columns=list(TABLE_COLUMNS[name]))


def llm_tables() -> dict[str, pd.DataFrame]:
    """g1 is answered; g2's rows must never appear because g2 is not ok."""
    return {
        "contexts": rows("contexts", [{"group_id": "g1", "context_id": "C1", "description": "the parser",
                                       "confidence": "high"},
                                      {"group_id": "g2", "context_id": "C1", "description": "LEAK"}]),
        "segments": rows("segments", [{"group_id": "g1", "phase_id": "P1", "context_id": "C1",
                                       "start_snapshot": "S0", "end_snapshot": "S2", "n_snapshots": 3,
                                       "intent_summary": "extend the parser", "confidence": "medium"}]),
        "links": rows("links", [
            {"group_id": "g1", "link_id": "T1", "link_type": "boundary", "from_ref": "S0", "to_ref": "S1",
             "label": "none", "rationale": "def f(): return 1"},
            {"group_id": "g1", "link_id": "T2", "link_type": "boundary", "from_ref": "S1", "to_ref": "S2",
             "label": "phase_boundary"},
            {"group_id": "g1", "link_id": "L1", "link_type": "non_adjacent", "from_ref": "S0", "to_ref": "S2",
             "label": "rollback"}]),
        "annotations": rows("annotations", [
            {"group_id": "g1", "scope": "outcome_variant", "target_ref": "O1", "tag": "diverges",
             "tag_kind": "outcome_relation", "description": "adds a branch the trajectory never had"},
            {"group_id": "g1", "scope": "transition", "target_ref": "T1", "tag": "indentation",
             "tag_kind": "formatting_aspect", "description": "re-indented"},
            {"group_id": "g1", "scope": "transition", "target_ref": "T1", "tag": "spacing_within_lines",
             "tag_kind": "formatting_aspect", "description": "re-indented"},
            {"group_id": "g1", "scope": "transition", "target_ref": "T2", "tag": "refactor", "tag_kind": "behavior",
             "rationale": "def f(): return 1"}]),
        "recommendations": rows("recommendations", [{"group_id": "g1", "provisional_action": "flag_only",
                                                     "action_description": "keep and mark"}]),
    }


def stats() -> dict[str, pd.DataFrame]:
    """One small frame per report table."""
    return {name: pd.DataFrame({"stratum": ["all"], "n": [3], "share": [1 / 3]}) for name in REPORT_TABLES}


def test_report_tables_follow_design_order() -> None:
    """validation_summary sits after coverage, then the other statistics (design 6.10 step 1)."""
    assert REPORT_TABLES == ("coverage", "validation_summary", *STATISTICS_TABLES[1:])


def test_trajectory_summaries_ok_groups_only() -> None:
    """One entry per ok group, with model prose but no rationales and no boundary 'none' rows."""
    summaries = trajectory_summaries(llm_tables(), GROUPS, {"g1"})
    assert [s["group_id"] for s in summaries] == ["g1"]
    s = summaries[0]
    assert set(s) == {"group_id", "stratum", "contexts", "phases", "links", "outcome_descriptions",
                      "action_descriptions", "formatting_notes"}
    assert s["stratum"] == "[2,4)" and s["contexts"][0]["description"] == "the parser"
    assert [link["label"] for link in s["links"]] == ["phase_boundary", "rollback"]
    assert s["outcome_descriptions"] == [{"outcome_id": "O1", "provisional_relation": "diverges",
                                          "description": "adds a branch the trajectory never had"}]
    assert s["formatting_notes"] == [{"transition_id": "T1", "aspects": ["indentation", "spacing_within_lines"],
                                      "note": "re-indented"}]
    assert "LEAK" not in json.dumps(summaries) and "def f()" not in json.dumps(summaries)


def test_render_synthesis_has_no_code() -> None:
    """Every table appears as CSV under its name; fixture code text never reaches this prompt."""
    spec = load_prompt("synthesis_v1")
    text = render_synthesis(spec, stats(), trajectory_summaries(llm_tables(), GROUPS, {"g1"}))
    assert "### coverage\n\nstratum,n,share\nall,3," in text and "### cost_summary" in text
    assert '"group_id": "g1"' in text and "def f()" not in text and "$" not in text


def test_cross_report_with_synthesis() -> None:
    """Statistics first, then every interpretation field, with drill-down paths for known groups."""
    record = {"status": "ok", "parsed": fake_synthesis_response(["g1", "g9"])}
    text = render_cross_report(META, stats(), record, {"g1": "g_aaa", "g2": "g_bbb"})
    assert text.startswith("# Cross-trajectory report: r1\n")
    assert text.index("## Statistics") < text.index("### validation_summary") < text.index(
        "## LLM interpretation (synthesis_v1)")
    assert "claude-opus-5-5" in text and "fmt_trailing agrees best" in text
    assert "| g1 | g_aaa | representative | outputs/llm-trajectory-analysis/r1/reports/g_aaa.md |" in text
    assert "| g9 | (not a sampled group) | representative |  |" in text
    assert "| matches_final | The outcome equals the last snapshot. | g1 |" in text


def test_cross_report_without_synthesis() -> None:
    """Review focus 3: the statistics still render and every interpretation field says unknown."""
    text = render_cross_report(META, stats(), {"status": "api_error"}, {})
    assert "## Statistics" in text
    assert text.count("unknown: no valid synthesis response (status api_error)") == len(SYNTHESIS_FIELDS)
    missing = render_cross_report(META, stats(), None, {})
    assert "unknown: no valid synthesis response (status not attempted)" in missing


def test_load_run_results(tmp_path: Path) -> None:
    """Loads every results file; a missing one is named in the error."""
    for name in ("columns", *REPORT_TABLES, "boundary_points"):
        write_csv(tmp_path / f"{name}.csv", pd.DataFrame({"group_id": ["001"], "n": [1]}))
    write_text(tmp_path / "run_metadata.yaml", "run_id: r1\n")
    write_text(tmp_path / "cross_trajectory_report.md", "# report\n")
    results = load_run_results(tmp_path)
    assert results["metadata"]["run_id"] == "r1" and results["report"] == "# report\n"
    assert set(STATISTICS_TABLES) <= set(results) and results["coverage"].loc[0, "group_id"] == "001"
    assert results["boundary_points"].loc[0, "group_id"] == "001"
    (tmp_path / "boundary_points.csv").unlink()
    with pytest.raises(FileNotFoundError, match="boundary_points.csv"):
        load_run_results(tmp_path)
    write_csv(tmp_path / "boundary_points.csv", pd.DataFrame({"group_id": ["001"]}))
    (tmp_path / "uncertainty.csv").unlink()
    with pytest.raises(FileNotFoundError, match="uncertainty.csv"):
        load_run_results(tmp_path)


def test_load_run_results_reads_a_crlf_report(tmp_path: Path) -> None:
    """A Windows checkout (git core.autocrlf) turns the report's LF into CRLF; sections must still be found."""
    for name in ("columns", *REPORT_TABLES, "boundary_points"):
        write_csv(tmp_path / f"{name}.csv", pd.DataFrame({"group_id": ["001"], "n": [1]}))
    write_text(tmp_path / "run_metadata.yaml", "run_id: r1\n")
    (tmp_path / "cross_trajectory_report.md").write_bytes(b"# report\r\n\r\n### Patterns\r\n\r\nText.\r\n")
    report = load_run_results(tmp_path)["report"]
    assert report == "# report\n\n### Patterns\n\nText.\n"
    assert report_section(report, "### Patterns") == "### Patterns\n\nText.\n"


def test_load_cumulative_results(tmp_path: Path) -> None:
    """Loads a pool's metadata and tables; there is no report, and a missing file says to run the pool stage."""
    for name in (*REPORT_TABLES, "boundary_points"):
        write_csv(tmp_path / f"{name}.csv", pd.DataFrame({"group_id": ["001"], "n": [1]}))
    write_text(tmp_path / "pool_metadata.yaml", "through_run_id: r2\n")
    results = load_cumulative_results(tmp_path)
    assert results["metadata"]["through_run_id"] == "r2" and "report" not in results
    assert set(REPORT_TABLES) | {"boundary_points"} <= set(results)
    assert results["boundary_points"].loc[0, "group_id"] == "001"
    (tmp_path / "coverage.csv").unlink()
    with pytest.raises(FileNotFoundError, match="coverage.csv.*pool"):
        load_cumulative_results(tmp_path)


def test_report_section() -> None:
    """A section runs from its heading to the next heading of the same or a higher level."""
    text = render_cross_report(META, stats(), {"status": "ok", "parsed": fake_synthesis_response(["g1"])},
                               {"g1": "g_aaa"})
    labels = report_section(text, "### Proposed outcome-relation labels")
    assert labels.startswith("### Proposed outcome-relation labels") and "matches_final" in labels
    assert "flag_only" not in labels
    whole = report_section(text, "## LLM interpretation (synthesis_v1)")
    assert "### Patterns" in whole and "### Trajectories to review" in whole and "## Statistics" not in whole
    with pytest.raises(KeyError, match="### Nope"):
        report_section(text, "### Nope")

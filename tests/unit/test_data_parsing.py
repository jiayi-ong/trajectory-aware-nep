"""Tests for error-tolerant parsing, the changed-line span and the LLM-label loader of nep_data."""
from pathlib import Path

import pandas as pd
import pytest

from nep_data.edits import changed_blocks, changed_span
from nep_data.labels import load_llm_transitions
from nep_data.parsing import error_node_count, error_spans, make_parser, neutralize_placeholders


def spans(grammar: str, text: str) -> list[tuple[int, int, int]]:
    return error_spans(make_parser(grammar).parse(text.encode("utf-8")).root_node)


def test_valid_code_has_no_error_spans() -> None:
    assert spans("python", "def f(x):\n    return x + 1\n") == []
    assert spans("javascript", "function f(x) {\n  return x + 1;\n}\n") == []
    assert spans("typescript", "function f(x: number): number {\n  return x + 1;\n}\n") == []


def test_unfinished_statement_is_located_on_its_line() -> None:
    """An expression cut off mid-way gives an error span on the line where typing stopped."""
    found = spans("python", "a = 1\nb = (2 +\nc = 3\n")
    assert found and min(start for start, _, _ in found) <= 1 <= max(end for _, end, _ in found)


def test_wrong_grammar_produces_errors() -> None:
    """Python code read with the JavaScript grammar is full of errors, which is what language detection uses."""
    python_code = "def f(x):\n    if x:\n        return [i for i in x]\n"
    assert spans("python", python_code) == []
    assert spans("javascript", python_code)


def test_error_node_count_includes_nested_errors() -> None:
    """Clean code has no error nodes; the wrong grammar leaves more of them than the right one."""
    javascript_code = "}.bind(this), 4000);\nfunction f(x) {\n  const y = [x, x];\n  return y.map(v => v * 2);\n}\n"
    def count(grammar: str, text: str) -> int:
        return error_node_count(make_parser(grammar).parse(text.encode("utf-8")).root_node)
    assert count("python", "def f(x):\n    return x\n") == 0
    assert count("javascript", javascript_code) < count("python", javascript_code)
    assert count("python", javascript_code) >= len(spans("python", javascript_code))


def test_nested_errors_are_counted_once() -> None:
    """Only the outermost ERROR node of a region is reported, so bytes are not double counted."""
    text = "def f(:\n    def g(:\n        pass\n"
    found = spans("python", text)
    assert sum(n for _, _, n in found) <= len(text.encode("utf-8"))


def test_neutralize_placeholders_keeps_positions() -> None:
    """Placeholders become identifiers of the same length, so lines and columns do not move."""
    text = "key = <SECRET>\nname = '<PRIVATE_PERSON>'\n"
    out = neutralize_placeholders(text, ["<SECRET>", "<PRIVATE_PERSON>"])
    assert len(out) == len(text) and out.count("\n") == text.count("\n")
    assert "<SECRET>" not in out and "_SECRET_" in out
    assert spans("python", text) and not spans("python", out)


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("a\nb\nc\n", "a\nb\nc\n", None),          # no change
        ("a\nb\nc\n", "a\nX\nc\n", (1, 1)),        # one line replaced
        ("a\nc\n", "a\nb1\nb2\nc\n", (1, 2)),      # two lines inserted
        ("a\nb\nc\n", "a\nc\n", (1, 1)),           # deletion: the line now at the deletion point
        ("a\nb\n", "a\n", (0, 0)),                 # deletion at the end: clipped to the last line
        ("a\nb\nc\nd\n", "X\nb\nc\nY\n", (0, 3)),  # two separate changes: first to last
        ("", "", None),
    ],
)
def test_changed_span(old: str, new: str, expected: tuple[int, int] | None) -> None:
    assert changed_span(old, new) == expected


def test_changed_blocks_keeps_separate_changes_apart() -> None:
    """Two edits far apart stay two blocks, so the lines between them are not counted as edited."""
    old = "".join(f"line {i}\n" for i in range(50))
    new = old.replace("line 2\n", "line two\n").replace("line 40\n", "")
    assert changed_blocks(old, new) == [(2, 2), (40, 40)]
    assert changed_span(old, new) == (2, 40)
    assert changed_blocks(old, old) == []


def write_run(run_dir: Path, snapshot_ids: list[str]) -> None:
    """Writes the three CSVs that load_llm_transitions reads, for one group "g1" with three snapshots."""
    run_dir.mkdir(parents=True)
    pd.DataFrame({"group_id": "g1", "snapshot_id": ["S0", "S1", "S2"], "edit_completion_id": snapshot_ids}).to_csv(
        run_dir / "snapshots.csv", index=False)
    pd.DataFrame({"group_id": "g1", "link_id": ["T1", "T2", "L1"], "link_type": ["boundary", "boundary", "non_adjacent"],
                  "label": ["none", "context_switch", "rollback"], "confidence": ["high", "medium", "low"]}).to_csv(
        run_dir / "llm_links.csv", index=False)
    pd.DataFrame({"group_id": "g1", "scope": ["transition", "transition", "group"], "target_ref": ["T2", "T2", "g1"],
                  "tag": ["incomplete_edit", "rollback", "suspected_truncation"],
                  "tag_kind": ["behavior", "behavior", "quality_flag"]}).to_csv(run_dir / "llm_annotations.csv", index=False)


def test_load_llm_transitions_maps_labels_to_snapshots(tmp_path: Path) -> None:
    group_obs = pd.DataFrame({"group_id": "g1", "snapshot_index": [0, 1, 2], "obs_id": ["e0", "e1", "e2"],
                              "stream_id": 7, "stream_pos": [0, 2, 3]})
    write_run(tmp_path / "run_a", ["e0", "e1", "e2"])
    table = load_llm_transitions([tmp_path / "run_a"], group_obs)
    assert list(table["transition_index"]) == [1, 2]
    assert list(table["boundary"]) == ["none", "context_switch"]
    assert list(table["from_obs"]) == ["e0", "e1"] and list(table["to_obs"]) == ["e1", "e2"]
    assert list(table["from_pos"]) == [0, 2] and list(table["to_pos"]) == [2, 3]
    assert list(table["tag_incomplete_edit"]) == [False, True]
    assert list(table["tag_rollback"]) == [False, True]


def test_load_llm_transitions_refuses_a_shifted_mapping(tmp_path: Path) -> None:
    """If the run numbered its snapshots differently from group_obs, labels would land on the wrong states."""
    group_obs = pd.DataFrame({"group_id": "g1", "snapshot_index": [0, 1, 2], "obs_id": ["e0", "e1", "e2"],
                              "stream_id": 7, "stream_pos": [0, 1, 2]})
    write_run(tmp_path / "run_a", ["e0", "e2", "e1"])
    with pytest.raises(ValueError, match="snapshot"):
        load_llm_transitions([tmp_path / "run_a"], group_obs)

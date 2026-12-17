"""Tests for nep_traj_analysis.human.responses: reading the exported files back."""
import json
from pathlib import Path

import pytest

from nep_traj_analysis.human.responses import FORMAT, read_responses

SHEET = "s1-0123abcd"
ITEMS = ["H01", "H02", "H03"]
FIELDS = [{"name": "intent_change", "options": ["yes", "no", "unclear"]},
          {"name": "confidence", "options": ["high", "low"]}]


def export(folder: Path, labeller: str, rows: list[tuple], name: str | None = None,
           changes: dict | None = None) -> None:
    """Writes one export as the page does: rows are (item_id, intent_change, confidence, rules_do_not_settle)."""
    data = {"format": FORMAT, "sheet_id": SHEET, "labeller": labeller, "exported_utc": "2026-12-14T10:00:00Z",
            "fields": ["intent_change", "confidence"],
            "items": [{"item_id": i, "intent_change": x, "confidence": c, "rules_do_not_settle": f}
                      for i, x, c, f in rows]}
    data.update(changes or {})
    folder.mkdir(exist_ok=True)
    (folder / (name or f"labels_{SHEET}_{labeller}.json")).write_text(json.dumps(data), encoding="utf-8")


def test_reads_complete_items_and_counts_the_rest(tmp_path: Path) -> None:
    export(tmp_path, "L1", [("H01", "yes", "high", False), ("H02", "no", "", True), ("H03", "", "", False)])
    export(tmp_path, "L2", [("H01", "unclear", "low", True), ("H02", "no", "high", False),
                            ("H03", "yes", "high", False)])
    answers, summary = read_responses(tmp_path, SHEET, ITEMS, FIELDS, None)
    assert answers.values.tolist() == [["L1", "H01", "yes", "high", False], ["L2", "H01", "unclear", "low", True],
                                       ["L2", "H02", "no", "high", False], ["L2", "H03", "yes", "high", False]]
    assert summary[["labeller", "complete", "incomplete", "empty"]].values.tolist() == [["L1", 1, 1, 1],
                                                                                        ["L2", 3, 0, 0]]


@pytest.mark.parametrize("changes, match", [
    ({"format": "other"}, "format"),
    ({"sheet_id": "s1-ffffffff"}, "sheet"),
    ({"labeller": ""}, "labeller code"),
    ({"labeller": "Jane Doe"}, "labeller code"),
    ({"fields": ["intent_change"]}, "fields"),
])
def test_refuses_a_file_of_another_kind(tmp_path: Path, changes: dict, match: str) -> None:
    export(tmp_path, "L1", [("H01", "yes", "high", False)], changes=changes)
    with pytest.raises(ValueError, match=match):
        read_responses(tmp_path, SHEET, ITEMS, FIELDS, None)


@pytest.mark.parametrize("rows", [
    [("H09", "yes", "high", False)],                              # unknown item
    [("H01", "yes", "high", False), ("H01", "no", "low", False)],   # repeated item
    [("H01", "maybe", "high", False)],                            # value outside the options
])
def test_refuses_bad_items(tmp_path: Path, rows: list[tuple]) -> None:
    export(tmp_path, "L1", rows)
    with pytest.raises(ValueError):
        read_responses(tmp_path, SHEET, ITEMS, FIELDS, None)


def test_refuses_two_files_of_one_labeller(tmp_path: Path) -> None:
    export(tmp_path, "L1", [("H01", "yes", "high", False)], name="a.json")
    export(tmp_path, "L1", [("H01", "no", "high", False)], name="b.json")
    with pytest.raises(ValueError, match="two files"):
        read_responses(tmp_path, SHEET, ITEMS, FIELDS, None)


def test_refuses_an_empty_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_responses(tmp_path, SHEET, ITEMS, FIELDS, None)


ASSIGNED = {"L1": ["H01", "H02"], "L2": ["H02", "H03"]}


def test_with_assignments_counts_against_the_assigned_items(tmp_path: Path) -> None:
    export(tmp_path, "L1", [("H01", "yes", "high", False), ("H02", "", "", False)])
    export(tmp_path, "L2", [("H02", "no", "low", False), ("H03", "yes", "high", True)])
    answers, summary = read_responses(tmp_path, SHEET, ITEMS, FIELDS, ASSIGNED)
    assert answers[["labeller", "item_id"]].values.tolist() == [["L1", "H01"], ["L2", "H02"], ["L2", "H03"]]
    assert summary[["labeller", "assigned", "complete", "incomplete", "empty"]].values.tolist() == [
        ["L1", 2, 1, 0, 1], ["L2", 2, 2, 0, 0]]


@pytest.mark.parametrize("labeller, rows, match", [
    ("L9", [("H01", "yes", "high", False)], "not assigned"),                           # a code without items
    ("L1", [("H01", "yes", "high", False), ("H03", "no", "low", False)], "not assigned to"),  # another code's item
])
def test_with_assignments_refuses_files_made_for_another_assignment(tmp_path: Path, labeller: str, rows: list,
                                                                    match: str) -> None:
    export(tmp_path, labeller, rows)
    with pytest.raises(ValueError, match=match):
        read_responses(tmp_path, SHEET, ITEMS, FIELDS, ASSIGNED)

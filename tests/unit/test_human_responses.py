"""Tests for nep_traj_analysis.human.responses: reading the exported files back."""
import json
from pathlib import Path

import pytest

from nep_traj_analysis.human.responses import FORMAT, read_responses

SHEET = "s1-0123abcd"
ASSIGNED = {"L1": ["H01", "H02", "H03"], "L2": ["H02", "H03"]}
FIELDS = [{"name": "intent_change", "options": ["yes", "no", "unclear"]},
          {"name": "confidence", "options": ["high", "low"]}]


def export(folder: Path, labeller: str, rows: list[tuple], name: str | None = None,
           changes: dict | None = None) -> None:
    """Writes one export as the page does: rows are (item_id, intent_change, confidence, skipped, not settled)."""
    data = {"format": FORMAT, "sheet_id": SHEET, "labeller": labeller, "exported_utc": "2026-12-18T10:00:00Z",
            "fields": ["intent_change", "confidence"],
            "items": [{"item_id": i, "intent_change": x, "confidence": c, "skipped": s, "rules_do_not_settle": f}
                      for i, x, c, s, f in rows]}
    data.update(changes or {})
    folder.mkdir(exist_ok=True)
    (folder / (name or f"labels_{SHEET}_{labeller}.json")).write_text(json.dumps(data), encoding="utf-8")


def test_every_assigned_item_gets_a_status(tmp_path: Path) -> None:
    export(tmp_path, "L1", [("H01", "yes", "high", False, True), ("H02", "no", "", False, False),
                            ("H03", "", "", True, False)])
    answers, summary = read_responses(tmp_path, SHEET, ASSIGNED, FIELDS, [])
    assert answers.values.tolist() == [
        ["L1", "H01", "labelled", "yes", "high", True], ["L1", "H02", "incomplete", "", "", False],
        ["L1", "H03", "skipped", "", "", False],
        ["L2", "H02", "not answered", "", "", False], ["L2", "H03", "not answered", "", "", False]]
    assert summary[["labeller", "file", "assigned", "labelled", "skipped", "incomplete", "not answered"]] \
        .values.tolist() == [["L1", "labels_s1-0123abcd_L1.json", 3, 1, 1, 1, 0], ["L2", "no file yet", 2, 0, 0, 0, 2]]


def test_a_skip_wins_over_answers_given_before_it(tmp_path: Path) -> None:
    export(tmp_path, "L2", [("H02", "yes", "high", True, False), ("H03", "yes", "low", False, False)])
    answers, _ = read_responses(tmp_path, SHEET, {"L2": ["H02", "H03"]}, FIELDS, [])
    assert answers[["status", "intent_change"]].values.tolist() == [["skipped", ""], ["labelled", "yes"]]


@pytest.mark.parametrize("changes, match", [
    ({"format": "human_labels_v1"}, "format"),
    ({"sheet_id": "s1-ffffffff"}, "sheet"),
    ({"labeller": "L9"}, "not assigned"),
    ({"fields": ["intent_change"]}, "fields"),
])
def test_refuses_a_file_of_another_kind(tmp_path: Path, changes: dict, match: str) -> None:
    export(tmp_path, "L1", [("H01", "yes", "high", False, False)], changes=changes)
    with pytest.raises(ValueError, match=match):
        read_responses(tmp_path, SHEET, ASSIGNED, FIELDS, [])


@pytest.mark.parametrize("labeller, rows", [
    ("L1", [("H09", "yes", "high", False, False)]),                                          # unknown item
    ("L2", [("H01", "yes", "high", False, False)]),                                          # another person's item
    ("L1", [("H01", "yes", "high", False, False), ("H01", "no", "low", False, False)]),      # repeated item
    ("L1", [("H01", "maybe", "high", False, False)]),                                        # outside the options
])
def test_refuses_bad_items(tmp_path: Path, labeller: str, rows: list[tuple]) -> None:
    export(tmp_path, labeller, rows)
    with pytest.raises(ValueError):
        read_responses(tmp_path, SHEET, ASSIGNED, FIELDS, [])


def test_refuses_two_files_of_one_labeller(tmp_path: Path) -> None:
    export(tmp_path, "L1", [("H01", "yes", "high", False, False)], name="a.json")
    export(tmp_path, "L1", [("H01", "no", "high", False, False)], name="b.json")
    with pytest.raises(ValueError, match="two files"):
        read_responses(tmp_path, SHEET, ASSIGNED, FIELDS, [])


def test_a_person_who_did_not_take_part_skipped_every_step(tmp_path: Path) -> None:
    export(tmp_path, "L1", [("H01", "yes", "high", False, False)])
    answers, summary = read_responses(tmp_path, SHEET, ASSIGNED, FIELDS, ["L2"])
    assert answers[answers["labeller"] == "L2"].values.tolist() == [
        ["L2", "H02", "skipped", "", "", False], ["L2", "H03", "skipped", "", "", False]]
    assert summary.set_index("labeller").loc["L2", ["file", "assigned", "labelled", "skipped", "not answered"]] \
        .tolist() == ["did not take part", 2, 0, 2, 0]


def test_refuses_a_file_from_a_person_who_did_not_take_part(tmp_path: Path) -> None:
    export(tmp_path, "L2", [("H02", "yes", "high", False, False)])
    with pytest.raises(ValueError, match="collect.skipped"):
        read_responses(tmp_path, SHEET, ASSIGNED, FIELDS, ["L2"])


def test_refuses_an_empty_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_responses(tmp_path, SHEET, ASSIGNED, FIELDS, [])

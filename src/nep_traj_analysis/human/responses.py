"""Reads the exported files back from the batch's responses folder.

The files are collected by hand: each person exports a JSON file from their page and sends it back, and it is saved in
the responses folder. One file per person: a later export replaces the earlier file by hand, so that a stale export is
never read beside a newer one. Every answer is a fixed choice, so the files are read without interpretation.
"""
import json
from pathlib import Path

import pandas as pd

from nep_traj_analysis.reconcile.rules import LABELLED, SKIPPED

FORMAT = "human_labels_v2"
FLAG = "rules_do_not_settle"
INCOMPLETE, NOT_ANSWERED = "incomplete", "not answered"
STATUSES = [LABELLED, SKIPPED, INCOMPLETE, NOT_ANSWERED]


def read_export(path: Path, sheet_id: str, assigned: dict[str, list[str]],
                fields: list[dict]) -> tuple[str, pd.DataFrame]:
    """Reads and checks one exported file.

    Args:
        path: The exported JSON file.
        sheet_id: The batch's sheet_id; files made for another sample or assignment are refused.
        assigned: Each person's item IDs.
        fields: The form's fields, from sheet.form_fields.

    Returns:
        The person's code, and one row per item in the file: item_id, one column per field ("" if unanswered),
        skipped and rules_do_not_settle.

    Raises:
        ValueError: If the file is of another format or sheet, its code or one of its items is not assigned, an item
            is repeated, the fields differ, or a value is outside a field's options.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    names = [field["name"] for field in fields]
    for key, expected in [("format", FORMAT), ("sheet_id", sheet_id), ("fields", names)]:
        if data.get(key) != expected:
            raise ValueError(f"{path.name}: {key} {data.get(key)!r}, expected {expected!r}")
    labeller = data.get("labeller")
    if labeller not in assigned:
        raise ValueError(f"{path.name}: labeller {labeller!r} is not assigned; codes: {sorted(assigned)}")
    rows = pd.DataFrame(data["items"], columns=["item_id", *names, "skipped", FLAG])
    others = sorted(set(rows["item_id"]) - set(assigned[labeller]))
    if others or not rows["item_id"].is_unique:
        raise ValueError(f"{path.name}: items {others} are not assigned to {labeller!r}, or an item is repeated")
    for field in fields:
        bad = sorted(set(rows[field["name"]]) - set(field["options"]) - {""})
        if bad:
            raise ValueError(f"{path.name}: {field['name']} has values {bad} outside {field['options']}")
    return labeller, rows.astype({"skipped": bool, FLAG: bool})


def _status(row: dict, names: list[str]) -> str:
    """A step's status. Only a step with every field answered is labelled; a skip wins over any answers."""
    if row["skipped"]:
        return SKIPPED
    answered = sum(row[name] != "" for name in names)
    return LABELLED if answered == len(names) else INCOMPLETE if answered else NOT_ANSWERED


def read_responses(folder: Path, sheet_id: str, assigned: dict[str, list[str]], fields: list[dict],
                   skipped: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reads every exported file. Every assigned step gets a row, also for people who have not sent a file.

    Args:
        folder: The responses folder.
        sheet_id: The batch's sheet_id.
        assigned: Each person's item IDs.
        fields: The form's fields.
        skipped: The people who did not take part (`collect.skipped`). All their steps count as skipped.

    Returns:
        The answers: one row per person and assigned step, with labeller, item_id, status (one of STATUSES), one
        column per field ("" unless labelled) and rules_do_not_settle. And a summary: one row per person, with the
        file, its export time, the number of assigned steps, and the number in each status.

    Raises:
        FileNotFoundError: If the folder holds no JSON file.
        ValueError: If a file fails read_export, two files carry the same code, or a file comes from someone in
            `skipped`.
    """
    paths = sorted(folder.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"{folder} holds no exported labels")
    names = [field["name"] for field in fields]
    files: dict[str, tuple[str, pd.DataFrame]] = {}
    for path in paths:
        labeller, rows = read_export(path, sheet_id, assigned, fields)
        if labeller in files:
            raise ValueError(f"labeller {labeller!r} has two files, {files[labeller][0]} and {path.name}; keep one")
        if labeller in skipped:
            raise ValueError(f"{path.name} comes from {labeller!r}, who is listed in collect.skipped")
        files[labeller] = path.name, rows

    blank = {**dict.fromkeys(names, ""), "skipped": False, FLAG: False}
    answers, summary = [], []
    for labeller, item_ids in assigned.items():
        absent = labeller in skipped
        name, rows = files.get(labeller, ("did not take part" if absent else "no file yet",
                                          pd.DataFrame(columns=["item_id"])))
        given = {row["item_id"]: row for row in rows.to_dict("records")}
        statuses = []
        for item_id in sorted(item_ids):
            row = {**blank, "skipped": absent, **given.get(item_id, {})}
            statuses.append(_status(row, names))
            labelled = statuses[-1] == LABELLED
            answers.append({"labeller": labeller, "item_id": item_id, "status": statuses[-1],
                            **{n: row[n] if labelled else "" for n in names}, FLAG: row[FLAG]})
        summary.append({"labeller": labeller, "file": name, "assigned": len(item_ids),
                        **{status: statuses.count(status) for status in STATUSES}})
    return pd.DataFrame(answers), pd.DataFrame(summary)

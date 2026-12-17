"""Reads the labellers' exported files back from the sheet's responses folder (human labelling design, section 4).

The files are collected by hand: each labeller exports a JSON file from the page and sends it back, and it is saved in
the responses folder. One file per labeller: a later export replaces the earlier file by hand, so that a stale export
is never read alongside a newer one. Every answer is a fixed choice, so the files are read without interpretation.
"""
import json
import re
from pathlib import Path

import pandas as pd

from nep_traj_analysis.human.config import CODE_PATTERN

FORMAT = "human_labels_v1"
FLAG = "rules_do_not_settle"


def read_export(path: Path, sheet_id: str, item_ids: list[str],
                fields: list[dict]) -> tuple[str, str | None, pd.DataFrame]:
    """Reads and checks one exported file.

    Args:
        path: The exported JSON file.
        sheet_id: The sheet's ID; files of other sheets are refused.
        item_ids: The sheet's item IDs.
        fields: The sheet's fields, from sheet.form_fields.

    Returns:
        The labeller code, the export time, and one row per item in the file: item_id, one column per field ("" if
        unanswered) and rules_do_not_settle.

    Raises:
        ValueError: If the file is of another format or sheet, has no valid labeller code, lists other fields, holds
            an unknown or repeated item, or a value outside a field's options.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    where = path.name
    if data.get("format") != FORMAT:
        raise ValueError(f"{where}: format {data.get('format')!r}, expected {FORMAT!r}")
    if data.get("sheet_id") != sheet_id:
        raise ValueError(f"{where}: sheet {data.get('sheet_id')!r}, expected {sheet_id!r}")
    labeller = data.get("labeller") or ""
    if not re.fullmatch(CODE_PATTERN, labeller):
        raise ValueError(f"{where}: labeller code {labeller!r} is not 1 to 16 letters, digits, '-' or '_'")
    names = [field["name"] for field in fields]
    if data.get("fields") != names:
        raise ValueError(f"{where}: fields {data.get('fields')}, expected {names}")
    rows = pd.DataFrame(data["items"], columns=["item_id", *names, FLAG])
    unknown = set(rows["item_id"]) - set(item_ids)
    if unknown or not rows["item_id"].is_unique:
        raise ValueError(f"{where}: unknown items {sorted(unknown)} or a repeated item")
    for field in fields:
        bad = set(rows[field["name"]]) - set(field["options"]) - {""}
        if bad:
            raise ValueError(f"{where}: {field['name']} has values {sorted(bad)} outside {field['options']}")
    rows[FLAG] = rows[FLAG].astype(bool)
    return labeller, data.get("exported_utc"), rows


def read_responses(folder: Path, sheet_id: str, item_ids: list[str], fields: list[dict],
                   assignments: dict[str, list[str]] | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reads every exported file in the responses folder. Only complete items count as answers.

    An item is complete when every field is answered. An item with some fields answered is incomplete; it is
    counted but not used, because a partial answer may be one the labeller had not finished.

    Args:
        folder: The responses folder.
        sheet_id: The sheet's ID.
        item_ids: The sheet's item IDs.
        fields: The sheet's fields.
        assignments: Each labeller code's item IDs, from key/assignment.csv, or None for a sheet without an
            assignment, where every labeller is assigned every item.

    Returns:
        The answers: one row per labeller and complete item, with labeller, item_id, one column per field and
        rules_do_not_settle, sorted by labeller and item. And a summary: one row per file, with labeller, file,
        exported_utc, the number of assigned items, and the numbers of those that are complete, incomplete and empty.

    Raises:
        FileNotFoundError: If the folder holds no JSON file.
        ValueError: If a file fails read_export, two files carry the same labeller code, or, with assignments, a
            file's code is not assigned or the file holds an item not assigned to its code. The page exports only a
            code's own items, so either means the file was not made for this assignment.
    """
    paths = sorted(folder.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"{folder} holds no exported labels")
    names = [field["name"] for field in fields]
    answers, summary, seen = [], [], {}
    for path in paths:
        labeller, exported_utc, rows = read_export(path, sheet_id, item_ids, fields)
        if labeller in seen:
            raise ValueError(f"labeller {labeller!r} has two files, {seen[labeller]} and {path.name}; keep one")
        seen[labeller] = path.name
        if assignments is None:
            assigned = item_ids
        elif labeller not in assignments:
            raise ValueError(f"{path.name}: labeller code {labeller!r} is not assigned; codes: {sorted(assignments)}")
        else:
            assigned = assignments[labeller]
            outside = sorted(set(rows["item_id"]) - set(assigned))
            if outside:
                raise ValueError(f"{path.name}: items {outside} are not assigned to {labeller!r}")
        answered = (rows[names] != "").sum(axis=1)
        complete = rows[answered == len(names)]
        answers.append(complete.assign(labeller=labeller))
        summary.append({"labeller": labeller, "file": path.name, "exported_utc": exported_utc,
                        "assigned": len(assigned), "complete": len(complete),
                        "incomplete": int(((answered > 0) & (answered < len(names))).sum()),
                        "empty": len(assigned) - int((answered > 0).sum())})
    table = pd.concat(answers, ignore_index=True)[["labeller", "item_id", *names, FLAG]]
    return table.sort_values(["labeller", "item_id"]).reset_index(drop=True), pd.DataFrame(summary)

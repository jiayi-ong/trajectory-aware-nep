"""Joins the LLM's labels and people's answers into one table, all_labels.csv.

This table is all that reconciling reads, so it repeats each step's keys, stratum and inclusion probability on every
row. Another way of gathering labels only has to write the same columns.
"""
from collections.abc import Callable

import pandas as pd

from nep_traj_analysis.human.draw import KEY_COLUMNS
from nep_traj_analysis.human.responses import FLAG
from nep_traj_analysis.reconcile.rules import HUMAN, LABELLED, LLM


def all_labels(items: pd.DataFrame, assignment: pd.DataFrame, llm_labels: dict[str, pd.DataFrame],
               answers: pd.DataFrame, fields: list[str], cut_label: Callable[[str, str], str],
               prompt_sha: str) -> pd.DataFrame:
    """One row per labeller and assigned step.

    Args:
        items: The batch's steps, with KEY_COLUMNS.
        assignment: From assign.assign_items: labeller and item_id.
        llm_labels: Each LLM run's labels.csv, by run ID. Labels outside the run's assigned steps are left out.
        answers: From responses.read_responses.
        fields: The form's field names.
        cut_label: The prompt's rule from intent_change and file_identity to cut, so that people's cuts and the LLM's
            are derived in the same way.
        prompt_sha: The hash of the prompt whose rules everyone labelled by.

    Returns:
        KEY_COLUMNS, prompt_sha, labeller, kind, status, the fields, cut, rules_do_not_settle and evidence (the LLM's
        note; "" for people). Rows follow the order of the assignment's labellers, then item_id.
    """
    mine = assignment[["labeller", "item_id"]].merge(items[KEY_COLUMNS], on="item_id", validate="many_to_one")
    parts = []
    for run, labels in llm_labels.items():
        part = mine[mine["labeller"] == run].merge(labels[["window_id", "t", *fields, "evidence"]],
                                                   on=["window_id", "t"], how="left", validate="one_to_one")
        assert part[fields].notna().all(axis=None), f"{run} did not label every step assigned to it"
        parts.append(part.assign(kind=LLM, status=LABELLED, **{FLAG: False}))
    parts.append(mine[~mine["labeller"].isin(llm_labels)]
                 .merge(answers, on=["labeller", "item_id"], how="left", validate="one_to_one")
                 .assign(kind=HUMAN, evidence=""))
    table = pd.concat(parts, ignore_index=True)
    assert table["status"].notna().all(), "every assigned step has a status"
    table["cut"] = [cut_label(intent, file) if status == LABELLED else ""
                    for intent, file, status in zip(table["intent_change"], table["file_identity"], table["status"])]
    order = {code: i for i, code in enumerate(assignment["labeller"].unique())}
    table = table.assign(prompt_sha=prompt_sha, _order=table["labeller"].map(order)).sort_values(["_order", "item_id"])
    return table[[*KEY_COLUMNS, "prompt_sha", "labeller", "kind", "status", *fields, "cut", FLAG, "evidence"]] \
        .reset_index(drop=True)

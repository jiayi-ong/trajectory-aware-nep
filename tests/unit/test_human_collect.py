"""Tests for nep_traj_analysis.human.collect: one table of every labeller's labels."""
import pandas as pd

from nep_traj_analysis.human.collect import all_labels
from nep_traj_analysis.reconcile.rules import STEP_COLUMNS
from nep_traj_analysis.windows.answers_v3 import cut_label

FIELDS = ["intent_change", "file_identity"]
ITEMS = pd.DataFrame({"item_id": ["H001", "H002"], "window_id": "w0", "t": [2, 3], "stream_id": 7, "pos": [2, 3],
                      "source_key": ["a", "b"], "target_key": ["b", "c"], "stratum": "s", "inclusion_prob": 0.25})
LLM = pd.DataFrame({"window_id": "w0", "t": [1, 2, 3], "intent_change": ["no", "no", "yes"],
                    "file_identity": ["same_file", "different_file", "same_file"], "evidence": ["x", "y", "z"]})
ASSIGNMENT = pd.DataFrame({"labeller": ["run_1", "run_1", "L1", "L1"], "position": [1, 2, 1, 2],
                           "item_id": ["H001", "H002", "H002", "H001"]})
ANSWERS = pd.DataFrame({"labeller": "L1", "item_id": ["H001", "H002"], "status": ["labelled", "skipped"],
                        "intent_change": ["no", ""], "file_identity": ["same_file", ""],
                        "rules_do_not_settle": [True, False]})


def test_all_labels_has_one_row_per_labeller_and_assigned_step() -> None:
    table = all_labels(ITEMS, ASSIGNMENT, {"run_1": LLM}, ANSWERS, FIELDS, cut_label, "sha1")
    assert table[["labeller", "kind", "item_id", "status", "cut", "evidence", "rules_do_not_settle"]] \
        .values.tolist() == [["run_1", "llm", "H001", "labelled", "yes", "y", False],
                             ["run_1", "llm", "H002", "labelled", "yes", "z", False],
                             ["L1", "human", "H001", "labelled", "no", "", True],
                             ["L1", "human", "H002", "skipped", "", "", False]]
    assert set(STEP_COLUMNS) <= set(table.columns) and (table["prompt_sha"] == "sha1").all()


def test_an_llm_label_outside_its_share_is_left_out() -> None:
    part = ASSIGNMENT.iloc[1:]
    table = all_labels(ITEMS, part, {"run_1": LLM}, ANSWERS, FIELDS, cut_label, "sha1")
    assert table.loc[table["kind"] == "llm", "item_id"].tolist() == ["H002"]

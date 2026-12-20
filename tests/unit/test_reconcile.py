"""Tests for nep_traj_analysis.reconcile: the rule, the agreement measures and the export.

Every table here is written by hand: reconciling needs no sheet, no run and nothing from nep_traj_analysis.human.
"""
import ast
import math
from pathlib import Path

import pandas as pd
import pytest

import nep_traj_analysis.reconcile
from nep_traj_analysis.reconcile.agreement import (cohen_kappa, krippendorff_alpha, pairwise_agreement, vote_counts,
                                                   window_interval)
from nep_traj_analysis.reconcile.export import DE_LABEL_COLUMNS, de_tables, step_table
from nep_traj_analysis.reconcile.rules import (CONTESTED, PEOPLE, TOO_FEW, WITH_LLM, ReconcileConfig, human_majority,
                                               reconcile)

CONFIG = ReconcileConfig(rule="human_majority", min_human_votes=2, min_agreement=0.66, min_alpha=0.5, target_labels=100)


@pytest.mark.parametrize("people, llm, expected", [
    (["yes", "yes", "yes"], ["no"], ("yes", PEOPLE)),
    (["yes", "yes", "no"], ["no"], ("yes", PEOPLE)),                 # people decide; the LLM is not asked
    (["no", "no"], ["yes"], ("no", PEOPLE)),
    (["yes", "no"], ["yes"], ("yes", WITH_LLM)),                     # 1-1, and the LLM's vote makes it 2 of 3
    (["yes", "no"], ["unclear"], ("unclear", CONTESTED)),
    (["yes", "no"], [], ("unclear", CONTESTED)),                     # the LLM did not label this step
    (["yes", "no", "unclear"], ["yes"], ("unclear", CONTESTED)),     # 2 of 4 is not enough
    (["yes", "yes", "no", "no"], ["no"], ("unclear", CONTESTED)),    # 3 of 5 is not enough
    (["unclear", "unclear", "yes"], ["yes"], ("unclear", PEOPLE)),   # "unclear" is a vote
    (["yes"], ["yes"], ("", TOO_FEW)),                               # the LLM never replaces a missing person
    ([], ["yes"], ("", TOO_FEW)),
])
def test_human_majority(people: list[str], llm: list[str], expected: tuple[str, str]) -> None:
    assert human_majority(people, llm, CONFIG) == expected


def long_table(votes: dict[str, dict[str, str]]) -> pd.DataFrame:
    """The table of all labels from {item: {labeller: cut}}; "skip" is a skipped step, R1 is the LLM."""
    rows = []
    for i, (item, given) in enumerate(votes.items()):
        for labeller, cut in given.items():
            skipped = cut == "skip"
            rows.append({"item_id": item, "window_id": f"w{i // 2}", "t": i % 2 + 1, "stream_id": i // 2, "pos": i % 2,
                         "source_key": f"s{i}", "target_key": f"t{i}", "stratum": "a", "inclusion_prob": 0.25,
                         "prompt_sha": "sha1", "labeller": labeller, "kind": "llm" if labeller == "R1" else "human",
                         "status": "skipped" if skipped else "labelled", "cut": "" if skipped else cut,
                         "file_identity": "" if skipped else "same_file"})
    return pd.DataFrame(rows)


VOTES = {"H1": {"R1": "no", "L1": "yes", "L2": "yes", "L3": "no"},       # people settle it against the LLM
         "H2": {"R1": "no", "L1": "no", "L2": "yes", "L3": "skip"},      # the LLM breaks a tie
         "H3": {"R1": "yes", "L1": "no", "L2": "yes", "L3": "unclear"},  # contested
         "H4": {"R1": "yes", "L1": "yes", "L2": "skip", "L3": "skip"},   # too few people
         "H5": {"R1": "no", "L1": "unclear", "L2": "unclear"}}           # settled, but not a yes or no


def test_reconcile_gives_one_row_per_step() -> None:
    steps = reconcile(long_table(VOTES), ["cut", "file_identity"], CONFIG).set_index("item_id")
    assert steps["cut"].tolist() == ["yes", "no", "unclear", "", "unclear"]
    assert steps["outcome"].tolist() == [PEOPLE, WITH_LLM, CONTESTED, TOO_FEW, PEOPLE]
    assert steps["good"].tolist() == [True, True, False, False, False]
    assert steps["people_votes"].tolist() == ["no 1, yes 2", "no 1, yes 1", "no 1, unclear 1, yes 1", "yes 1",
                                              "unclear 2"]
    assert steps["llm_votes"].tolist() == ["no 1", "no 1", "yes 1", "yes 1", "no 1"]
    assert steps["people_skipped"].tolist() == [0, 1, 0, 2, 0]
    assert steps["file_identity"].tolist() == ["same_file", "same_file", "same_file", "", "same_file"]


def test_the_export_is_what_data_engineering_reads() -> None:
    steps = reconcile(long_table(VOTES), ["cut", "file_identity"], CONFIG)
    labels, windows = de_tables(steps.assign(intent_change="no", edit_kind="substantive"), "b1")
    assert labels["source_key"].tolist() == ["s0", "s1", "s2", "s4"]                      # H4 has too few votes
    assert labels["cut"].tolist() == ["yes", "no", "unclear", "unclear"]                  # contested is unclear
    assert set(DE_LABEL_COLUMNS) <= set(labels.columns) and not labels["is_context"].any()
    assert (labels["run_id"] == "b1").all()
    assert windows.values.tolist() == [["w0", "a", 0.25], ["w1", "a", 0.25], ["w2", "a", 0.25]]


def test_the_step_table_shows_every_cut_and_no_dataset_ids() -> None:
    labels = long_table(VOTES)
    table = step_table(labels, reconcile(labels, ["cut", "file_identity"], CONFIG))
    assert table.columns.tolist() == ["item_id", "window", "stratum", "R1", "L1", "L2", "L3", "final_cut", "result",
                                      "good"]
    assert table["window"].tolist() == ["W01", "W01", "W02", "W02", "W03"]                # the numbers on the pages
    assert table.loc[3, ["R1", "L1", "L2", "L3", "final_cut", "result"]].tolist() == \
        ["yes", "yes", "skipped", "skipped", "", TOO_FEW]
    assert table.loc[4, "L3"] == ""                                                       # L3 was not asked for H5
    assert table["good"].tolist() == [True, True, False, False, False]


def test_krippendorff_alpha_matches_the_published_example() -> None:
    # Krippendorff (2011), "Computing Krippendorff's alpha-reliability", example C: four observers, twelve units,
    # missing values, nominal data; alpha = 0.743.
    observers = {"A": "1 2 3 3 2 1 4 1 2 . . .", "B": "1 2 3 3 2 2 4 1 2 5 . 3", "C": ". 3 3 3 2 3 4 2 2 5 1 .",
                 "D": "1 2 3 3 2 4 4 1 2 5 1 ."}
    labels = pd.DataFrame([{"labeller": name, "item_id": unit, "cut": value} for name, values in observers.items()
                           for unit, value in enumerate(values.split()) if value != "."])
    assert krippendorff_alpha(vote_counts(labels, "cut")) == pytest.approx(0.743, abs=0.0005)


def test_krippendorff_alpha_is_one_for_full_agreement_and_undefined_for_one_label() -> None:
    def alpha(votes: list[list[str]]) -> float:
        rows = [{"item_id": i, "cut": v} for i, unit in enumerate(votes) for v in unit]
        return krippendorff_alpha(vote_counts(pd.DataFrame(rows), "cut"))
    assert alpha([["yes", "yes"], ["no", "no"]]) == 1.0
    assert math.isnan(alpha([["no", "no"], ["no", "no"]]))
    assert math.isnan(alpha([["yes"], ["no"]]))                                           # nobody shares a step


def test_cohen_kappa() -> None:
    assert cohen_kappa(["yes", "no", "no"], ["yes", "no", "no"]) == 1.0
    # p_o = 3/4, p_e = 0.5 * 0.25 + 0.5 * 0.75 = 0.5, so kappa = 0.5.
    assert cohen_kappa(["yes", "yes", "no", "no"], ["yes", "no", "no", "no"]) == pytest.approx(0.5)
    assert math.isnan(cohen_kappa(["no", "no"], ["no", "no"]))


def test_pairwise_agreement_compares_the_steps_both_labelled() -> None:
    table = long_table(VOTES)
    pairs = pairwise_agreement(table[table["status"] == "labelled"], "cut").set_index(["labeller_a", "labeller_b"])
    assert pairs.loc[("L1", "L2"), ["steps", "agreement"]].tolist() == [4, 0.5]     # H1, H5 agree; H2, H3 do not
    assert pairs.loc[("L3", "R1"), "steps"] == 2


def test_window_interval_resamples_windows() -> None:
    frame = pd.DataFrame({"window_id": ["a", "b", "c", "d"], "ok": [True, True, False, True]})
    low, high = window_interval(frame, lambda f: f["ok"].mean(), 200, seed=1)
    assert 0 <= low <= 0.75 <= high <= 1
    assert window_interval(frame.assign(ok=True), lambda f: f["ok"].mean(), 50, seed=1) == (1.0, 1.0)


def test_reconcile_stands_alone() -> None:
    for path in Path(nep_traj_analysis.reconcile.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not [n for n in names if n.startswith(("nep_traj_analysis.human", "nep_traj_analysis.windows"))]

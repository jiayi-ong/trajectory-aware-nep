"""Tests for nep_traj_analysis.human.feasibility: whether a batch's settings can all hold on the windows drawn."""
import dataclasses

import pandas as pd
import pytest

from nep_eval.provenance import REPO_DIR
from nep_traj_analysis.human.assign import assign_items
from nep_traj_analysis.human.config import BatchConfig, load_batch_config
from nep_traj_analysis.human.feasibility import NOT_MET, OK, OUT_OF_REACH, TIGHT, check_batch

BATCH = load_batch_config(REPO_DIR / "llm-trajectory-analysis/configs/batches/v3_b1.yaml")


def batch(human_steps: int, min_labels: int, target: int = 10) -> BatchConfig:
    """The first batch's config with a number of steps per person instead of a share."""
    return dataclasses.replace(
        BATCH, assign=dataclasses.replace(BATCH.assign, human_share=None, human_steps=human_steps, min_labels=min_labels),
        reconcile=dataclasses.replace(BATCH.reconcile, target_labels=target))


def results(config: BatchConfig, sizes: list[int], seed: int = 1) -> dict[str, str]:
    """Deals windows of these sizes, and returns the result of each check."""
    items = pd.DataFrame([{"window_id": f"w{i:02d}", "t": t} for i, n in enumerate(sizes) for t in range(n)])
    items["item_id"] = [f"H{i:03d}" for i in range(len(items))]
    assignment = assign_items(items, config.shares(len(items)), config.assign.min_labels, "whole_windows", seed)
    return check_batch(config, items, assignment).set_index("check")["result"].to_dict()


LABELS, LOAD, VOTES, TARGET = ("labels people can give", "most steps for one person", "fewest people on a step",
                               "steps, for the target of good labels")


def test_a_batch_that_fits() -> None:
    # 60 steps x 2 people = 120 labels, and 5 people give up to 150.
    assert results(batch(30, 3), [16, 16, 13, 4, 4, 3, 2, 2]) == {LABELS: OK, LOAD: OK, VOTES: TIGHT, TARGET: OK}


def test_too_many_steps_for_the_people() -> None:
    # 90 steps x 2 people = 180 labels, above 150: no deal can work, so somebody is over the limit too.
    found = results(batch(30, 3), [10] * 9)
    assert found[LABELS] == NOT_MET and found[LOAD] == NOT_MET


def test_whole_windows_that_do_not_divide_into_the_limit() -> None:
    # 48 steps x 2 people = 96 labels, below 5 x 20 = 100. But nobody can take two windows of 16, so the five people
    # cover 5 of the 6 window places.
    found = results(batch(20, 3), [16, 16, 16])
    assert found[LABELS] == OK and found[LOAD] == NOT_MET


def test_a_target_above_the_number_of_steps_is_reported() -> None:
    assert results(batch(30, 3, target=100), [16, 16, 13, 4, 4, 3, 2, 2])[TARGET] == OUT_OF_REACH


def test_a_batch_with_shares_has_no_limit_per_person() -> None:
    found = results(BATCH, [16] * 7)
    assert LOAD not in found and found[LABELS] == OK and found[VOTES] == OK


@pytest.mark.parametrize("seed", range(20))
def test_nobody_goes_over_the_limit_when_there_is_room(seed: int) -> None:
    assert results(batch(40, 3), [16, 16, 13, 4, 4, 3, 2, 2], seed)[LOAD] == OK

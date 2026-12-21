"""Tests for the label check helpers (spec section 5.12). No torch needed."""

import math

import pandas as pd

from nep_eval.data import FileState, Step, Trajectory
from nep_eval.diffs import extract_blocks
from nep_train.label_check import block_outcome, label_shares, oracle_scores, stop_rule

ANCHOR = "a\nb\nc\n"


def test_block_outcomes_on_fixtures() -> None:
    replace_block = extract_blocks(ANCHOR, "a\nB\nc\n")[0]
    assert block_outcome(replace_block, ANCHOR, "a\nB\nc\n") == "unchanged"
    assert block_outcome(replace_block, ANCHOR, ANCHOR) == "undone"

    # A replace of one line by two lines (three line effects); the state keeps only the first new line.
    two_line_block = extract_blocks(ANCHOR, "a\nX\nY\nc\n")[0]
    assert block_outcome(two_line_block, ANCHOR, "a\nX\nb\nc\n") == "partly_kept"

    # An insert whose new line is gone and whose site now holds a different line.
    insert_block = extract_blocks(ANCHOR, "a\nX\nb\nc\n")[0]
    assert insert_block.op == "insert"
    assert block_outcome(insert_block, ANCHOR, "a\nQ\nb\nc\n") == "replaced"


def test_label_shares_on_small_table() -> None:
    table = pd.DataFrame({
        "arm": ["A", "A", "B", "B", "B", "B"],
        "label_equals_next": [True, True, True, False, False, False],
        "label_equals_current": [False, False, False, False, False, True],
        "n_blocks": [1, 1, 2, 2, 1, 1],
        "n_kept": [1, 1, 2, 1, 0, 0],
    })
    shares = label_shares(table)
    assert shares["differs"] == 0.75
    assert shares["unchanged_file"] == 0.25
    assert shares["blocks_dropped"] == 3 / 6


def test_label_shares_with_no_blocks_is_nan() -> None:
    table = pd.DataFrame({
        "arm": ["B"], "label_equals_next": [True], "label_equals_current": [True],
        "n_blocks": [0], "n_kept": [0],
    })
    assert math.isnan(label_shares(table)["blocks_dropped"])


def test_stop_rule_thresholds() -> None:
    assert stop_rule({"differs": 0.09, "unchanged_file": 0.1}) == ["no_contrast"]
    assert stop_rule({"differs": 0.5, "unchanged_file": 0.26}) == ["mostly_abstention"]
    assert stop_rule({"differs": 0.10, "unchanged_file": 0.25}) == []
    assert stop_rule({"differs": 0.0, "unchanged_file": 1.0}) == ["no_contrast", "mostly_abstention"]


def test_oracle_scores_separate_y1_from_the_durable_label() -> None:
    # y_1 makes two edits; the replace (b -> B) is undone later and the insert (d) lasts.
    states = ["a\nb\nc\n", "a\nB\nc\nd\n", "a\nb\nc\nd\n", "a\nb\nc\nd\n", "a\nb\nc\nd\n"]
    steps = [Step(i, [FileState("f.py", text, None)], {}) for i, text in enumerate(states)]
    trajectories = {"t": Trajectory("t", "d1", "w1", "train", "python", {}, steps)}
    fence = "```"
    label_b = states[2]  # the durable label: only the insert is kept
    rows = pd.DataFrame({
        "example_id": ["t:0", "t:0"], "trajectory_id": ["t", "t"], "developer_id": ["d1", "d1"],
        "arm": ["A", "B"], "fence": [fence, fence],
        "target_text": [states[1] + "\n" + fence, label_b + "\n" + fence],
    })
    table = oracle_scores(trajectories, rows, {"t:0"}, 3)
    assert list(table.columns) == ["y_1 (arm A)", "B label"]
    assert list(table.index) == ["edit F1 (h=1)", "stable F1 (k=2)", "stable F1 (k=3)", "stable F1 (k=4)", "Future@W"]
    assert table.loc["edit F1 (h=1)", "y_1 (arm A)"] == 1.0
    assert (table["y_1 (arm A)"] != table["B label"]).any()


def test_oracle_scores_is_empty_without_h4_anchors() -> None:
    rows = pd.DataFrame({"example_id": ["t:0"], "arm": ["B"]})
    assert oracle_scores({}, rows, set(), 3).empty

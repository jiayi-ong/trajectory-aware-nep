"""Tests for M6, stable next-edit micro-F1 (docs/metric-definitions.md, section 4)."""

import pandas as pd
import pytest

from metric_fixtures import make_input, score
from nep_eval.diffs import Block, extract_blocks
from nep_eval.metrics.base import MetricInput
from nep_eval.metrics.registry import METRICS, resolve_params


def test_a_perfect_next_edit_can_lose_to_its_stable_part() -> None:
    """Explorer case: G and L at t+1, only G at t+2. With k = 2 only G is stable."""
    _, both = score("stable_f1", [make_input("GL", ["GL", "G"])], k=2)
    _, guard = score("stable_f1", [make_input("G", ["GL", "G"])], k=2)
    assert both["stable_f1"].value == pytest.approx(2 / 3)
    assert both["stable_precision"].value == pytest.approx(1 / 2)
    assert both["stable_recall"].value == pytest.approx(1.0)
    assert both["stable_reference_prevalence"].value == pytest.approx(1 / 2)
    assert guard["stable_f1"].value == pytest.approx(1.0)


def test_one_snapshot_gap_breaks_stability_unless_allowed() -> None:
    """Explorer case: the log is absent at t+2 in one trace. k = 3."""
    stays = [make_input("L", ["L", "LR", "L"])]
    gap = [make_input("L", ["L", "R", "L"])]
    assert score("stable_f1", stays, k=3)[1]["stable_f1"].value == pytest.approx(1.0)
    assert score("stable_f1", gap, k=3)[1]["stable_f1"].value == pytest.approx(0.0)
    allowed = score("stable_f1", gap, k=3, gap_allowance=1)[1]["stable_f1"]
    assert allowed.value == pytest.approx(1.0)


def test_gap_allowance_still_needs_the_block_at_offset_k() -> None:
    """A block missing at the last required offset never qualifies."""
    gone_at_end = [make_input("L", ["L", "LR", "R"])]
    pooled = score("stable_f1", gone_at_end, k=3, gap_allowance=1)[1]
    assert pooled["stable_f1"].value == pytest.approx(0.0)


def test_short_trace_is_censored_not_unstable() -> None:
    """Explorer case: the trace ends after t+1, so stability at k = 2 is unknown."""
    table, pooled = score("stable_f1", [make_input("L", ["L"])], k=2)
    assert table.iloc[0]["status"] == "censored"
    assert pooled["stable_f1"].value is None


def test_an_adjacent_follow_up_edit_keeps_the_block_stable() -> None:
    """CI fixture t2:0 pattern, k = 2: y1 inserts R3, then y2 adds R4 right below it.

    diff_v1 merges R3 and R4 into one insert block of E(x, y2), so the block
    "insert R3 at 3" never appears there as such. Retention compares the lines at
    the block's site instead, finds R3, and counts the block as stable. By hand:
    in y2 the anchor lines R0 R1 R2 align, and R3 and R4 have region (2, 3), so
    gaps [3, 3], which is the site. R3 is retained, so n_stable_ref = 1. The
    prediction equals y1, so the credit is 1 and stable F1 = 2 * 1 / (1 + 1) = 1.
    """
    x = "from sklearn.linear_model import Ridge\nm = Ridge()\nm.fit(X, y)\n"
    y1 = x + "p = m.predict(X)\n"
    y2 = y1 + "print(p.mean())\n"
    assert extract_blocks(x, y2) == [Block("insert", 3, 3, "p = m.predict(X)\nprint(p.mean())\n")]
    item = MetricInput(example_id="e0", developer_id="d0", trajectory_id="t0", anchor_index=0,
                       current=x, predicted=y1, futures=(y1, y2))
    table, pooled = score("stable_f1", [item], k=2)
    assert table.iloc[0]["n_stable_ref"] == 1
    assert pooled["stable_f1"].value == pytest.approx(1.0)


def test_pooling_ignores_censored_rows_and_rows_without_a_valid_prediction() -> None:
    """Only the two ok rows are pooled: M = 1, P = 1 + 3 = 4, S = 1 + 0 = 1, R = 2.

    Stable precision = 1/4, recall = 1/1, F1 = 2 * 1 / (4 + 1) = 2/5, and
    prevalence = 1/2. The censored row's predicted block is not counted.
    """
    rows = pd.DataFrame({
        "status": ["ok", "ok", "censored", "unavailable"],
        "n_pred_blocks": [1, 3, 1, None],
        "n_ref_blocks": [1, 1, None, None],
        "n_stable_ref": [1, 0, None, None],
        "match_credit": [1.0, 0.0, None, None],
    })
    definition = METRICS["stable_f1"]
    pooled = definition.pool(rows, resolve_params(definition, {"k": 2}))
    assert pooled["stable_precision"].value == pytest.approx(1 / 4)
    assert pooled["stable_recall"].value == pytest.approx(1.0)
    assert pooled["stable_f1"].value == pytest.approx(2 / 5)
    assert pooled["stable_f1"].denominator == 5
    assert pooled["stable_f1"].n_eligible == 2
    assert pooled["stable_reference_prevalence"].value == pytest.approx(1 / 2)


@pytest.mark.parametrize(
    "states,expected",
    [
        (["L", "LR", "LG", "L"], 1.0),
        (["L", "LR", "LG", "G"], 0.0),
        (["L", "LR", "G", "LG"], 0.0),
    ],
    ids=["kept-through-four", "lost-at-four", "restored-at-four"],
)
def test_report_horizon_with_exact_next_prediction(states, expected):
    """The same correct log insertion can have different retention histories."""
    inputs = [make_input("L", states)]
    assert score("edit_f1", inputs)[1]["edit_f1"].value == 1.0
    assert score("stable_f1", inputs, k=4)[1]["stable_f1"].value == expected

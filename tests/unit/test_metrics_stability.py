"""Tests for M6, stable next-edit micro-F1 (docs/metric-definitions.md, section 4)."""

import pytest

from metric_fixtures import make_input, score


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

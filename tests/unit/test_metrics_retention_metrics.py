"""Tests for M9 durability, M10 survival, A6 rollback at H and A7 line burden."""

import math

import pytest

from metric_fixtures import make_input, score
from nep_eval.metrics.retention_metrics import kaplan_meier


def test_durability_weights_early_retention_more() -> None:
    """Explorer case, H = 3 and alpha = 0.8: the log is present 2 of 3 times, early or late."""
    early = score("durability", [make_input("L", ["L", "LR", "R"])], H=3, alpha=0.8)[1]
    late = score("durability", [make_input("L", ["R", "L", "LR"])], H=3, alpha=0.8)[1]
    assert early["durability"].value == pytest.approx(1.8 / 2.44)
    assert late["durability"].value == pytest.approx(1.44 / 2.44)


def test_durability_gives_partial_credit_for_a_shortened_block() -> None:
    """Explorer case: 2 of the 3 audit lines remain at t+2."""
    pooled = score("durability", [make_input("W", ["W", "U"])], H=2, alpha=0.8)[1]
    assert pooled["durability"].value == pytest.approx((1 + 0.8 * 2 / 3) / 1.8)


def test_durability_censors_short_follow_up() -> None:
    """H = 3 needs three future states."""
    table, _ = score("durability", [make_input("L", ["L"])], H=3, alpha=0.8)
    assert table.iloc[0]["status"] == "censored"
    assert table.iloc[0]["m"] == 1


def test_survival_counts_a_restored_block_as_failed() -> None:
    """Explorer case: the log is removed after 1 changed line and later restored."""
    table, _ = score("survival", [make_input("L", ["L", "", "L"])])
    row = table.iloc[0]
    assert (bool(row["event"]), row["duration"]) == (True, 1)


def test_survival_kaplan_meier_with_right_censoring() -> None:
    """Explorer case: the log fails at 1 line; the guard is intact at 3 lines (censored)."""
    inputs = [make_input("L", ["L", "", "W"], "log"), make_input("G", ["G", "GW"], "guard")]
    table, pooled = score("survival", inputs, budgets=(1, 3, 5), primary_budget=3)
    assert pooled["survival_b1"].value == pytest.approx(0.5)
    assert pooled["survival_b3"].value == pytest.approx(0.5)
    assert pooled["survival_b5"].value is None
    curve = kaplan_meier(table)
    first = curve.iloc[0]
    assert (first["b"], first["n_at_risk"], first["events"]) == (1, 2, 1)
    assert first["se"] == pytest.approx(math.sqrt(0.25 * 1 / (2 * 1)))


def test_survival_counts_failures_before_censorings_at_a_tie() -> None:
    """The log fails after 1 changed line; the guard is censored after 1 changed line.

    The censored guard is still at risk at b = 1, so S(1) = 1 - 1/2, not 1 - 1/1.
    """
    inputs = [make_input("L", ["L", "", "W"], "log"), make_input("G", ["G", "GL"], "guard")]
    table, pooled = score("survival", inputs, budgets=(1,), primary_budget=1)
    assert sorted(table["duration"]) == [1, 1]
    assert pooled["survival"].value == pytest.approx(0.5)


def test_survival_that_reaches_zero_is_known_beyond_the_last_observation() -> None:
    """Explorer case: the guard trace ends at t+1 (censored at 0) before the log fails."""
    inputs = [make_input("L", ["L", "", "W"], "log"), make_input("G", ["G"], "guard")]
    _, pooled = score("survival", inputs, budgets=(5,), primary_budget=5)
    assert pooled["survival_b5"].value == pytest.approx(0.0)


def test_survival_ignores_blocks_absent_at_the_immediate_target() -> None:
    """Only blocks present at t+1 enter the risk set."""
    table, _ = score("survival", [make_input("G", ["R", "GR"])])
    assert table.iloc[0]["status"] == "unavailable"


def test_rollback_counts_initially_matched_blocks_lost_at_h() -> None:
    """Explorer cases: losing the log only (1 of 2), or both blocks (2 of 2)."""
    part = score("rollback_at_h", [make_input("GL", ["GL", "G"])], H=2)[1]
    full = score("rollback_at_h", [make_input("GL", ["GL", ""])], H=2)[1]
    assert part["rollback_at_h"].value == pytest.approx(1 / 2)
    assert full["rollback_at_h"].value == pytest.approx(1.0)


def test_rollback_ignores_a_temporary_undo_restored_by_h() -> None:
    """Explorer case: the log is removed at t+2 and back at t+3."""
    pooled = score("rollback_at_h", [make_input("L", ["L", "R", "LR"])], H=3)[1]
    assert pooled["rollback_at_h"].value == pytest.approx(0.0)


def test_rollback_needs_a_match_at_the_immediate_target() -> None:
    """Explorer case: the log never appears, so nothing can be rolled back."""
    _, pooled = score("rollback_at_h", [make_input("L", ["R", "G"])], H=2)
    assert pooled["rollback_at_h"].value is None


@pytest.mark.parametrize(
    ("predicted", "trace", "burden"),
    [
        ("GL", ["G", "GR"], 1 / 3),  # the extra log line is never seen
        ("G", ["G", "GR"], 0.0),
        ("L", ["L", "R"], 1.0),  # the log is seen, then removed
        ("W", ["W", "U"], 1 / 3),  # only the source-tag line is removed
    ],
)
def test_line_burden_counts_unseen_and_reverted_lines(
    predicted: str, trace: list[str], burden: float
) -> None:
    """Explorer cases for line burden at H = 2."""
    _, pooled = score("line_burden", [make_input(predicted, trace)], H=2)
    assert pooled["line_burden"].value == pytest.approx(burden)

"""Tests for M8 durable anticipation lead and A8 LeadLines."""

import pytest

from metric_fixtures import make_input, score


def test_lead_starts_at_the_first_lasting_run_not_the_first_sighting() -> None:
    """Explorer case: in the second trace G vanishes at t+2 and its lasting run starts at t+3."""
    stays = score("lead", [make_input("G", ["G", "GR", "GR", "GLR"])], W=3, k=2)[0]
    returns = score("lead", [make_input("G", ["G", "R", "GR", "GLR"])], W=3, k=2)[0]
    assert stays.iloc[0]["lead"] == 1
    assert returns.iloc[0]["lead"] == 3


def test_lead_hit_rate_counts_blocks_that_never_last() -> None:
    """Explorer case: G lasts from t+2, the extra log never appears."""
    table, pooled = score("lead", [make_input("GL", ["R", "GR", "G"])], W=2, k=2)
    assert len(table) == 2
    assert pooled["lead_hit_rate"].value == pytest.approx(1 / 2)
    assert pooled["lead_mean"].value == pytest.approx(2.0)


def test_lead_censors_a_window_that_ends_before_confirmation() -> None:
    """Explorer case: G first appears at t+2 and the trace ends there."""
    short, pooled = score("lead", [make_input("G", ["R", "GR"])], W=2, k=2)
    confirmed, _ = score("lead", [make_input("G", ["R", "GR", "G"])], W=2, k=2)
    assert short.iloc[0]["status"] == "censored"
    assert pooled["lead_hit_rate"].value is None
    assert confirmed.iloc[0]["lead"] == 2


def test_lead_is_unavailable_without_predicted_blocks() -> None:
    """An unchanged prediction proposes nothing to anticipate."""
    table, _ = score("lead", [make_input("", ["G", "G", "G"])], W=2, k=2)
    assert table.iloc[0]["status"] == "unavailable"


def test_lead_lines_counts_editing_work_before_the_run() -> None:
    """Explorer case: both guards start at t+2, after 3 or 8 changed lines.

    R then G: 1 line added, then 2 more (3). W then G: 3 lines added, then the
    3 audit lines removed and the 2 guard lines added (3 + 5 = 8).
    """
    small = score("lead_lines", [make_input("G", ["R", "GR", "G"])], W=2, k=2)[0]
    churn = score("lead_lines", [make_input("G", ["W", "G", "GR"])], W=2, k=2)[0]
    assert small.iloc[0]["lead_lines"] == 3
    assert churn.iloc[0]["lead_lines"] == 8

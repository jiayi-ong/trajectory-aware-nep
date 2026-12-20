"""Tests for M7 Future@W, A5 exact match within H and A9 terminal edit alignment."""

import pytest

from metric_fixtures import make_input, score


def test_future_at_w_finds_a_later_durable_match() -> None:
    """Explorer case: G appears at t+2 and stays at t+3. W = 1 misses it, W = 2 finds it."""
    inputs = [make_input("G", ["L", "G", "GR"])]
    assert score("future_at_w", inputs, W=1, k=2)[1]["future_at_w"].value == pytest.approx(0.0)
    table, pooled = score("future_at_w", inputs, W=2, k=2)
    assert pooled["future_at_w"].value == pytest.approx(1.0)
    assert table.iloc[0]["best_offset"] == 2


def test_future_at_w_gives_a_brief_hit_no_credit() -> None:
    """Explorer case: the log appears at t+2; it only counts if it is still there at t+3."""
    removed = [make_input("L", ["G", "L", "R"])]
    stays = [make_input("L", ["G", "L", "LR"])]
    assert score("future_at_w", removed, W=2, k=2)[1]["future_at_w"].value == pytest.approx(0.0)
    assert score("future_at_w", stays, W=2, k=2)[1]["future_at_w"].value == pytest.approx(1.0)


def test_future_at_w_reports_the_earliest_best_offset() -> None:
    """G is durable from t+1, so f(1) = f(2) = 1 and the earlier offset is kept."""
    table, _ = score("future_at_w", [make_input("G", ["G", "G", "G"])], W=2, k=2)
    assert table.iloc[0]["best_offset"] == 1


def test_future_at_w_censors_an_incomplete_window() -> None:
    """W = 2 and k = 2 need 3 future states; a trace with 2 is censored."""
    table, pooled = score("future_at_w", [make_input("G", ["L", "G"])], W=2, k=2)
    assert table.iloc[0]["status"] == "censored"
    assert pooled["future_at_w"].value is None


def test_exact_within_widens_with_the_window() -> None:
    """Explorer case: R first appears exactly at t+2."""
    inputs = [make_input("R", ["L", "R"])]
    assert score("exact_within", inputs, H=1)[1]["exact_within"].value == pytest.approx(0.0)
    assert score("exact_within", inputs, H=2)[1]["exact_within"].value == pytest.approx(1.0)


def test_exact_within_censors_short_traces_but_records_an_early_hit() -> None:
    """Short traces leave the primary population, with or without an early hit."""
    inputs = [make_input("G", ["L"], "no_hit"), make_input("L", ["L"], "early_hit")]
    table, pooled = score("exact_within", inputs, H=2)
    rows = table.set_index("example_id")
    assert list(rows["status"]) == ["censored", "censored"]
    assert bool(rows.loc["early_hit", "early_hit"]) is True
    assert bool(rows.loc["no_hit", "early_hit"]) is False
    assert pooled["exact_within"].value is None


def test_exact_within_counts_an_invalid_output_as_a_miss() -> None:
    """The population is scheduled examples, as for EM."""
    inputs = [make_input(None, ["L", "R"], "invalid"), make_input("R", ["L", "R"], "hit")]
    _, pooled = score("exact_within", inputs, H=2)
    assert pooled["exact_within"].value == pytest.approx(1 / 2)


def test_terminal_f1_scores_against_the_last_state() -> None:
    """Explorer case: G and L are added, L is gone by the end, so G alone aligns best."""
    _, both = score("terminal_f1", [make_input("GL", ["GL", "G"])])
    _, guard = score("terminal_f1", [make_input("G", ["GL", "G"])])
    assert both["terminal_f1"].value == pytest.approx(2 / 3)
    assert guard["terminal_f1"].value == pytest.approx(1.0)

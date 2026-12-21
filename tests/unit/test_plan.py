import pytest

from nep_train.plan import (
    budget_examples,
    main_id,
    main_runs,
    pick_winner,
    plateaued,
    search_trials,
    trial_id,
)

GRID = [1e-5, 3e-5, 1e-4]


def test_winner_lowest_nll() -> None:
    d = pick_winner("A", {1e-5: 0.9, 3e-5: 0.8, 1e-4: 0.85}, GRID, 3e-4, 4)
    assert d.winner == 3e-5
    assert d.extra_trial is None
    assert d.nll == {"1e-05": 0.9, "3e-05": 0.8, "1e-04": 0.85}


def test_tie_goes_to_lower_lr() -> None:
    d = pick_winner("A", {1e-5: 0.80001, 3e-5: 0.80004, 1e-4: 0.9}, GRID, 3e-4, 4)
    assert d.winner == 1e-5


def test_edge_asks_for_extra_trial() -> None:
    d = pick_winner("A", {1e-5: 0.9, 3e-5: 0.8, 1e-4: 0.7}, GRID, 3e-4, 4)
    assert (d.winner, d.extra_trial) == (None, 3e-4)


def test_extra_trial_decides() -> None:
    nll = {1e-5: 0.9, 3e-5: 0.8, 1e-4: 0.7, 3e-4: 0.75}
    d = pick_winner("A", nll, GRID, 3e-4, 4)
    assert d.winner == 1e-4
    assert d.extra_trial == 3e-4
    assert "3e-04" in d.nll


def test_extra_trial_can_win() -> None:
    nll = {1e-5: 0.9, 3e-5: 0.8, 1e-4: 0.7, 3e-4: 0.6}
    assert pick_winner("A", nll, GRID, 3e-4, 4).winner == 3e-4


def test_pick_winner_rejects_bad_inputs() -> None:
    with pytest.raises(AssertionError):
        pick_winner("A", {1e-5: 0.9, 3e-5: 0.8}, GRID, 3e-4, 4)
    with pytest.raises(AssertionError):
        pick_winner("A", {1e-5: 0.9, 3e-5: float("nan"), 1e-4: 0.8}, GRID, 3e-4, 4)
    with pytest.raises(AssertionError):
        pick_winner("A", {1e-5: 0.9, 3e-5: 0.8, 1e-4: 0.85, 5e-4: 0.1}, GRID, 3e-4, 4)


def test_budget_cap_binds() -> None:  # L4 estimate of spec 5.8
    assert budget_examples(24, 2.2, 2.5, 9000, 6, 11515, 2, 16, 2000) == 23024


def test_budget_formula_binds() -> None:  # T4 with 24 h
    assert budget_examples(24, 3.5, 2.5, 5400, 6, 11515, 2, 16, 2000) == 16192


def test_budget_below_minimum_raises() -> None:
    with pytest.raises(ValueError, match="1344"):
        budget_examples(24, 20.0, 2.5, 5400, 6, 11515, 2, 16, 2000)


def test_budget_rejects_bad_rates() -> None:
    with pytest.raises(ValueError):
        budget_examples(24, 2, 2, 5400, 0, 11515, 2, 16, 2000)
    with pytest.raises(ValueError):
        budget_examples(24, 2, 2, 0, 6, 11515, 2, 16, 2000)


def test_plateau() -> None:
    assert plateaued([1.0, 0.9, 0.8, 0.799, 0.798, 0.797], 0.01, 3)
    assert not plateaued([1.0, 0.9, 0.8, 0.7], 0.01, 3)
    assert not plateaued([0.8, 0.799, 0.798], 0.01, 3)  # too short to judge


def test_search_trials() -> None:
    trials = search_trials("qwen", ["A", "B"], GRID, {"A": None, "B": 3e-4}, 2000)
    assert [t.run_id for t in trials] == [
        "qwen-A-s0-lr1e-05", "qwen-A-s0-lr3e-05", "qwen-A-s0-lr1e-04",
        "qwen-B-s0-lr1e-05", "qwen-B-s0-lr3e-05", "qwen-B-s0-lr1e-04",
        "qwen-B-s0-lr3e-04",
    ]  # fmt: skip
    assert all(t.seed == 0 and t.budget_examples == 2000 for t in trials)
    assert all(t.continues_from is None for t in trials)


def test_run_ids_and_seed0_continuation() -> None:
    assert trial_id("qwen", "A", 1e-5) == "qwen-A-s0-lr1e-05"
    assert main_id("qwen", "B", 2) == "qwen-B-s2"
    winners = {"A": 3e-5, "B": 1e-4}
    runs = main_runs("qwen", ["A", "B"], [0, 1, 2], winners, 16192)
    assert [r.run_id for r in runs] == [
        "qwen-A-s0", "qwen-B-s0", "qwen-A-s1", "qwen-B-s1", "qwen-A-s2", "qwen-B-s2",
    ]  # fmt: skip
    for r in runs:
        assert r.lr == winners[r.arm] and r.budget_examples == 16192
        if r.seed == 0:
            assert r.continues_from == trial_id("qwen", r.arm, winners[r.arm])
        else:
            assert r.continues_from is None

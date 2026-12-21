"""Learning-rate search, budget E, plateau flag and the run plan (spec 5.6, 5.8, 5.9).

Everything here is a pure function of validation results and timings, so the
decisions can be audited and tested without a GPU.

Run order (spec 5.9): the search trials first, then the seed-0 pair, then
seed 1, then seed 2. Both runs of a pair finish before the next pair starts.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    family: str
    arm: str
    seed: int
    lr: float
    budget_examples: int
    continues_from: str | None = None  # trial run whose checkpoint a seed-0 main run resumes


@dataclass(frozen=True)
class SearchDecision:
    arm: str
    nll: dict[str, float]  # changed-token validation NLL by learning rate, keyed as in trial_id
    winner: float | None  # None while the extra trial is still needed
    extra_trial: float | None  # the extra learning rate that is requested or was run


def trial_id(family: str, arm: str, lr: float) -> str:
    """Return the run id of a search trial, e.g. ``qwen-A-s0-lr1e-05``."""
    return f"{family}-{arm}-s0-lr{lr:.0e}"


def main_id(family: str, arm: str, seed: int) -> str:
    """Return the run id of a main run, e.g. ``qwen-B-s2``."""
    return f"{family}-{arm}-s{seed}"


def pick_winner(
    arm: str,
    changed_nll: dict[float, float],
    grid: list[float],
    lr_extra: float,
    tie_decimals: int,
) -> SearchDecision:
    """Choose the search winner for one arm (spec 5.6).

    The winner has the lowest changed-token validation NLL. NLLs are rounded to
    ``tie_decimals`` before comparing, and a tie goes to the lower learning rate.
    If the winner is the top of the grid and the extra trial at ``lr_extra`` has
    not been run, no winner is returned and ``extra_trial`` asks for it. Once the
    extra trial is present, the winner is chosen over all learning rates, and
    there is no further extension.

    Args:
        arm: Arm name, copied into the decision.
        changed_nll: Changed-token validation NLL for each learning rate run.
        grid: The learning-rate grid.
        lr_extra: The extra learning rate run when the grid's top value wins.
        tie_decimals: Decimals to round NLLs to before comparing.

    Returns:
        The decision, with every run learning rate in ``nll``.
    """
    assert all(lr in changed_nll for lr in grid), "every grid learning rate needs a result"
    assert set(changed_nll) <= set(grid) | {lr_extra}, "unexpected learning rate in results"
    assert all(math.isfinite(v) for v in changed_nll.values()), "NLL must be finite"

    nll = {f"{lr:.0e}": v for lr, v in changed_nll.items()}
    extra_ran = lr_extra in changed_nll
    # Sorting by (rounded NLL, lr) puts the lowest NLL first and breaks ties by lower lr.
    winner = min(changed_nll, key=lambda lr: (round(changed_nll[lr], tie_decimals), lr))
    if winner == max(grid) and not extra_ran:
        return SearchDecision(arm, nll, None, lr_extra)
    return SearchDecision(arm, nll, winner, lr_extra if extra_ran else None)


def budget_examples(
    gpu_hours: float,
    hours_used: float,
    margin_hours: float,
    examples_per_hour: float,
    n_runs: int,
    n_anchors: int,
    pass_cap: int,
    effective_batch: int,
    minimum: int,
) -> int:
    """Compute the examples E for each main run (spec 5.8).

    ``E = min(floor((gpu_hours - hours_used - margin) * examples_per_hour / n_runs),
    pass_cap * n_anchors)``, rounded down to a multiple of ``effective_batch``.

    Raises:
        ValueError: If ``n_runs < 1``, ``examples_per_hour <= 0``, or E is below
            ``minimum`` (the examples of one search trial).
    """
    if n_runs < 1:
        raise ValueError(f"n_runs must be at least 1, got {n_runs}")
    if examples_per_hour <= 0:
        raise ValueError(f"examples_per_hour must be positive, got {examples_per_hour}")
    by_time = math.floor((gpu_hours - hours_used - margin_hours) * examples_per_hour / n_runs)
    capped = min(by_time, pass_cap * n_anchors)
    budget = capped // effective_batch * effective_batch
    if budget < minimum:
        raise ValueError(f"budget E = {budget} is below the minimum {minimum}")
    return budget


def plateaued(changed_nll_history: list[float], rel: float, checks: int) -> bool:
    """Say whether validation has stopped improving (spec 5.8, plateau flag).

    True when there are more than ``checks`` values and the best of the last
    ``checks`` is not at least ``rel`` (relative) better than the best before
    them. The best of several checks is used so that one noisy check cannot
    decide the flag in either direction.
    """
    history = changed_nll_history
    if len(history) <= checks:
        return False
    return min(history[-checks:]) > (1 - rel) * min(history[:-checks])


def search_trials(
    family: str,
    arms: list[str],
    grid: list[float],
    extra: dict[str, float | None],
    examples: int,
) -> list[RunSpec]:
    """List the search trials (spec 5.6, 5.9): per arm, the grid then its extra trial."""
    trials = []
    for arm in arms:
        lrs = list(grid)
        if extra[arm] is not None:
            lrs.append(extra[arm])
        for lr in lrs:
            run_id = trial_id(family, arm, lr)
            trials.append(RunSpec(run_id, family, arm, 0, lr, examples, None))
    return trials


def main_runs(
    family: str,
    arms: list[str],
    seeds: list[int],
    winners: dict[str, float],
    budget: int,
) -> list[RunSpec]:
    """List the main runs in the order of spec 5.9: seed by seed, both arms together.

    The seed-0 run of each arm continues from that arm's winning search trial.
    """
    runs = []
    for seed in seeds:
        for arm in arms:
            continues = trial_id(family, arm, winners[arm]) if seed == 0 else None
            runs.append(
                RunSpec(main_id(family, arm, seed), family, arm, seed, winners[arm], budget, continues)
            )
    return runs

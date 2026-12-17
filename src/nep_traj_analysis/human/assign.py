"""Who labels which steps of a batch, from two settings: each labeller's share, and the fewest labels per step.

A rule is a function (items, shares, min_labels, rng) -> {labeller: item IDs}. To add one, write the function and add
it to ASSIGNMENT_RULES; the batch config then names it in `assign.rule`.

The assignment is kept in the key folder, away from the people who label, and is part of the sheet_id.
"""
from collections.abc import Callable
from itertools import combinations

import numpy as np
import pandas as pd


def whole_windows(items: pd.DataFrame, shares: dict[str, float], min_labels: int,
                  rng: np.random.Generator) -> dict[str, list[str]]:
    """Deals whole windows, so that a person reads few windows and labels every step of each.

    1. Give each labeller a quota: their share of the batch's steps.
    2. Take the windows from the longest to the shortest. Give each to the min_labels labellers with the most quota
       left. Placing the long windows first lets the short ones even out the quotas.
    3. Give what is left of the quotas to the windows with the fewest labellers, as long as the window fits.
    The generator breaks ties between equal windows and equal quotas.

    Every step therefore gets at least min_labels labels, and every labeller's share is met to within one window. Only
    step 2 can go over a quota, when no labeller has room for the window.

    Args:
        items: One row per step, with item_id and window_id.
        shares: Each labeller's share of the steps.
        min_labels: The fewest labellers per window.
        rng: The seeded generator.

    Returns:
        Each labeller's item IDs, in no particular order.
    """
    size = items.groupby("window_id").size()
    windows = sorted(rng.permutation(size.index.to_numpy()), key=lambda w: -size[w])
    left = {code: share * len(items) for code, share in shares.items()}
    given: dict[str, list[str]] = {w: [] for w in windows}

    def give(window: str, code: str) -> None:
        given[window].append(code)
        left[code] -= size[window]

    for window in windows:
        for code in sorted(rng.permutation(list(shares)), key=lambda c: -left[c])[:min_labels]:
            give(window, code)
    for window in sorted(windows, key=lambda w: len(given[w])):
        for code in sorted(shares, key=lambda c: -left[c]):
            if code not in given[window] and left[code] >= size[window]:
                give(window, code)
    return {code: items.loc[[code in given[w] for w in items["window_id"]], "item_id"].tolist() for code in shares}


ASSIGNMENT_RULES: dict[str, Callable[[pd.DataFrame, dict[str, float], int, np.random.Generator],
                                     dict[str, list[str]]]] = {
    "whole_windows": whole_windows,
}


def assign_items(items: pd.DataFrame, shares: dict[str, float], min_labels: int, rule: str, seed: int) -> pd.DataFrame:
    """Assigns the steps by the named rule, and gives each labeller their own order.

    The order shuffles each labeller's windows and keeps the steps of a window together, in step order. Effects of
    position, such as learning the rules on the first steps or tiring on the last, then do not fall on the same steps
    for everyone.

    Args:
        items: One row per step, with item_id, window_id and t.
        shares: Each labeller's share of the steps.
        min_labels: The fewest labels per step.
        rule: A name in ASSIGNMENT_RULES.
        seed: Seeds the rule and the orders.

    Returns:
        One row per labeller and step: labeller, position (1 for the labeller's first step) and item_id. Labellers
        keep the order of `shares`.

    Raises:
        ValueError: If the rule is unknown.
    """
    if rule not in ASSIGNMENT_RULES:
        raise ValueError(f"assignment rule {rule!r}; known: {sorted(ASSIGNMENT_RULES)}")
    rng = np.random.default_rng(seed)
    mine = ASSIGNMENT_RULES[rule](items, shares, min_labels, rng)
    parts = []
    for code in shares:
        own = items[items["item_id"].isin(mine[code])]
        rank = {window: i for i, window in enumerate(rng.permutation(own["window_id"].unique()))}
        own = own.assign(rank=own["window_id"].map(rank)).sort_values(["rank", "t"])
        parts.append(pd.DataFrame({"labeller": code, "position": range(1, len(own) + 1), "item_id": own["item_id"]}))
    assignment = pd.concat(parts, ignore_index=True)
    labels_per_step = assignment.groupby("item_id").size().reindex(items["item_id"], fill_value=0)
    assert labels_per_step.min() >= min_labels, f"rule {rule!r} left a step with {labels_per_step.min()} labels"
    return assignment


def items_by_labeller(assignment: pd.DataFrame) -> dict[str, list[str]]:
    """Each labeller's item IDs, in their own order."""
    return {code: part.sort_values("position")["item_id"].tolist()
            for code, part in assignment.groupby("labeller", sort=False)}


def assignment_summary(assignment: pd.DataFrame, items: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The workload of each labeller, and the steps that each pair of labellers shares.

    Args:
        assignment: From assign_items.
        items: One row per step, with item_id and window_id.

    Returns:
        Per labeller: windows, steps and share of the batch's steps. Per pair: shared steps.
    """
    joined = assignment.merge(items[["item_id", "window_id"]], on="item_id", validate="many_to_one")
    load = joined.groupby("labeller", sort=False).agg(windows=("window_id", "nunique"), steps=("item_id", "size"))
    load["share"] = load["steps"] / len(items)
    own = {code: set(part["item_id"]) for code, part in assignment.groupby("labeller", sort=False)}
    pairs = [{"labeller_a": a, "labeller_b": b, "shared steps": len(own[a] & own[b])} for a, b in combinations(own, 2)]
    return load.reset_index(), pd.DataFrame(pairs, columns=["labeller_a", "labeller_b", "shared steps"])

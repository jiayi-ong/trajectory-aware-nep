"""Which labellers label which items of a sheet: every item by the same number of people.

The rule (assign_items):
1. List every group of `per_item` labellers. For 5 labellers and 3 per item, there are 10 groups: L1-L2-L3,
   L1-L2-L4, ..., L3-L4-L5. Shuffle the order of the groups with the seed.
2. Shuffle the items within each stratum with the seed, and put the strata one after another.
3. Deal the items to the groups in turn: the first item to the first group, the second to the second, and so on,
   starting again at the first group after the last.
4. Give each labeller their own order: shuffle the windows of their items with the seed, and list each window's
   items together, in step order.

Why this rule:
- Every item gets exactly `per_item` labellers, so every item can have a majority.
- Every group is used equally often, give or take one. When the number of items is a multiple of the number of
  groups, every labeller gets exactly items * per_item / labellers items, and every pair of labellers shares the
  same number of items. Otherwise these counts differ by a little, which the sheet notebook shows.
- Dealing one stratum after another, without restarting the groups, spreads each stratum over the groups. So each
  labeller gets a mix of the strata, and a labeller's answers are not tied to the strata of their items.
- An own order per labeller keeps effects of position (learning the rules on the first items, tiring on the last,
  an answer colouring the next) from falling on the same items for everyone. Two labellers' disagreement on an item
  is then less likely to come from both having reached it late. Each window's items stay together, so that a
  labeller reads a window once; the windows' order is what is shuffled.
- Steps 1 to 3 draw from the seed before step 4, so the order does not change who labels which item.

The assignment is part of the key: it is kept from the labellers in the key folder, and it changes the sheet_id.
The page holds each code's item IDs only, which reveal no label.
"""
from itertools import combinations

import numpy as np
import pandas as pd

ASSIGNMENT_COLUMNS = ["labeller", "position", "item_id"]


def assign_items(items: pd.DataFrame, labellers: list[str], per_item: int, seed: int) -> pd.DataFrame:
    """Assigns each item to `per_item` labellers (see the module docstring for the rule).

    Args:
        items: One row per item, with columns item_id, stratum, window_id and t (the step in its window).
        labellers: The labeller codes, in config order.
        per_item: The number of labellers per item, from 1 to len(labellers).
        seed: Seeds the order of the groups, the shuffle within each stratum and each labeller's order.

    Returns:
        One row per item and labeller: labeller, position (1 for the labeller's first item) and item_id. Sorted by
        labeller (in config order), then by position.
    """
    assert 1 <= per_item <= len(labellers) and len(set(labellers)) == len(labellers), "checked by the config"
    assert items["item_id"].is_unique, "item IDs must be unique"
    rng = np.random.default_rng(seed)
    groups = list(combinations(labellers, per_item))
    groups = [groups[i] for i in rng.permutation(len(groups))]
    dealt = []
    for name in sorted(items["stratum"].unique()):
        ids = items.loc[items["stratum"] == name, "item_id"].tolist()
        dealt += [ids[i] for i in rng.permutation(len(ids))]
    mine: dict[str, list[str]] = {code: [] for code in labellers}
    for slot, item_id in enumerate(dealt):
        for code in groups[slot % len(groups)]:
            mine[code].append(item_id)
    where = items.set_index("item_id")[["window_id", "t"]]
    rows = []
    for code in labellers:
        own = where.loc[mine[code]].reset_index()
        windows = own["window_id"].unique()
        rank = {window: i for i, window in enumerate(windows[rng.permutation(len(windows))])}
        own = own.assign(_rank=own["window_id"].map(rank)).sort_values(["_rank", "t"])
        rows += [{"labeller": code, "position": i, "item_id": item_id}
                 for i, item_id in enumerate(own["item_id"], start=1)]
    return pd.DataFrame(rows, columns=ASSIGNMENT_COLUMNS)


def items_by_labeller(assignment: pd.DataFrame) -> dict[str, list[str]]:
    """Each labeller's item IDs, in their own order (the position column): what the page needs."""
    return {code: part.sort_values("position")["item_id"].tolist()
            for code, part in assignment.groupby("labeller", sort=False)}


def assignment_summary(assignment: pd.DataFrame, items: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Checks of the balance: items per labeller and stratum, and items shared by each pair of labellers.

    Args:
        assignment: From assign_items.
        items: One row per item, with columns item_id and stratum.

    Returns:
        Per labeller: one column per stratum and a total. Per pair of labellers: the number of items both label.
    """
    joined = assignment.merge(items[["item_id", "stratum"]], on="item_id", validate="many_to_one")
    per_labeller = pd.crosstab(joined["labeller"], joined["stratum"], margins=True, margins_name="total")
    per_labeller = per_labeller.drop(index="total")
    sets = {code: set(part["item_id"]) for code, part in assignment.groupby("labeller", sort=False)}
    pairs = pd.DataFrame([{"labeller_a": a, "labeller_b": b, "shared items": len(sets[a] & sets[b])}
                          for a, b in combinations(sets, 2)], columns=["labeller_a", "labeller_b", "shared items"])
    return per_labeller.reset_index(), pairs

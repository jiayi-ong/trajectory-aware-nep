"""Tests for nep_traj_analysis.human.assign: which labellers label which items."""
from itertools import combinations

import pandas as pd

from nep_traj_analysis.human.assign import assign_items, assignment_summary, items_by_labeller

CODES = ["L1", "L2", "L3", "L4", "L5"]


def make_items(sizes: dict[str, int]) -> pd.DataFrame:
    """Items H001, H002, ... with the given number of items per stratum, four items (steps 1 to 4) per window."""
    strata = [name for name, size in sizes.items() for _ in range(size)]
    n = len(strata)
    return pd.DataFrame({"item_id": [f"H{i:03d}" for i in range(1, n + 1)], "stratum": strata,
                         "window_id": [f"w{i // 4:03d}" for i in range(n)], "t": [i % 4 + 1 for i in range(n)]})


def test_100_items_3_of_5_give_60_each_and_30_per_pair() -> None:
    items = make_items({"both yes": 30, "both no": 40, "both unclear": 20, "runs differ": 10})
    assignment = assign_items(items, CODES, per_item=3, seed=1)
    per_item = assignment.groupby("item_id")["labeller"].agg(list)
    assert len(per_item) == 100 and all(len(set(codes)) == 3 for codes in per_item)
    assert assignment["labeller"].value_counts().to_dict() == {code: 60 for code in CODES}
    sets = {code: set(part["item_id"]) for code, part in assignment.groupby("labeller")}
    assert {len(sets[a] & sets[b]) for a, b in combinations(CODES, 2)} == {30}


def test_each_stratum_is_spread_over_the_labellers() -> None:
    # Two strata of 50 items: each is a multiple of the 10 groups, so every labeller gets 30 items of each.
    items = make_items({"easy": 50, "hard": 50})
    assignment = assign_items(items, CODES, per_item=3, seed=2)
    per_labeller, _ = assignment_summary(assignment, items)
    assert per_labeller[["easy", "hard", "total"]].values.tolist() == [[30, 30, 60]] * 5


def test_small_strata_go_to_different_groups() -> None:
    # A stratum of 4 items, no more than the 10 groups, gets 4 different groups of labellers.
    items = make_items({"runs differ": 4, "both no": 26})
    assignment = assign_items(items, CODES, per_item=3, seed=3)
    rare = items.loc[items["stratum"] == "runs differ", "item_id"]
    groups = assignment[assignment["item_id"].isin(rare)].groupby("item_id")["labeller"].agg(tuple)
    assert groups.nunique() == 4


def test_the_seed_decides_the_assignment() -> None:
    items = make_items({"a": 20, "b": 20})
    first = assign_items(items, CODES, per_item=3, seed=4)
    assert first.equals(assign_items(items, CODES, per_item=3, seed=4))
    assert not first.equals(assign_items(items, CODES, per_item=3, seed=5))


def test_every_labeller_per_item_means_everyone_labels_everything() -> None:
    items = make_items({"a": 7})
    assignment = assign_items(items, CODES, per_item=5, seed=6)
    assert {code: sorted(ids) for code, ids in items_by_labeller(assignment).items()} == {
        code: items["item_id"].tolist() for code in CODES}


def test_a_number_of_items_that_is_not_a_multiple_stays_close_to_even() -> None:
    # 32 items over 10 groups: the loads can differ, but by little.
    items = make_items({"a": 10, "b": 22})
    loads = assign_items(items, CODES, per_item=3, seed=7)["labeller"].value_counts()
    assert loads.sum() == 96 and loads.max() - loads.min() <= 2


def test_items_by_labeller_keeps_config_order() -> None:
    items = make_items({"a": 10})
    assignment = assign_items(items, ["B", "A"], per_item=1, seed=8)
    assert list(items_by_labeller(assignment)) == ["B", "A"]
    assert assignment["labeller"].tolist()[:5] == ["B"] * 5


def test_each_labeller_has_an_own_order_with_windows_kept_together() -> None:
    items = make_items({"a": 50, "b": 50})
    orders = items_by_labeller(assign_items(items, CODES, per_item=5, seed=9))   # everyone has all 100 items
    assert len({tuple(order) for order in orders.values()}) == 5                 # five different orders
    where = items.set_index("item_id")
    for order in orders.values():
        windows = where.loc[order, "window_id"].tolist()
        runs = [w for i, w in enumerate(windows) if i == 0 or w != windows[i - 1]]
        assert len(runs) == len(set(windows))                                    # a window is read once
        for _, part in where.loc[order].groupby("window_id", sort=False):
            assert part["t"].is_monotonic_increasing                             # steps in order within it


def test_positions_count_from_one_for_each_labeller_in_config_order() -> None:
    items = make_items({"a": 30, "b": 10})
    assignment = assign_items(items, CODES, per_item=3, seed=10)
    assert assignment["labeller"].unique().tolist() == CODES
    assert assignment["position"].tolist() == [
        p for code in CODES for p in range(1, (assignment["labeller"] == code).sum() + 1)]

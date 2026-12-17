"""Tests for nep_traj_analysis.human.assign: which labellers label which items."""
import pandas as pd
import pytest

from nep_traj_analysis.human.assign import assign_items, assignment_summary, items_by_labeller

PEOPLE = ["L1", "L2", "L3", "L4", "L5"]
SIZES = [16, 16, 16, 16, 13, 11, 6, 4, 4, 3, 3, 3, 2, 2, 2, 16]   # steps per window, as uneven as the pilot's


def make_items(sizes: list[int]) -> pd.DataFrame:
    """Items H001, H002, ...: window wi holds sizes[i] steps."""
    rows = [{"window_id": f"w{i:02d}", "t": t} for i, size in enumerate(sizes) for t in range(1, size + 1)]
    return pd.DataFrame(rows).assign(item_id=[f"H{i:03d}" for i in range(1, len(rows) + 1)])


def shares(human: float, llm: float = 1.0) -> dict[str, float]:
    return {"run_1": llm, **dict.fromkeys(PEOPLE, human)}


@pytest.mark.parametrize("human, min_labels", [(0.6, 4), (0.4, 3), (0.8, 5), (1.0, 6), (0.7, 4)])
@pytest.mark.parametrize("seed", range(5))
def test_every_step_gets_min_labels_and_every_labeller_about_their_share(human: float, min_labels: int,
                                                                         seed: int) -> None:
    items = make_items(SIZES)
    assignment = assign_items(items, shares(human), min_labels, "whole_windows", seed)
    assert not assignment.duplicated(["labeller", "item_id"]).any()
    assert assignment.groupby("item_id").size().reindex(items["item_id"], fill_value=0).min() >= min_labels
    load = assignment["labeller"].value_counts()
    assert load["run_1"] == len(items)
    assert all(abs(load[code] - human * len(items)) <= max(SIZES) for code in PEOPLE)


def test_a_labeller_gets_whole_windows() -> None:
    items = make_items(SIZES)
    joined = assign_items(items, shares(0.6), 4, "whole_windows", 1).merge(items, on="item_id")
    sizes = items.groupby("window_id").size()
    for _, part in joined.groupby("labeller"):
        got = part.groupby("window_id").size()
        assert got.to_dict() == sizes[got.index].to_dict()


def test_an_llm_can_have_a_share_too() -> None:
    items = make_items(SIZES)
    load = assign_items(items, shares(0.6, llm=0.5), 3, "whole_windows", 1)["labeller"].value_counts()
    assert abs(load["run_1"] - 0.5 * len(items)) <= max(SIZES)


def test_the_seed_decides_the_assignment() -> None:
    items = make_items(SIZES)
    first = assign_items(items, shares(0.6), 4, "whole_windows", 4)
    assert first.equals(assign_items(items, shares(0.6), 4, "whole_windows", 4))
    assert not first.equals(assign_items(items, shares(0.6), 4, "whole_windows", 5))


def test_each_labeller_has_an_own_order_with_windows_kept_together() -> None:
    items = make_items(SIZES)
    orders = items_by_labeller(assign_items(items, shares(1.0), 6, "whole_windows", 9))   # everyone has every item
    assert list(orders) == ["run_1", *PEOPLE]
    assert len({tuple(orders[code]) for code in PEOPLE}) == 5
    where = items.set_index("item_id")
    for order in orders.values():
        windows = where.loc[order, "window_id"].tolist()
        changes = [w for i, w in enumerate(windows) if i == 0 or w != windows[i - 1]]
        assert len(changes) == len(set(windows))                                  # a window is read once
        for _, part in where.loc[order].groupby("window_id", sort=False):
            assert part["t"].is_monotonic_increasing


def test_summary_counts_steps_windows_and_shared_steps() -> None:
    items = make_items([2, 3])
    assignment = pd.DataFrame({"labeller": ["A", "A", "B", "B", "B", "B", "B"], "position": [1, 2, 1, 2, 3, 4, 5],
                               "item_id": ["H001", "H002", "H001", "H002", "H003", "H004", "H005"]})
    load, pairs = assignment_summary(assignment, items)
    assert load.values.tolist() == [["A", 1, 2, 0.4], ["B", 2, 5, 1.0]]
    assert pairs.values.tolist() == [["A", "B", 2]]


def test_an_unknown_rule_is_refused() -> None:
    with pytest.raises(ValueError, match="whole_windows"):
        assign_items(make_items([2]), shares(1.0), 1, "by_magic", 1)

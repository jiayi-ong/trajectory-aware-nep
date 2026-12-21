"""Tests for nep_data.splits: developer units and the seeded, developer-disjoint split (protocol DR-03)."""
import pandas as pd

from nep_data.splits import assign_splits, developer_units


def _developers(n: int, states: int = 10, reserved: set[str] = frozenset()) -> pd.DataFrame:
    names = [f"d{i:03d}" for i in range(n)]
    return pd.DataFrame({"developer": names, "unit": names, "n_states": [states] * n,
                         "reserved": [name in reserved for name in names]})


def test_cluster_members_share_one_unit_and_others_are_alone():
    clusters = pd.DataFrame({"developer": ["b", "c"], "cluster_id": [0, 0]})
    units = developer_units(["a", "b", "c"], clusters)
    assert units["b"] == units["c"] == "cluster:0"
    assert units["a"] == "developer:a"


def test_split_sizes_follow_the_fractions_within_a_bin():
    splits = assign_splits(_developers(100), fractions=(0.8, 0.1, 0.1), volume_quantiles=[], seed=1)
    assert splits.value_counts().to_dict() == {"train": 80, "validation": 10, "test": 10}


def test_reserved_developers_never_go_to_test():
    reserved = {f"d{i:03d}" for i in range(50)}
    table = _developers(100, reserved=reserved)
    for seed in range(20):
        splits = assign_splits(table, fractions=(0.8, 0.1, 0.1), volume_quantiles=[], seed=seed)
        assert not (splits[list(reserved)] == "test").any()
        assert (splits == "test").sum() == 10


def test_a_cluster_stays_on_one_side():
    table = _developers(40)
    table.loc[table.index[:6], "unit"] = "cluster:0"
    splits = assign_splits(table, fractions=(0.8, 0.1, 0.1), volume_quantiles=[], seed=3)
    assert splits[table["developer"][:6].tolist()].nunique() == 1


def test_one_reserved_member_keeps_its_whole_cluster_out_of_test():
    table = _developers(30)
    table.loc[table.index[:3], "unit"] = "cluster:0"
    table.loc[table.index[0], "reserved"] = True
    for seed in range(20):
        splits = assign_splits(table, fractions=(0.8, 0.1, 0.1), volume_quantiles=[], seed=seed)
        assert not (splits[table["developer"][:3].tolist()] == "test").any()


def test_the_same_seed_gives_the_same_split():
    table = _developers(60)
    first = assign_splits(table, fractions=(0.8, 0.1, 0.1), volume_quantiles=[0.5], seed=7)
    second = assign_splits(table, fractions=(0.8, 0.1, 0.1), volume_quantiles=[0.5], seed=7)
    assert first.equals(second)


def test_each_volume_bin_gets_its_own_share_of_test():
    table = pd.concat([_developers(50, states=1), _developers(50, states=100)], ignore_index=True)
    table["developer"] = [f"x{i:03d}" for i in range(100)]
    table["unit"] = table["developer"]
    splits = assign_splits(table, fractions=(0.8, 0.1, 0.1), volume_quantiles=[0.5], seed=2)
    small = splits[table["developer"][:50].tolist()]
    assert (small == "test").sum() == 5


def test_validation_is_not_enriched_for_the_units_test_skips():
    # Half the developers are reserved. Test must skip them, but validation draws regardless of reservation,
    # so on average half of validation is reserved. Taking test's skipped units first would make it nearly all.
    reserved = {f"d{i:03d}" for i in range(0, 100, 2)}
    table = _developers(100, reserved=reserved)
    in_validation = []
    for seed in range(200):
        splits = assign_splits(table, fractions=(0.8, 0.1, 0.1), volume_quantiles=[], seed=seed)
        in_validation.append(splits[list(reserved)].eq("validation").sum())
    assert 4.0 < sum(in_validation) / len(in_validation) < 6.0

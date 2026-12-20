"""The developer-disjoint split of the clean streams into train, validation and test (protocol DR-03).

The split unit is the **developer cluster**. EDA notebook 03 linked developers whose files share at least five
distinctive lines, and found 84 developers in 30 clusters. They may be a team, users of one source, or one person
under two IDs. Whichever is true, splitting such a cluster would let shared code leak from train into test, so a
cluster is placed whole. Every other developer is a unit alone.

The draw follows the paper's proportions, 80 / 10 / 10 of developers, inside bins of developer volume, so that
heavy and light developers reach every split. Developers whose windows were sent to the LLM for labelling
("reserved") are never placed in test, with their whole unit, so that no test developer informs the change-point
detector.
"""
import numpy as np
import pandas as pd

__all__ = ["assign_splits", "developer_units"]

SPLITS = ("train", "validation", "test")


def developer_units(developers: list[str], clusters: pd.DataFrame) -> pd.Series:
    """Names the split unit of every developer.

    Args:
        developers: Every developer ID.
        clusters: One row per developer in a cluster, with `developer` and `cluster_id` (the clean streams'
            `developer_clusters` table).

    Returns:
        A Series indexed by developer: "cluster:<id>" for cluster members, "developer:<id>" for the others.
    """
    cluster_of = clusters.set_index("developer")["cluster_id"]
    units = [f"cluster:{cluster_of[d]}" if d in cluster_of.index else f"developer:{d}" for d in developers]
    return pd.Series(units, index=developers, name="unit")


def _half_up(x: float) -> int:
    """Rounds half up (2.5 -> 3), unlike Python's round, which rounds half to even."""
    return int(np.floor(x + 0.5))


def assign_splits(developers: pd.DataFrame, fractions: tuple[float, float, float], volume_quantiles: list[float],
                  seed: int) -> pd.Series:
    """Draws the split once, by unit, inside bins of unit volume.

    The steps:
    1. A unit's volume is the clean states of its developers; it is reserved if any of its developers is.
    2. Units are binned by volume, at the given quantiles of the unit volumes.
    3. Inside each bin (in increasing order of volume), the units are shuffled once by one seeded generator.
    4. Test takes units in that order, skipping reserved units, until it holds half-up(test fraction x the bin's
       developers). Validation then takes the units that follow test's last pick, reserved or not, until it holds
       its share. Train takes the rest, including the reserved units test skipped. Starting validation after
       test's last pick keeps it a random draw: if it took the skipped units first, it would be enriched for
       reserved developers. A cluster can make a split overshoot its share by less than the cluster's size.

    Args:
        developers: One row per developer, with `developer`, `unit`, `n_states` and `reserved` (bool).
        fractions: (train, validation, test) shares of developers; they must sum to 1.
        volume_quantiles: Quantiles of unit volume that separate the bins; [] gives one bin.
        seed: Seed of the one generator that shuffles every bin.

    Returns:
        A Series indexed by developer with "train", "validation" or "test".
    """
    assert abs(sum(fractions) - 1.0) < 1e-9, "the three fractions must sum to 1"
    _, validation_share, test_share = fractions
    units = (developers.groupby("unit")
             .agg(n_developers=("developer", "size"), volume=("n_states", "sum"), reserved=("reserved", "any"))
             .sort_index())
    edges = np.quantile(units["volume"], volume_quantiles) if volume_quantiles else np.array([])
    units["bin"] = np.searchsorted(edges, units["volume"].to_numpy(), side="right")
    rng = np.random.default_rng(seed)
    split_of_unit: dict[str, str] = {}
    for _, members in units.groupby("bin", sort=True):
        order = members.index[rng.permutation(len(members))]
        n_developers = int(members["n_developers"].sum())
        test_target = _half_up(test_share * n_developers)
        validation_target = _half_up(validation_share * n_developers)
        test_count = validation_count = 0
        for unit in order:
            if test_count < test_target:
                if members.at[unit, "reserved"]:
                    split_of_unit[unit] = "train"  # skipped by test, so not drawn for validation either
                else:
                    split_of_unit[unit] = "test"
                    test_count += members.at[unit, "n_developers"]
            elif validation_count < validation_target:
                split_of_unit[unit] = "validation"
                validation_count += members.at[unit, "n_developers"]
            else:
                split_of_unit[unit] = "train"
    return pd.Series([split_of_unit[u] for u in developers["unit"]], index=developers["developer"].to_numpy(),
                     name="split")

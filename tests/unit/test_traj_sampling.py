"""Tests for strata, eligibility and the stratified sample (design 6.3)."""
import math

import pandas as pd

from nep_traj_analysis.config import SamplingConfig
from nep_traj_analysis.sampling import allocate, draw_sample, eligibility, stratum_label

CFG = SamplingConfig(sampling_seed=7, coverage_ratio=0.2, min_snapshots=2, max_trajectory_chars=80000,
                     strata_edges=[2, 4, 9, 22], min_per_stratum=2)


def make_groups() -> pd.DataFrame:
    """60 groups: 1 to 30 snapshots, a few too long or with errors."""
    records = []
    for i in range(60):
        n = 1 + i % 30
        records.append({"group_id": f"g{i:03d}", "n_rows": n,
                        "total_chars": 90_000 if i % 17 == 0 else 100 * n,
                        "n_validation_errors": 1 if i % 13 == 0 else 0})
    return pd.DataFrame(records)


def test_stratum_labels() -> None:
    """Snapshot counts map to half-open strata; counts below the first edge are below_min."""
    edges = [2, 4, 9, 22]
    assert [stratum_label(n, edges) for n in (1, 2, 3, 4, 8, 9, 21, 22, 424)] == [
        "below_min", "[2,4)", "[2,4)", "[4,9)", "[4,9)", "[9,22)", "[9,22)", "[22,inf)", "[22,inf)"]


def test_allocate_half_up_floor_and_cap() -> None:
    """n_h = min(N_h, max(floor, round-half-up(ratio * N_h)))."""
    assert allocate({"a": 125}, 0.02, 0) == {"a": 3}      # 2.5 -> 3; banker's rounding would give 2
    assert allocate({"b": 100}, 0.02, 10) == {"b": 10}    # the floor binds
    assert allocate({"c": 4}, 0.02, 10) == {"c": 4}       # capped at N_h
    assert allocate({"d": 1575}, 0.02, 10) == {"d": 32}   # 31.5 -> 32
    assert allocate({"e": 0}, 0.02, 10) == {"e": 0}


def test_eligibility_reasons() -> None:
    """Each failed condition is named, in a fixed order, joined by ';'."""
    groups = pd.DataFrame([
        {"group_id": "a", "n_rows": 1, "total_chars": 10, "n_validation_errors": 0},
        {"group_id": "b", "n_rows": 5, "total_chars": 90_000, "n_validation_errors": 1},
        {"group_id": "c", "n_rows": 3, "total_chars": 500, "n_validation_errors": 0},
        {"group_id": "d", "n_rows": 3, "total_chars": 80_000, "n_validation_errors": 0},
    ])
    out = eligibility(groups, CFG).set_index("group_id")
    assert out.loc["a", "drop_reason"] == "too_few_snapshots"
    assert out.loc["b", "drop_reason"] == "too_long;validation_error"
    assert out.loc["c", "drop_reason"] == "" and out.loc["c", "eligible"]
    assert out.loc["d", "eligible"]                       # exactly at the limit is kept
    assert list(out["stratum"]) == ["below_min", "[4,9)", "[2,4)", "[2,4)"]


def test_sample_sizes_and_inclusion_probabilities() -> None:
    """Each stratum gets its allocation, and pi_h = n_h / N_h is recorded for eligible groups only."""
    out = draw_sample(eligibility(make_groups(), CFG), CFG)
    eligible = out[out["eligible"]]
    counts = eligible.groupby("stratum").size().to_dict()
    expected = allocate(counts, CFG.coverage_ratio, CFG.min_per_stratum)
    assert out[out["sampled"]].groupby("stratum").size().to_dict() == expected
    for stratum, n_h in expected.items():
        probs = eligible.loc[eligible["stratum"] == stratum, "inclusion_prob"]
        assert (probs == n_h / counts[stratum]).all()
    ineligible = out[~out["eligible"]]
    assert ineligible["inclusion_prob"].isna().all() and not ineligible["sampled"].any()


def test_sample_deterministic_and_order_independent() -> None:
    """The same seed gives the same sample whatever the input row order."""
    groups = make_groups()
    a = draw_sample(eligibility(groups, CFG), CFG)
    b = draw_sample(eligibility(groups.sample(frac=1, random_state=1), CFG), CFG)
    assert set(a.loc[a["sampled"], "group_id"]) == set(b.loc[b["sampled"], "group_id"])


def test_sample_changes_with_seed() -> None:
    """A different seed draws a different sample (the seed is actually used)."""
    groups = make_groups()
    other = SamplingConfig(**{**CFG.__dict__, "sampling_seed": 8})
    a = draw_sample(eligibility(groups, CFG), CFG)
    b = draw_sample(eligibility(groups, other), other)
    assert set(a.loc[a["sampled"], "group_id"]) != set(b.loc[b["sampled"], "group_id"])


def test_full_coverage_samples_every_eligible_group() -> None:
    """coverage_ratio 1.0 samples every eligible group with probability 1."""
    full = SamplingConfig(**{**CFG.__dict__, "coverage_ratio": 1.0, "min_per_stratum": 0})
    out = draw_sample(eligibility(make_groups(), full), full)
    assert (out["sampled"] == out["eligible"]).all()
    assert all(math.isclose(p, 1.0) for p in out.loc[out["eligible"], "inclusion_prob"])

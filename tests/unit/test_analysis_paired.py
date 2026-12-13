"""Tests for the paired-test, ranking-flip and power helpers (design 6.7.7 to 6.7.9)."""

import dataclasses
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from analysis_fixtures import examples_for
from nep_assess.evaluate import MetricRun
from nep_assess.stats.bootstrap import percentile_interval
from nep_assess.stats.compare import Estimate, boot_weights, paired_estimate
from nep_assess.stats.inference import mde
from nep_eval.analysis.flips import (
    classify_flip, common_support_ids, flip_support, min_follow_up, point_flip, population_driven,
)
from nep_eval.analysis.paired import (
    direction_sign, interval_status, oriented_paired_estimate, paired_ids,
)
from nep_eval.analysis.power import mde_row, projected_mde, replicate_se
from nep_eval.metrics.base import MetricInput
from nep_eval.metrics.registry import METRICS, evidence_table, resolve_params
from scoring_fixtures import fixture_inputs

INPUTS = fixture_inputs()
IDS = sorted(item.example_id for item in INPUTS)
LABELS = sorted({item.developer_id for item in INPUTS})
W = boot_weights(LABELS, 200, 7)
EXTRA = "\nproposed = 1\n"  # An added line: one predicted insert block.


def with_predictions(predict: Callable[[MetricInput], str | None]) -> list[MetricInput]:
    """The fixture inputs with another prediction per example."""
    return [dataclasses.replace(item, predicted=predict(item)) for item in INPUTS]


NEVER = with_predictions(lambda item: item.current)  # proposes no edit anywhere
ALWAYS = with_predictions(lambda item: item.current + EXTRA)  # proposes an edit everywhere
# The fixture's predictions, plus a needless edit at odd anchors (one no-edit target, in d1).
ODD_EXTRA = with_predictions(
    lambda item: item.current + EXTRA if item.anchor_index % 2 else item.predicted)


def info_for(key: str) -> dict:
    """A metric_info entry (Task 10's format) for the registry defaults of one key."""
    definition = METRICS[key]
    return {"key": key, "version": definition.version, "params": resolve_params(definition, {}),
            "direction": definition.direction, "primary": definition.primary,
            "unit": definition.unit, "population": definition.population}


def table_for(key: str, inputs: list[MetricInput]) -> pd.DataFrame:
    """The evidence table of one metric, at its default params."""
    return evidence_table(METRICS[key], inputs, resolve_params(METRICS[key], {}))


def test_paired_ids_populations() -> None:
    # e5 is only in arm A, so it is not shared. e4 is invalid in both arms: counted twice.
    examples_a = pd.DataFrame({"example_id": ["e3", "e1", "e2", "e4", "e5"],
                               "is_valid": [True, True, False, False, True]})
    examples_b = pd.DataFrame({"example_id": ["e1", "e2", "e3", "e4"],
                               "is_valid": [True, True, False, False]})
    ids, counts = paired_ids(examples_a, examples_b, "valid")
    assert ids == ["e1"]
    assert counts == {"n_shared": 4, "n_excluded_not_valid_a": 2, "n_excluded_not_valid_b": 2}
    ids, counts = paired_ids(examples_a, examples_b, "scheduled")
    assert ids == ["e1", "e2", "e3", "e4"]
    assert counts == {"n_shared": 4, "n_excluded_not_valid_a": 0, "n_excluded_not_valid_b": 0}
    with pytest.raises(ValueError, match="population"):
        paired_ids(examples_a, examples_b, "block")


def test_direction_sign() -> None:
    assert direction_sign("higher") == 1
    assert direction_sign("lower") == -1
    with pytest.raises(ValueError, match="descriptive"):
        direction_sign("descriptive")


def test_identical_arms_give_zero() -> None:
    t, info = table_for("edit_f1", INPUTS), info_for("edit_f1")
    est = oriented_paired_estimate(t, t, info, IDS, LABELS, W, 0.95, "developer_id")
    assert est.estimate == 0 and est.lo == est.hi == 0


def test_lower_is_better_orientation() -> None:
    # fir: arm A never intervenes (FIR 0), arm B always does (FIR 1). Lower is better, so A wins.
    info = info_for("fir")
    est = oriented_paired_estimate(table_for("fir", NEVER), table_for("fir", ALWAYS), info, IDS,
                                   LABELS, W, 0.95, "developer_id")
    assert est.estimate == pytest.approx(1.0)
    assert est.estimate > 0 and est.lo > 0 and est.hi > 0


@pytest.mark.parametrize("key", ["edit_f1", "fir"])
def test_matches_compare_for_developer_cluster(key: str) -> None:
    info = info_for(key)
    ids = IDS[1:]  # a proper subset, so the restriction to ids is exercised
    table_a, table_b = table_for(key, INPUTS), table_for(key, ODD_EXTRA)
    est = oriented_paired_estimate(table_a, table_b, info, ids, LABELS, W, 0.95, "developer_id")

    runs = []
    for table in (table_a, table_b):
        kept = table[table["example_id"].isin(ids)]
        runs.append(MetricRun(key, info["params"], kept, METRICS[key].pool(kept, info["params"])))
    raw = paired_estimate(runs[0], runs[1], info["primary"], LABELS, W, 0.95)
    sign = direction_sign(info["direction"])
    assert est.estimate == pytest.approx(sign * raw.estimate)
    np.testing.assert_array_equal(est.replicates, sign * raw.replicates)
    assert est.undefined_share == raw.undefined_share
    # Under s = -1 the bounds swap: [L, U] becomes [-U, -L] (paired_tests.md, section 4).
    assert (est.lo, est.hi) == ((raw.lo, raw.hi) if sign == 1 else (-raw.hi, -raw.lo))
    assert est.lo < est.hi  # the replicates vary, so the swap is visible
    lo, hi, _ = percentile_interval(est.replicates, 0.95)
    assert (est.lo, est.hi) == (pytest.approx(lo), pytest.approx(hi))


def test_example_cluster_runs() -> None:
    weights = boot_weights(IDS, 100, 7, 1)
    info = info_for("edit_f1")
    table_a, table_b = table_for("edit_f1", INPUTS), table_for("edit_f1", ALWAYS)
    est = oriented_paired_estimate(table_a, table_b, info, IDS, IDS, weights, 0.95, "example_id")
    by_developer = oriented_paired_estimate(table_a, table_b, info, IDS, LABELS, W, 0.95,
                                            "developer_id")
    assert len(est.replicates) == 100 and np.isfinite(est.replicates).all()
    assert est.estimate == pytest.approx(by_developer.estimate)  # the cluster does not move it


def test_unavailable_in_one_arm() -> None:
    # Arm B never proposes an edit, so all its durability rows are "no predicted blocks".
    info_dur = info_for("durability")
    dur_a, dur_b_unavailable = table_for("durability", INPUTS), table_for("durability", NEVER)
    assert (dur_b_unavailable["status"] == "unavailable").all()
    est = oriented_paired_estimate(dur_a, dur_b_unavailable, info_dur, IDS, LABELS, W, 0.95,
                                   "developer_id")
    assert est.estimate is None and interval_status(est, 0.01)[0] == "unavailable"
    assert interval_status(est, 0.01) == ("unavailable", "point estimate undefined")
    assert est.lo is None and est.hi is None


def test_interval_status_reasons() -> None:
    # Built as percentile_interval builds them: u = 1 - B_def / B.
    def with_undefined(n_undefined: int) -> Estimate:
        values = np.concatenate([np.full(n_undefined, np.nan), np.ones(200 - n_undefined)])
        return Estimate(0.1, 0.0, 0.2, percentile_interval(values, 0.95)[2], values)

    # u = 2/200 = u_max is ok (u <= u_max), although 1 - 198/200 rounds to just above 0.01.
    assert interval_status(with_undefined(2), 0.01) == ("ok", None)
    assert interval_status(with_undefined(4), 0.01) == (
        "unavailable", "undefined replicate share 0.02 above 0.01")


def test_point_flip() -> None:
    assert point_flip(0.1, -0.2) is True
    assert point_flip(-0.1, -0.2) is False
    assert point_flip(0.0, -0.2) is None and point_flip(0.1, None) is None


def test_classify_flip_table() -> None:
    assert classify_flip(True, True, 0.1, -0.2) == "confirmed flip"
    assert classify_flip(True, True, 0.1, 0.2) == "agreement"
    assert classify_flip(True, False, 0.1, -0.2) == "resolved under c only"
    assert classify_flip(False, True, 0.1, -0.2) == "resolved under n only"
    assert classify_flip(False, False, None, -0.2) == "neither resolved"


def test_flip_support() -> None:
    assert flip_support(np.array([1, 1, -1, np.nan]), np.array([-1, 1, -1, 1])) == pytest.approx(1 / 3)
    assert flip_support(np.array([np.nan, 1.0]), np.array([1.0, np.nan])) is None


def assert_censoring_matches(key: str, params: dict) -> None:
    """A row is censored exactly when its follow-up is below min_follow_up(key, params)."""
    follow_up = {item.example_id: len(item.futures) for item in INPUTS}  # = available_follow_up (ranking_flips.md, section 4)
    table = evidence_table(METRICS[key], INPUTS, params)
    rows = table[table["status"].isin(["ok", "censored"])]
    short = rows["example_id"].map(follow_up) < min_follow_up(key, params)
    assert ((rows["status"] == "censored") == short).all(), key


def test_min_follow_up_matches_evidence_censoring() -> None:
    for key, definition in METRICS.items():
        assert_censoring_matches(key, resolve_params(definition, {}))


# At the defaults, exact_match (h = 1) censors nothing, and W + k - 1 equals W + 1 (k = 2).
# These overrides make each parametric rule censor some rows and keep others.
OFF_DEFAULT = {
    "exact_match": {"h": 2}, "stable_f1": {"k": 3}, "future_at_w": {"W": 2, "k": 3},
    "lead": {"W": 1, "k": 3}, "lead_lines": {"W": 1, "k": 3}, "durability": {"H": 2},
    "rollback_at_h": {"H": 2}, "exact_within": {"H": 2}, "line_burden": {"H": 2},
}


def test_min_follow_up_matches_evidence_censoring_off_defaults() -> None:
    for key, overrides in OFF_DEFAULT.items():
        params = resolve_params(METRICS[key], overrides)
        statuses = set(evidence_table(METRICS[key], INPUTS, params)["status"])
        assert {"ok", "censored"} <= statuses, key  # the check below is not vacuous
        assert_censoring_matches(key, params)


def test_common_support_ids() -> None:
    examples = examples_for("run", "scoring", "condition")
    k3 = resolve_params(METRICS["stable_f1"], {"k": 3})
    assert common_support_ids(examples, "stable_f1", k3) == sorted(
        item.example_id for item in INPUTS if len(item.futures) >= 3)
    assert common_support_ids(examples, "edit_f1", {}) == IDS


def test_population_driven() -> None:
    assert population_driven(0.1, -0.05, -0.2) is True
    assert population_driven(0.1, 0.05, -0.2) is False
    assert population_driven(0.1, 0.0, -0.2) is False  # a zero restricted difference has no sign
    assert population_driven(0.1, -0.05, 0.2) is False  # no point flip
    assert population_driven(None, -0.05, -0.2) is None
    assert population_driven(0.0, -0.05, -0.2) is None  # point flip undefined


def test_nan_difference_is_undefined_like_none() -> None:
    """A NaN difference, as a table turns None into, is undefined, never "no flip"."""
    nan = float("nan")
    assert point_flip(nan, -0.2) is None and point_flip(0.1, np.float64("nan")) is None
    assert classify_flip(False, False, nan, -0.2) == "neither resolved"
    assert classify_flip(True, False, 0.1, nan) == "resolved under c only"
    with pytest.raises(AssertionError):  # resolved differences must have a direction, as with None
        classify_flip(True, True, nan, -0.2)
    assert population_driven(nan, -0.05, -0.2) is None
    assert population_driven(0.1, nan, -0.2) is None
    assert population_driven(0.1, -0.05, nan) is None


def test_mde_row_and_projection() -> None:
    row = mde_row(0.01, 0.05, 0.8, 10)
    assert row == {"mde_nominal": pytest.approx(mde(0.01, 0.05, 0.8)),
                   "mde_bonferroni": pytest.approx(mde(0.01, 0.005, 0.8))}
    assert mde_row(None, 0.05, 0.8, 10) == {"mde_nominal": None, "mde_bonferroni": None}
    p = projected_mde(0.02, 100, [100, 400], 0.05, 0.8)
    assert list(p.columns) == ["n_clusters", "se", "mde"]
    assert p.loc[p.n_clusters == 400, "se"].item() == pytest.approx(0.01)
    assert p.loc[p.n_clusters == 400, "mde"].item() == pytest.approx(mde(0.01, 0.05, 0.8))


def test_replicate_se() -> None:
    assert replicate_se(np.array([1.0, 3.0, np.nan])) == pytest.approx(np.sqrt(2.0))
    assert replicate_se(np.array([1.0, np.nan])) is None

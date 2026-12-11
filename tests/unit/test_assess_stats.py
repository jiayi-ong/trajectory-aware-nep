"""Tests for nep_assess.stats: the fast bootstrap and the inference helpers."""

import numpy as np
import pytest

from metric_fixtures import make_input
from nep_assess.stats.bootstrap import (
    cluster_components, percentile_interval, ratio_replicates, rowwise_replicates,
    weight_matrix, weights_from_resamples,
)
from nep_assess.stats.inference import (
    bootstrap_p, holm, jackknife_ratio, mde, power_normal, sign_verdict, wilson_interval,
)
from nep_eval.analysis.bootstrap import cluster_bootstrap, draw_resamples
from nep_eval.analysis.specs import MetricSpec
from nep_eval.metrics.registry import METRICS, evidence_table, resolve_params


def edit_table():
    """Edit F1 evidence for 6 developers with different skill."""
    inputs = []
    traces = [("GL", ["G"]), ("G", ["G"]), ("L", ["G"]), ("GR", ["GR"]), ("", ["L"]), ("W", [""])]
    for d, (pred, trace) in enumerate(traces):
        for e in range(d % 3 + 1):
            inputs.append(make_input(pred, trace, f"e{d}-{e}", f"dev{d}"))
    definition = METRICS["edit_f1"]
    params = resolve_params(definition, {})
    return evidence_table(definition, inputs, params), definition, params


def test_fast_bootstrap_reproduces_the_slow_cluster_bootstrap_exactly() -> None:
    """Same draws, same interval bounds as nep_eval's row-rebuilding bootstrap."""
    table, definition, params = edit_table()
    resamples = draw_resamples(list(table["developer_id"]), 400, seed=3)
    spec = MetricSpec("edit", lambda t: definition.pool(t, params), "valid")
    slow = cluster_bootstrap(table, "developer_id", spec, resamples, 0.95, 1.0)["edit_f1"]
    components = cluster_components(table, definition.pool, params, "edit_f1")
    weights = weights_from_resamples(resamples, list(components["cluster"]))
    fast = ratio_replicates(components["numerator"].to_numpy(),
                            components["denominator"].to_numpy(), weights)
    lo, hi, _ = percentile_interval(fast, 0.95)
    assert (lo, hi) == pytest.approx((slow.lower, slow.upper), abs=1e-12)


def test_rowwise_replicates_agree_with_the_fast_path_on_a_ratio() -> None:
    """The general path gives the same replicate values for a ratio output."""
    table, definition, params = edit_table()
    components = cluster_components(table, definition.pool, params, "edit_f1")
    weights = weight_matrix(len(components), 50, np.random.default_rng(0))
    fast = ratio_replicates(components["numerator"].to_numpy(),
                            components["denominator"].to_numpy(), weights)
    slow = rowwise_replicates(table, definition.pool, params, "edit_f1",
                              list(components["cluster"]), weights)
    assert np.allclose(fast, slow, equal_nan=True)


def test_components_refuse_outputs_that_are_not_ratios() -> None:
    """Survival is a product over event times, so its cluster parts do not add up."""
    table, definition, params = edit_table()
    with pytest.raises(AssertionError):
        cluster_components(table, definition.pool, params, "survival")


def test_weight_matrix_draws_as_many_clusters_as_there_are() -> None:
    """Each replicate draws n clusters with replacement."""
    weights = weight_matrix(7, 20, np.random.default_rng(1))
    assert weights.shape == (20, 7) and (weights.sum(axis=1) == 7).all()


@pytest.mark.parametrize(
    ("expected", "lo", "hi", "verdict"),
    [("+", 0.1, 0.3, "pass"), ("+", -0.3, -0.1, "fail"), ("+", -0.1, 0.2, "warn"),
     ("-", -0.3, -0.1, "pass"), ("0", -0.01, 0.02, "pass"), ("0", 0.05, 0.2, "fail"),
     ("0", -0.01, 0.2, "warn"), ("?", 0.1, 0.2, "info"), ("+", None, None, "warn")],
)
def test_sign_verdicts(expected: str, lo: float, hi: float, verdict: str) -> None:
    """The declared verdict rules, with a 0.03 equivalence margin."""
    assert sign_verdict(expected, lo, hi, margin=0.03) == verdict


def test_holm_adjusts_in_step_down_order() -> None:
    """Hand-computed: sorted 0.01, 0.03, 0.04 times 3, 2, 1, made monotone."""
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_wilson_interval_known_value() -> None:
    """5 of 10 at 95%: the standard textbook value."""
    assert wilson_interval(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)


def test_bootstrap_p_and_power_helpers() -> None:
    """A shifted bootstrap distribution, the 80% power MDE, and power at the MDE."""
    replicates = np.array([0.1, 0.2, -0.1, 0.3, np.nan])
    assert bootstrap_p(replicates) == pytest.approx(0.5)
    assert mde(1.0) == pytest.approx(1.959964 + 0.841621, abs=1e-5)
    assert power_normal(mde(0.5), 0.5) == pytest.approx(0.8, abs=1e-4)


def test_jackknife_leaves_one_cluster_out() -> None:
    """Leaving out cluster 0 gives (2 + 3) / (4 + 4)."""
    values = jackknife_ratio(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 4.0]))
    assert values == pytest.approx([5 / 8, 4 / 6, 3 / 6])

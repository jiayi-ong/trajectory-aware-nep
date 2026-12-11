"""The slide export must not hide distinct denominators or unavailable scores."""

import pandas as pd
import pytest

from nep_eval.analysis.tables import headline_metrics


def _scores() -> pd.DataFrame:
    metrics = ["em_h1", "edit_f1", "fir", "work_reduction", "stable_f1_h2"]
    numerators = [5, 6, 1, 4, None]
    denominators = [10, 12, 2, 8, None]
    return pd.DataFrame([
        {"condition_id": "model", "metric": metric,
         "estimate": numerator / denominator if denominator else None,
         "n_eligible": n, "numerator": numerator, "denominator": denominator,
         "status": "ok" if denominator else "unavailable",
         "reason": None if denominator else "no later state",
         "scheduled": 10, "valid": 8, "coverage": 0.8,
         "n_clusters": 4, "cluster_unit": "developer_id"}
        for metric, numerator, denominator, n in zip(
            metrics, numerators, denominators, [10, 8, 2, 6, 0], strict=True)
    ])


def test_headline_keeps_each_metric_population_and_unavailable_status() -> None:
    table = headline_metrics(_scores()).set_index("metric")
    assert table.loc["em_h1", "n_eligible"] == 10
    assert table.loc["fir", "n_eligible"] == 2
    assert table.loc["edit_f1", "denominator"] == 12
    assert table.loc["stable_f1_h2", "status"] == "unavailable"
    assert pd.isna(table.loc["stable_f1_h2", "estimate"])
    assert table.loc["fir", "direction"] == "lower"


def test_headline_refuses_missing_metric() -> None:
    with pytest.raises(ValueError, match="expected one stable_f1_h2 row"):
        headline_metrics(_scores().iloc[:-1])

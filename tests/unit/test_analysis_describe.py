"""Tests for the descriptive tables (design 6.7.5)."""

import math

import pandas as pd
import pytest

from analysis_fixtures import LANGUAGES, evidence_for, examples_for, scoring_config
from nep_eval.analysis.describe import (
    breakdown_table, kendall_tau_table, pooled_table, rank_table, status_table,
)
from nep_eval.metrics.registry import METRICS
from nep_eval.scoring.metadata import scoring_identity


@pytest.fixture
def setup():
    config = scoring_config()
    identity = scoring_identity(config)
    evidence = {"A": evidence_for(config, identity)}
    info = {m["name"]: {"key": m["key"], "version": m["version"], "params": m["params"],
                        "direction": METRICS[m["key"]].direction, "primary": METRICS[m["key"]].primary,
                        "unit": METRICS[m["key"]].unit, "population": METRICS[m["key"]].population}
            for m in identity["metrics"]}
    return evidence, info


def test_pooled_table_matches_pool(setup) -> None:
    evidence, info = setup
    table = pooled_table(evidence, info)
    assert list(table.columns) == ["label", "metric_name", "output", "primary", "value",
                                   "numerator", "denominator", "n_eligible", "reason"]
    expected = METRICS["edit_f1"].pool(evidence["A"]["edit_f1"], info["edit_f1"]["params"])
    for output, pooled in expected.items():
        row = table[(table["metric_name"] == "edit_f1") & (table["output"] == output)].iloc[0]
        assert row["value"] == pooled.value
        assert row["n_eligible"] == pooled.n_eligible
        assert row["primary"] == (output == info["edit_f1"]["primary"])
    assert table.groupby("metric_name")["primary"].sum().eq(1).all()


def test_status_table_counts(setup) -> None:
    evidence, _ = setup
    table = status_table(evidence)
    row = table[table["metric_name"] == "stable_f1_k3"].iloc[0]
    counts = evidence["A"]["stable_f1_k3"]["status"].value_counts()
    assert row["ok"] == counts.get("ok", 0) and row["censored"] == counts.get("censored", 0)
    assert row["ok"] + row["censored"] + row["unavailable"] == len(evidence["A"]["stable_f1_k3"])
    assert row["censored"] > 0                                      # short follow-ups exist in the fixture


def test_breakdown_cells_pool_their_rows(setup) -> None:
    evidence, info = setup
    examples = {"A": examples_for("r", "s", "c")}
    table = breakdown_table(examples, evidence, info, "language", [0, 1, 3, float("inf")])
    assert list(table.columns) == ["label", "by", "cell", "metric_name", "value", "n_eligible"]
    python_ids = {e for e in examples["A"]["example_id"] if LANGUAGES[e.split(":")[0]] == "python"}
    rows = evidence["A"]["edit_f1"]
    expected = METRICS["edit_f1"].pool(rows[rows["example_id"].isin(python_ids)], {})["edit_f1"]
    got = table[(table["cell"] == "python") & (table["metric_name"] == "edit_f1")].iloc[0]
    assert got["value"] == expected.value and got["n_eligible"] == expected.n_eligible
    assert set(table["cell"]) == {"python", "javascript"}

    binned = breakdown_table(examples, evidence, info, "work_bin", [0, 1, 3, float("inf")])
    assert set(binned["cell"]) <= {"[0.0, 1.0)", "[1.0, 3.0)", "[3.0, inf)"}
    # work_needed equals anchor_index in the fixture: anchors 1 and 2 fall in [1, 3).
    ids = {e for e in examples["A"]["example_id"] if int(e.split(":")[1]) in (1, 2)}
    expected = METRICS["edit_f1"].pool(rows[rows["example_id"].isin(ids)], {})["edit_f1"]
    got = binned[(binned["cell"] == "[1.0, 3.0)") & (binned["metric_name"] == "edit_f1")].iloc[0]
    assert got["value"] == expected.value


def _pooled(values: dict[str, dict[str, float | None]], metric: str) -> pd.DataFrame:
    rows = [{"label": label, "metric_name": metric, "output": metric, "primary": True, "value": v}
            for label, v in values.items()]
    return pd.DataFrame(rows)


def test_rank_table_orients_lower_is_better() -> None:
    info = {"fir": {"direction": "lower"}, "edit_f1": {"direction": "higher"},
            "dm": {"direction": "descriptive"}}
    pooled = pd.concat([
        _pooled({"a": 0.1, "b": 0.3, "c": None}, "fir"),
        _pooled({"a": 0.5, "b": 0.5, "c": 0.9}, "edit_f1"),
        _pooled({"a": 1.0, "b": 2.0, "c": 3.0}, "dm")])
    ranks = rank_table(pooled, info, ["fir", "edit_f1", "dm"])
    assert ranks.loc["a", "fir"] == 1 and ranks.loc["b", "fir"] == 2 and math.isnan(ranks.loc["c", "fir"])
    assert ranks.loc["c", "edit_f1"] == 1 and ranks.loc["a", "edit_f1"] == 2.5   # tie: average rank
    assert ranks["dm"].isna().all()                                              # design 6.7.7


def test_kendall_tau_table() -> None:
    ranks = pd.DataFrame({"m1": [1.0, 2.0, 3.0], "m2": [3.0, 2.0, 1.0], "m3": [1.0, None, None]},
                         index=["a", "b", "c"])
    tau = kendall_tau_table(ranks)
    assert tau.loc["m1", "m2"] == pytest.approx(-1.0)
    assert tau.loc["m1", "m1"] == pytest.approx(1.0)
    assert math.isnan(tau.loc["m1", "m3"])                                       # only 1 shared label

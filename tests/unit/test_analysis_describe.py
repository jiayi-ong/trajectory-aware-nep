"""Tests for the descriptive tables (design 6.7.5)."""

import math

import pandas as pd
import pytest

from analysis_fixtures import LANGUAGES, evidence_for, examples_for, scoring_config
from nep_eval.analysis.describe import (
    breakdown_table, kendall_tau_table, pooled_common_support, pooled_table, rank_table, status_table,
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


def test_pooled_common_support_hand_values() -> None:
    """Edit F1 pooled only on the examples where the novel metric is ok, per condition.

    Condition A: the novel metric is ok for e1 and e2, so the support is {e1, e2}.
    Edit F1 there = 2 * (1 + 0) / ((1 + 2) + (1 + 1)) = 2/5, from 2 rows. On all
    its valid rows (e1, e2, e3) it would be 2 * 2 / ((1 + 2 + 1) + (1 + 1 + 1)) = 4/7.
    Condition B: the novel metric is ok for e3 only, so edit F1 = 2 * 1 / (1 + 1) = 1.
    """
    edit = pd.DataFrame({"example_id": ["e1", "e2", "e3", "e4"],
                         "status": ["ok", "ok", "ok", "unavailable"],
                         "is_valid": [True, True, True, False],
                         "match_credit": [1.0, 0.0, 1.0, None],
                         "n_pred_blocks": [1, 2, 1, None],
                         "n_ref_blocks": [1, 1, 1, None]})
    novel_a = pd.DataFrame({"example_id": ["e1", "e2", "e3", "e4"],
                            "status": ["ok", "ok", "censored", "unavailable"]})
    novel_b = pd.DataFrame({"example_id": ["e1", "e2", "e3", "e4"],
                            "status": ["censored", "censored", "ok", "unavailable"]})
    evidence = {"A": {"stable_f1_k3": novel_a, "edit_f1": edit},
                "B": {"stable_f1_k3": novel_b, "edit_f1": edit}}
    info = {"edit_f1": {"key": "edit_f1", "params": {}, "primary": "edit_f1"}}
    table = pooled_common_support(evidence, info, ["stable_f1_k3"], ["edit_f1"]).set_index("label")
    assert table.loc["A", "n_support"] == 2 and table.loc["A", "n_eligible"] == 2
    assert (table.loc["A", "numerator"], table.loc["A", "denominator"]) == (2.0, 5.0)
    assert table.loc["A", "value"] == pytest.approx(2 / 5)
    assert table.loc["B", "n_support"] == 1 and table.loc["B", "value"] == pytest.approx(1.0)
    assert table["reason"].isna().all()


def test_pooled_common_support_columns_and_unavailable_value() -> None:
    """The table keeps its columns, and an undefined value stays NaN with its reason, never 0.

    The novel metric is ok only for e1, where edit F1 has no predicted and no
    reference blocks, so 2 * 0 / (0 + 0) is undefined. On all its rows edit F1
    would be 2 * 1 / (1 + 1) = 1, so the support alone makes it unavailable.
    """
    edit = pd.DataFrame({"example_id": ["e1", "e2"], "status": ["ok", "ok"], "is_valid": [True, True],
                         "match_credit": [0.0, 1.0], "n_pred_blocks": [0, 1], "n_ref_blocks": [0, 1]})
    novel = pd.DataFrame({"example_id": ["e1", "e2"], "status": ["ok", "censored"]})
    info = {"edit_f1": {"key": "edit_f1", "params": {}, "primary": "edit_f1"}}
    table = pooled_common_support({"A": {"stable_f1_k3": novel, "edit_f1": edit}}, info,
                                  ["stable_f1_k3"], ["edit_f1"])
    assert list(table.columns) == ["label", "novel", "conventional", "n_support", "value", "numerator",
                                   "denominator", "n_eligible", "reason"]
    row = table.iloc[0]
    assert (row["n_support"], row["n_eligible"], row["denominator"]) == (1, 1, 0.0)
    assert math.isnan(row["value"])
    assert isinstance(row["reason"], str) and row["reason"]

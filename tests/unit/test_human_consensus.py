"""Tests for nep_traj_analysis.human.consensus and human.agreement: the rules and the agreement measures."""
import math

import pandas as pd
import pytest

from nep_traj_analysis.human.agreement import cohen_kappa, pairwise_agreement, share_interval
from nep_traj_analysis.human.consensus import ConsensusRule, apply_rules, consensus, final_labels

ALL_CONFIDENCE = ["high", "medium", "low", "unknown"]
HUMANS = ConsensusRule("majority", 1, True, False, ALL_CONFIDENCE)


def rule(**changes: object) -> ConsensusRule:
    return ConsensusRule(**{**HUMANS.__dict__, **changes})


@pytest.mark.parametrize("votes, the_rule, expected", [
    (["yes"], HUMANS, ("yes", "agreed")),
    (["yes", "yes", "no"], HUMANS, ("yes", "agreed")),
    (["yes", "no"], HUMANS, ("", "disputed")),                                  # a tie is no majority
    (["yes", "no", "unclear"], HUMANS, ("", "disputed")),
    (["unclear", "unclear", "yes"], HUMANS, ("unclear", "agreed")),
    (["unclear", "unclear", "yes"], rule(unclear_is_vote=False), ("yes", "agreed")),
    (["unclear", "unclear"], rule(unclear_is_vote=False), ("unclear", "agreed")),  # all abstain
    (["yes", "yes", "no"], rule(method="unanimous"), ("", "disputed")),
    (["no", "no"], rule(method="unanimous"), ("no", "agreed")),
    (["yes"], rule(min_votes=2), ("", "too few votes")),
    (["unclear", "yes"], rule(min_votes=2, unclear_is_vote=False), ("yes", "agreed")),  # abstentions count as answers
    ([], HUMANS, ("", "too few votes")),
])
def test_consensus(votes: list[str], the_rule: ConsensusRule, expected: tuple[str, str]) -> None:
    assert consensus(votes, the_rule) == expected


def test_rule_refuses_bad_values() -> None:
    with pytest.raises(ValueError):
        rule(method="plurality")
    with pytest.raises(ValueError):
        rule(min_votes=0)


FIELDS = ["intent_change", "file_identity", "confidence"]
ANSWERS = pd.DataFrame([
    ["L1", "H01", "yes", "same_file", "high"], ["L2", "H01", "yes", "same_file", "low"],
    ["L1", "H02", "no", "same_file", "high"], ["L2", "H02", "yes", "different_file", "high"],
], columns=["labeller", "item_id", *FIELDS])
MODEL = pd.DataFrame([["H01", "no", "same_file", "high"], ["H02", "no", "same_file", "medium"],
                      ["H03", "unclear", "same_file", "low"]], columns=["item_id", *FIELDS])


def test_apply_rules_scores_the_model_against_the_humans() -> None:
    table = apply_rules(ANSWERS, MODEL, FIELDS, HUMANS)
    intent = table[table["field"] == "intent_change"].set_index("item_id")
    assert intent.loc["H01", ["answers", "votes", "consensus", "status", "model", "vs_model"]].tolist() == \
        [2, "yes 2", "yes", "agreed", "no", "differs"]
    assert intent.loc["H02", ["consensus", "status", "vs_model"]].tolist() == ["", "disputed", "no consensus"]
    assert intent.loc["H03", ["answers", "status"]].tolist() == [0, "too few votes"]   # nobody answered it
    assert set(table["field"]) == {"intent_change", "file_identity"}                   # confidence is not voted


def test_apply_rules_with_the_model_voting_and_a_confidence_filter() -> None:
    table = apply_rules(ANSWERS, MODEL, FIELDS, rule(model_votes=True))
    intent = table[table["field"] == "intent_change"].set_index("item_id")
    assert intent.loc["H02", ["votes", "consensus", "vs_model"]].tolist() == ["no 2, yes 1", "no", "agrees"]
    sure = apply_rules(ANSWERS, MODEL, FIELDS, rule(counted_confidence=["high"]))
    h01 = sure[(sure["field"] == "intent_change") & (sure["item_id"] == "H01")].iloc[0]
    assert (h01["answers"], h01["votes"]) == (2, "yes 1")  # L2's low-confidence answer does not count


def test_final_labels_take_the_consensus_where_people_agree() -> None:
    key = pd.DataFrame({"item_id": ["H01", "H02", "H03"], "window_id": ["w0", "w0", "w1"], "t": [2, 3, 1]})
    steps = pd.DataFrame({"window_id": ["w0", "w0", "w0", "w1"], "t": [1, 2, 3, 1],
                          "intent_change": ["unclear", "no", "no", "unclear"],
                          "file_identity": ["same_file"] * 4})
    final = final_labels(steps, apply_rules(ANSWERS, MODEL, FIELDS, HUMANS), key)
    assert final["intent_change"].tolist() == ["unclear", "yes", "unclear", "unclear"]
    assert final["intent_change_source"].tolist() == ["model", "human", "humans disputed", "model"]
    assert final["file_identity_source"].tolist() == ["model", "human", "humans disputed", "model"]
    assert list(final.columns) == ["window_id", "t", "intent_change", "intent_change_source", "file_identity",
                                   "file_identity_source"]


def test_cohen_kappa() -> None:
    assert cohen_kappa(["yes", "no", "no"], ["yes", "no", "no"]) == 1.0
    # p_o = 3/4, p_e = 0.5 * 0.25 + 0.5 * 0.75 = 0.5, so kappa = 0.5.
    assert cohen_kappa(["yes", "yes", "no", "no"], ["yes", "no", "no", "no"]) == pytest.approx(0.5)
    assert math.isnan(cohen_kappa(["no", "no"], ["no", "no"]))


def test_pairwise_agreement() -> None:
    table = pairwise_agreement(ANSWERS, ["intent_change", "file_identity"])
    assert table[["labeller_a", "labeller_b", "field", "items", "agreement"]].values.tolist() == [
        ["L1", "L2", "intent_change", 2, 0.5], ["L1", "L2", "file_identity", 2, 0.5]]


def test_share_interval_weights_and_resamples_windows() -> None:
    frame = pd.DataFrame({"window_id": ["a", "b", "c", "d"], "ok": [True, True, False, True],
                          "weight": [1.0, 1.0, 3.0, 1.0]})
    plain = share_interval(frame, "ok", None, "window_id", 200, seed=1)
    assert plain["share"] == 0.75 and 0 <= plain["low"] <= plain["share"] <= plain["high"] <= 1
    assert share_interval(frame, "ok", "weight", "window_id", 200, seed=1)["share"] == 0.5
    same = frame.assign(ok=True)
    assert share_interval(same, "ok", None, "window_id", 50, seed=1) == {"items": 4, "share": 1.0, "low": 1.0,
                                                                          "high": 1.0}

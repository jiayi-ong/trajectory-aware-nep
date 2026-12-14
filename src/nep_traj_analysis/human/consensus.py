"""Consensus rules: from raw human answers to one label per item and field (human labelling design, section 5).

The raw answers are never changed. A rule is applied to them to get a consensus; another rule can be applied to the
same answers, and the review notebook shows rule sets side by side. The model's label is scored against the consensus
and, only if the rule says so, joins the vote.

Votes are counted per item and per label field, independently: a consensus combination of fields may be one that no
single labeller gave. The confidence field is not voted on: it qualifies which answers count (counted_confidence).
"""
from collections import Counter
from dataclasses import dataclass

import pandas as pd

METHODS = ("majority", "unanimous")
ABSTENTION = "unclear"
CONFIDENCE = "confidence"
AGREED, DISPUTED, TOO_FEW = "agreed", "disputed", "too few votes"


@dataclass(frozen=True)
class ConsensusRule:
    """How answers are combined into a consensus.

    Attributes:
        method: "majority": one label holds more than half of the counted votes; "unanimous": every counted vote
            holds the same label. Otherwise the item is disputed.
        min_votes: The fewest answers an item needs, abstentions included; with fewer, its status is "too few votes".
        unclear_is_vote: True: "unclear" is a label like any other. False: an "unclear" answer abstains, so the other
            answers decide; if every answer abstains, the consensus is "unclear".
        model_votes: True: the first run's label joins the vote as one more answer. The comparison with the model is
            then no longer independent of it.
        counted_confidence: Only answers whose confidence is listed count (the model's too, when it votes). Ignored
            when the sheet has no confidence field.
    """

    method: str
    min_votes: int
    unclear_is_vote: bool
    model_votes: bool
    counted_confidence: list[str]

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method: one of {METHODS}, got {self.method!r}")
        if self.min_votes < 1:
            raise ValueError(f"min_votes: at least 1, got {self.min_votes}")


def consensus(votes: list[str], rule: ConsensusRule) -> tuple[str, str]:
    """The consensus of one item's answers in one field.

    Args:
        votes: The counted answers.
        rule: The rule.

    Returns:
        The consensus label ("" without one) and the status: "agreed", "disputed" or "too few votes".
    """
    if len(votes) < rule.min_votes:
        return "", TOO_FEW
    counted = votes if rule.unclear_is_vote else [v for v in votes if v != ABSTENTION]
    if not counted:
        return ABSTENTION, AGREED  # every answer abstained
    label, n = Counter(counted).most_common(1)[0]
    enough = 2 * n > len(counted) if rule.method == "majority" else n == len(counted)
    return (label, AGREED) if enough else ("", DISPUTED)


def apply_rules(answers: pd.DataFrame, model: pd.DataFrame, fields: list[str], rule: ConsensusRule) -> pd.DataFrame:
    """Applies a rule to every item and label field.

    Args:
        answers: The complete answers from responses.read_responses.
        model: One row per item of the sheet: item_id and the first run's label in each field.
        fields: The sheet's field names.
        rule: The rule.

    Returns:
        One row per item and label field, in the order of `model`: item_id, field, answers (complete human answers),
        votes (the counted votes, as "label count" pairs), consensus, status, model (the first run's label) and
        vs_model: "agrees", "differs", or "no consensus" when the status is not "agreed".
    """
    label_fields = [f for f in fields if f != CONFIDENCE]
    rows = []
    for item in model.to_dict("records"):
        part = answers[answers["item_id"] == item["item_id"]]
        counted = part[part[CONFIDENCE].isin(rule.counted_confidence)] if CONFIDENCE in fields else part
        model_counts = rule.model_votes and (CONFIDENCE not in fields or item[CONFIDENCE] in rule.counted_confidence)
        for field in label_fields:
            votes = counted[field].tolist() + ([item[field]] if model_counts else [])
            label, status = consensus(votes, rule)
            vs_model = "no consensus" if status != AGREED else ("agrees" if label == item[field] else "differs")
            rows.append({"item_id": item["item_id"], "field": field, "answers": len(part),
                         "votes": ", ".join(f"{k} {n}" for k, n in sorted(Counter(votes).items())),
                         "consensus": label, "status": status, "model": item[field], "vs_model": vs_model})
    return pd.DataFrame(rows)


def final_labels(steps: pd.DataFrame, table: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """The labels of every labelled step of the first run, after the human answers.

    Per step and label field:
    - "human": the step is an item and its consensus is agreed; the label is the consensus;
    - "humans disputed": the humans disagree; the label is "unclear", since people could not settle it either;
    - "model": the step is not an item, or has too few votes; the label is the model's.

    Args:
        steps: The first run's labelled steps: window_id, t and the label fields.
        table: apply_rules output.
        key: The sheet's key: item_id, window_id, t.

    Returns:
        `steps` with each label field replaced by its final label, and a <field>_source column after it.
    """
    out = steps.copy()
    located = table.merge(key[["item_id", "window_id", "t"]], on="item_id", validate="many_to_one")
    for field, part in located.groupby("field", sort=False):
        part = part.set_index(["window_id", "t"])
        index = pd.MultiIndex.from_frame(out[["window_id", "t"]])
        status = part["status"].reindex(index).to_numpy()
        agreed = part["consensus"].reindex(index).to_numpy()
        source = ["human" if s == AGREED else "humans disputed" if s == DISPUTED else "model" for s in status]
        out[field] = [a if s == "human" else ABSTENTION if s == "humans disputed" else m
                      for a, s, m in zip(agreed, source, out[field])]
        out.insert(out.columns.get_loc(field) + 1, f"{field}_source", source)
    return out

"""Reconciliation rules: from every labeller's labels to one final label per step.

A rule is a function (people's votes, LLM votes, config) -> (label, outcome). To add one, write the function and add
it to RECONCILE_RULES; the batch config then names it in `reconcile.rule`.

Votes are counted per field. `cut` is voted on directly, because it is the label that data engineering trains on, and
its outcome decides whether a step is good. "unclear" is a vote like any other: it says that the code does not settle
the step. A skip is not a vote.
"""
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

HUMAN, LLM = "human", "llm"          # the kinds of labeller
LABELLED, SKIPPED = "labelled", "skipped"
CUT = "cut"
DECIDED = ("yes", "no")              # the cuts that data engineering can train on
UNSETTLED = "unclear"                # the label of a contested step
PEOPLE, WITH_LLM, CONTESTED, TOO_FEW = "settled by people", "settled with the LLM", "contested", "too few votes"
OUTCOMES = [PEOPLE, WITH_LLM, CONTESTED, TOO_FEW]
STEP_COLUMNS = ["item_id", "window_id", "t", "stream_id", "pos", "source_key", "target_key", "stratum",
                "inclusion_prob", "prompt_sha"]


@dataclass(frozen=True)
class ReconcileConfig:
    """The `reconcile` section of a batch config.

    Attributes:
        rule: A name in RECONCILE_RULES.
        min_human_votes: The fewest people who must have labelled a step; with fewer, it gets no label.
        min_agreement: The smallest share of the votes that settles a label. Above 0.5, so that two labels can never
            both reach it.
        min_alpha: The batch is accepted if Krippendorff's alpha between people on `cut` is at least this.
        target_labels: The number of good labels the batch aims for. It is reported, not enforced.
    """

    rule: str
    min_human_votes: int
    min_agreement: float
    min_alpha: float
    target_labels: int


def human_majority(people: list[str], llm: list[str], config: ReconcileConfig) -> tuple[str, str]:
    """People decide. The LLM's vote joins only when people alone do not settle the step.

    Args:
        people: The labels of the people who labelled the step.
        llm: The labels of the LLM runs that labelled it.
        config: Holds min_human_votes and min_agreement.

    Returns:
        The label and the outcome: "" with TOO_FEW, "unclear" with CONTESTED.
    """
    if len(people) < config.min_human_votes:
        return "", TOO_FEW
    for votes, outcome in ((people, PEOPLE), (people + llm, WITH_LLM)):
        label, count = Counter(votes).most_common(1)[0]
        if count / len(votes) >= config.min_agreement:
            return label, outcome
    return UNSETTLED, CONTESTED


RECONCILE_RULES: dict[str, Callable[[list[str], list[str], ReconcileConfig], tuple[str, str]]] = {
    "human_majority": human_majority,
}


def _tally(votes: list[str]) -> str:
    """Votes as text, such as "no 1, yes 2"."""
    return ", ".join(f"{label} {count}" for label, count in sorted(Counter(votes).items()))


def reconcile(labels: pd.DataFrame, fields: list[str], config: ReconcileConfig) -> pd.DataFrame:
    """Applies the config's rule to every step.

    Args:
        labels: One row per labeller and assigned step, with STEP_COLUMNS, labeller, kind (HUMAN or LLM), status and
            the fields. Only rows whose status is LABELLED vote.
        fields: The fields to reconcile, `cut` among them.
        config: The batch config's `reconcile` section.

    Returns:
        One row per step, in item order: STEP_COLUMNS, the final label of each field, the outcome of `cut`, good
        (the cut is settled as yes or no), the votes of people and of the LLM on `cut`, and how many people skipped
        the step.
    """
    rule = RECONCILE_RULES[config.rule]
    rows = []
    for _, step in labels.groupby("item_id", sort=True):
        voting = step[step["status"] == LABELLED]
        people, llm = voting[voting["kind"] == HUMAN], voting[voting["kind"] == LLM]
        settled = {field: rule(people[field].tolist(), llm[field].tolist(), config) for field in fields}
        cut, outcome = settled[CUT]
        rows.append({**step.iloc[0][STEP_COLUMNS].to_dict(), **{field: label for field, (label, _) in settled.items()},
                     "outcome": outcome, "good": outcome in (PEOPLE, WITH_LLM) and cut in DECIDED,
                     "people_votes": _tally(people[CUT].tolist()), "llm_votes": _tally(llm[CUT].tolist()),
                     "people_skipped": int(((step["kind"] == HUMAN) & (step["status"] == SKIPPED)).sum())})
    return pd.DataFrame(rows)

"""Structural check of a trajectory_v3 answer, and its labels as one row per step.

The API enforces the schema while the model writes, and nep_traj_analysis.request.call_model checks it again
locally. The check here makes sure the answer has exactly one entry per step of the window, in order: an answer
that fails it is recorded as invalid_output and not used. The prompt's other rules are measured, not enforced:
each label row lists the rules it breaks.

The `cut` column applies the research owner's decision on what a segment is (one objective): a step is a cut when
it starts a new objective or moves to a different file, with "unclear" where neither settles it:
- "yes" when intent_change is "yes" or file_identity is "different_file";
- "no" when intent_change is "no" and file_identity is "same_file";
- "unclear" otherwise.
An "unclear" cut leaves the join of two segments unresolved; it is never read as "no".
"""
import pandas as pd

TABLES = ("labels",)
LABEL_COLUMNS = ["run_id", "window_id", "t", "stream_id", "pos", "source_key", "target_key", "is_context", "cut",
                 "intent_change", "file_identity", "edit_kind", "confidence", "rule_breaks", "rationale",
                 "previous_goal", "step_goal", "uncertainty", "prompt_sha"]
EXCLUDED_KINDS = ("presentation_only", "anonymization_only", "no_text_change")


def cut_label(intent_change: str, file_identity: str) -> str:
    """Whether a step ends one segment and starts the next: "yes", "no" or "unclear" (see the module docstring)."""
    if intent_change == "yes" or file_identity == "different_file":
        return "yes"
    if intent_change == "no" and file_identity == "same_file":
        return "no"
    return "unclear"


def rule_breaks(transition: dict) -> list[str]:
    """The prompt's rules one answered step breaks; they are recorded, not enforced.

    - excluded_not_no: an excluded edit kind (presentation, anonymization or no change) whose intent_change is not "no";
    - unclear_without_uncertainty: intent_change "unclear" with an empty uncertainty;
    - unclear_with_confidence: intent_change "unclear" with confidence "high" or "medium".
    """
    breaks = []
    if transition["edit_kind"] in EXCLUDED_KINDS and transition["intent_change"] != "no":
        breaks.append("excluded_not_no")
    if transition["intent_change"] == "unclear" and not transition["uncertainty"].strip():
        breaks.append("unclear_without_uncertainty")
    if transition["intent_change"] == "unclear" and transition["confidence"] in ("high", "medium"):
        breaks.append("unclear_with_confidence")
    return breaks


def check_answer(answer: dict, n_steps: int) -> list[str]:
    """Lists the reasons an answer cannot be used; an empty list means it can.

    Args:
        answer: A schema-valid answer.
        n_steps: The number of steps in the window.

    Returns:
        The reasons, in plain words: the step IDs must be exactly T1 .. T<n_steps>, in order.
    """
    step_ids = [t["step_id"] for t in answer["transitions"]]
    expected = [f"T{i}" for i in range(1, n_steps + 1)]
    return [] if step_ids == expected else [f"steps are {step_ids}, expected T1 to T{n_steps} in order"]


def flatten_answer(answer: dict, window_steps: pd.DataFrame, base: dict) -> dict[str, pd.DataFrame]:
    """Turns a checked answer into one label row per step.

    Args:
        answer: An answer that passed `check_answer`.
        window_steps: The window's rows of steps.csv, in order of `t` (1 .. n).
        base: Columns repeated on every row: `run_id`, `window_id` and `prompt_sha`.

    Returns:
        {"labels": LABEL_COLUMNS}. `rule_breaks` joins the names from `rule_breaks` with ";".
    """
    rows = []
    for step, transition in zip(window_steps.to_dict("records"), answer["transitions"]):
        rows.append({
            **base, **{c: step[c] for c in ["t", "stream_id", "pos", "source_key", "target_key", "is_context"]},
            "cut": cut_label(transition["intent_change"], transition["file_identity"]),
            **{c: transition[c] for c in ["intent_change", "file_identity", "edit_kind", "confidence", "rationale",
                                          "previous_goal", "step_goal", "uncertainty"]},
            "rule_breaks": ";".join(rule_breaks(transition))})
    return {"labels": pd.DataFrame(rows, columns=LABEL_COLUMNS)}

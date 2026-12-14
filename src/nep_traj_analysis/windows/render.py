"""Renders one window of a clean stream as the user message of the window prompts (trajectory_v2 and v3).

The message holds the first state in full, then each step as a unified diff, with a facts line where the records
say a step holds an AI insertion or anonymization differences. It never holds times, gaps, developer IDs or any
flag computed for data engineering (merge-created, dissimilar, A-B-A, pauses, stitches, capture), so that the
labels stay independent of the features a change-point detector may use (design decision 7).
"""
import string
from dataclasses import dataclass

from nep_eval.diffs import unified_diff_text
from nep_eval.parsing import fence_for, frame
from nep_traj_analysis.prompts import PromptSpec


@dataclass(frozen=True)
class StepView:
    """What the prompt shows about one step besides its diff.

    Attributes:
        step_label: One of the four labels of nep_data.clean_streams (D8).
        flip_pairs: Changed line pairs that differ only by anonymization (D9).
        redaction_class: The step's redaction class; "flip only" when every changed line is such a pair.
    """

    step_label: str
    flip_pairs: int
    redaction_class: str


def step_facts(i: int, step: StepView) -> list[str]:
    """The facts lines of step T<i>, or none.

    Args:
        i: The step's number in the window (1 for T1).
        step: The step's labels.

    Returns:
        Zero, one or two lines.
    """
    facts = []
    if step.step_label == "AI insertion seen":
        facts.append(f"Fact: this step applies an accepted AI completion; S{i} is the file right after it was accepted.")
    elif step.step_label == "AI insertion unseen":
        facts.append("Fact: this step also contains an accepted AI completion; the file right after it is not shown.")
    elif step.step_label == "possible AI insertion":
        facts.append(f"Fact: an accepted AI completion was requested at S{i - 1}; this step may contain it.")
    if step.flip_pairs:
        line = (f"Fact: {step.flip_pairs} changed line pair(s) differ only where one line has an anonymization tag "
                "and the other has a value in its place.")
        if step.redaction_class == "flip only":
            line += " Every changed line of this step is such a pair."
        facts.append(line)
    return facts


def render_window(spec: PromptSpec, texts: list[str], steps: list[StepView]) -> str:
    """Renders the user message for one window.

    Args:
        spec: The loaded window prompt.
        texts: The window's states S0 .. Sn, in order.
        steps: The window's steps T1 .. Tn, in order.

    Returns:
        The user message text.
    """
    assert len(texts) == len(steps) + 1 and steps, "a window has at least one step, and one more state than steps"
    diffs = [unified_diff_text(a, b) for a, b in zip(texts, texts[1:])]
    fence = fence_for([texts[0], *diffs])
    blocks = []
    for i, (diff, step) in enumerate(zip(diffs, steps), start=1):
        lines = [f"### T{i} (S{i - 1} -> S{i})", *step_facts(i, step)]
        lines.append(frame(diff, fence, "diff") if diff else "(no textual change)")
        blocks.append("\n".join(lines))
    return string.Template(spec.user_template).substitute(
        n_states=len(texts), n_steps=len(steps), first_state=frame(texts[0], fence),
        step_blocks="\n\n".join(blocks))

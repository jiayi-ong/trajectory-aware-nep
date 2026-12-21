"""Training example rows for arms A and B (spec sections 5.4 and 6.2).

Arm A learns y_1, the next state. Arm B learns the durable next state. Both
arms use the prompt that nep_eval inference renders, so training and scoring
see identical inputs. Budgets come from the scoring inference config.

Both arms use only anchors whose arm B label keeps at least one edit block
(training/decisions/2026-12-19-twenty-hour-design.md). Otherwise about half of
arm B's labels would be the unchanged file, and arm B would mostly learn to make
no edit.
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nep_eval.anchors import make_example_id, visible_steps
from nep_eval.config import InferenceConfig
from nep_eval.data import Trajectory
from nep_eval.diffs import extract_blocks
from nep_eval.parsing import parse_fenced_v1
from nep_eval.prompts import ContextOverflow, get_prompt
from nep_eval.retention import RETENTION_VERSION
from nep_train.labels import changed_spans, durable_label

# The only follow-up horizons that have a status column in anchors.parquet.
FOLLOW_UP_HORIZONS = (1, 2, 4, 8)


@dataclass(frozen=True)
class ExampleSettings:
    """Prompt and length budgets for building examples.

    Attributes:
        prompt: Prompt registry name.
        context_cap: Maximum visible steps, anchor included.
        max_input_tokens: Prompt token budget.
        max_new_tokens: Target token budget.
        label_window_k: Number of later states the durable label checks.
    """

    prompt: str
    context_cap: int
    max_input_tokens: int
    max_new_tokens: int
    label_window_k: int


def settings_from(inference: InferenceConfig, label_window_k: int) -> ExampleSettings:
    """Takes the budgets from the scoring inference config (spec section 5.4)."""
    return ExampleSettings(
        inference.prompt, inference.context_cap, inference.max_input_tokens,
        inference.max_new_tokens, label_window_k,
    )


def target_text(label: str, fence: str) -> str:
    """Returns the training target: the label, one newline, then the closing fence."""
    return label + "\n" + fence


def anchor_examples(
    trajectory: Trajectory,
    anchor_index: int,
    settings: ExampleSettings,
    count_tokens: Callable[[str], int],
    arms: tuple[str, ...],
) -> tuple[list[dict], str | None]:
    """Builds one row per arm for an anchor, or reports why it is excluded.

    Checks run in this order and the first failure names the reason:
    prompt_overflow, then target_too_long for any arm, then round_trip for any
    arm, then no_durable_edit if arm B is built and its label keeps no block. If
    one arm fails, the anchor gives no rows, so both arms train on the same
    anchors. A table of arm A alone has no arm B label, so no_durable_edit never
    applies to it. The test population is built that way, so it is not filtered
    by what happens after y_1.

    Args:
        trajectory: The trajectory of the anchor.
        anchor_index: Index a of the anchor step.
        settings: Prompt and length budgets.
        count_tokens: Token counter for a text.
        arms: Arms to build, "A" (label y_1) and/or "B" (durable label).

    Returns:
        (rows, None), or ([], reason).
    """
    a = anchor_index
    current = trajectory.content(a)
    try:
        rendered = get_prompt(settings.prompt).render(
            visible_steps(trajectory, a, settings.context_cap),
            trajectory.language, settings.max_input_tokens, count_tokens,
        )
    except ContextOverflow:
        return [], "prompt_overflow"

    next_state = trajectory.content(a + 1)
    labels: dict[str, tuple[str, int, int]] = {}  # arm -> (text, n_blocks, n_kept)
    for arm in arms:
        assert arm in ("A", "B"), f"unknown arm {arm!r}"
        if arm == "A":
            n_blocks = len(extract_blocks(current, next_state))
            labels[arm] = (next_state, n_blocks, n_blocks)
        else:
            k = settings.label_window_k
            assert a + k < len(trajectory.steps), "arm B needs k later steps"
            futures = [trajectory.content(a + j) for j in range(1, k + 1)]
            label = durable_label(current, futures, k)
            labels[arm] = (label.text, label.n_blocks, label.n_kept)

    targets = {arm: target_text(labels[arm][0], rendered.fence) for arm in arms}
    target_tokens = {arm: count_tokens(targets[arm]) for arm in arms}
    if any(n > settings.max_new_tokens for n in target_tokens.values()):
        return [], "target_too_long"
    for arm in arms:
        if parse_fenced_v1(targets[arm], rendered.fence).state != labels[arm][0]:
            return [], "round_trip"
    # Last, so its count reads as "of the anchors that fit". Keeping no block is the
    # same as a label equal to the unchanged file x.
    if "B" in labels and labels["B"][2] == 0:
        return [], "no_durable_edit"

    rows: list[dict] = []
    for arm in arms:
        text, n_blocks, n_kept = labels[arm]
        rows.append({
            "example_id": make_example_id(trajectory.trajectory_id, a),
            "trajectory_id": trajectory.trajectory_id,
            "developer_id": trajectory.developer_id,
            "split": trajectory.split,
            "arm": arm,
            "prompt_text": rendered.text,
            "target_text": targets[arm],
            "fence": rendered.fence,
            "label_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "prompt_tokens": count_tokens(rendered.text),
            "target_tokens": target_tokens[arm],
            "dropped_diffs": rendered.dropped_diffs,
            "n_blocks": n_blocks,
            "n_kept": n_kept,
            "label_equals_next": text == next_state,
            "label_equals_current": text == current,
            "changed_spans": [list(span) for span in changed_spans(current, text)],
            "retention_version": RETENTION_VERSION,
        })
    return rows, None


def build_example_table(
    trajectories: dict[str, Trajectory],
    anchors: pd.DataFrame,
    split: str,
    settings: ExampleSettings,
    count_tokens: Callable[[str], int],
    arms: tuple[str, ...],
    min_follow_up: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds the example rows and the exclusions for one split.

    An anchor is excluded as "follow_up" unless status_h{h} is "observed" for
    every h in (1, 2, 4, 8) with h <= min_follow_up. Rows are ordered by
    trajectory, then anchor, then arm.

    Args:
        trajectories: Trajectories by trajectory_id.
        anchors: Table with trajectory_id, dpos, split and status_h* columns.
        split: Split to build.
        settings: Prompt and length budgets.
        count_tokens: Token counter for a text.
        arms: Arms to build.
        min_follow_up: Required observed follow-up, in steps. It must be one of
            (1, 2, 4, 8), the only horizons with a status column.

    Returns:
        (rows, exclusions). Exclusions have example_id, trajectory_id,
        developer_id, split and reason.

    Raises:
        ValueError: If `min_follow_up` is not one of (1, 2, 4, 8), or arm B is built
            with `min_follow_up` below `label_window_k`.
    """
    if min_follow_up not in FOLLOW_UP_HORIZONS:
        # Any other value would silently check only the horizons below it: a looser rule than asked for.
        raise ValueError(
            f"min_follow_up must be one of {FOLLOW_UP_HORIZONS}, the horizons with a status column "
            f"in anchors.parquet; got {min_follow_up}")
    if "B" in arms and min_follow_up < settings.label_window_k:
        raise ValueError(
            f"arm B needs y_1..y_k observed: min_follow_up ({min_follow_up}) "
            f"is below label_window_k ({settings.label_window_k})")
    status_columns = [f"status_h{h}" for h in FOLLOW_UP_HORIZONS if h <= min_follow_up]
    selected = anchors[anchors["split"] == split].sort_values(["trajectory_id", "dpos"], kind="stable")
    rows: list[dict] = []
    exclusions: list[dict] = []
    for record in selected.to_dict("records"):
        trajectory = trajectories[record["trajectory_id"]]
        assert record["split"] == trajectory.split, "anchor and trajectory splits differ"
        a = int(record["dpos"])
        if all(record[c] == "observed" for c in status_columns):
            new_rows, reason = anchor_examples(trajectory, a, settings, count_tokens, arms)
        else:
            new_rows, reason = [], "follow_up"
        rows.extend(new_rows)
        if reason is not None:
            exclusions.append({
                "example_id": make_example_id(trajectory.trajectory_id, a),
                "trajectory_id": trajectory.trajectory_id,
                "developer_id": trajectory.developer_id,
                "split": trajectory.split,
                "reason": reason,
            })
    exclusion_columns = ["example_id", "trajectory_id", "developer_id", "split", "reason"]
    return pd.DataFrame(rows), pd.DataFrame(exclusions, columns=exclusion_columns)


def draw_ids(ids: list[str], n: int, seed: int) -> list[str]:
    """Draws n distinct ids reproducibly, returned sorted."""
    drawn = np.random.default_rng(seed).choice(sorted(ids), n, replace=False)
    return sorted(str(i) for i in drawn)

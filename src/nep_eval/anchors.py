"""Anchor scheduling and visible context (one anchor per step except the last)."""
import json
from dataclasses import dataclass
from pathlib import Path

from nep_eval.data import Step, Trajectory

HORIZON = 1  # Iteration 1 predicts only the next state.


@dataclass(frozen=True)
class ScheduledItem:
    """One (example, candidate) generation request."""

    example_id: str
    candidate_index: int
    trajectory_id: str
    developer_id: str | None
    language: str
    anchor_index: int
    requested_context_cap: int
    context_length: int  # Actual number of visible steps, at most the cap.
    horizon: int
    available_follow_up: int  # Number of steps after the anchor.


def make_example_id(trajectory_id: str, anchor_index: int) -> str:
    """Returns the example ID for an anchor of a trajectory."""
    return f"{trajectory_id}:{anchor_index}"


def build_schedule(
    trajectories: list[Trajectory], context_cap: int, num_candidates: int
) -> list[ScheduledItem]:
    """Lists every (anchor, candidate) pair.

    Every step except the last is an anchor, so the anchor set does not depend
    on the context cap. Only the visible context length does.

    Args:
        trajectories: Trajectories in file order.
        context_cap: Maximum number of visible steps, anchor included.
        num_candidates: Candidates generated per example.

    Returns:
        Items ordered by trajectory, then anchor, then candidate.
    """
    items: list[ScheduledItem] = []
    for trajectory in trajectories:
        num_steps = len(trajectory.steps)
        for anchor in range(num_steps - 1):
            for candidate in range(num_candidates):
                items.append(ScheduledItem(
                    example_id=make_example_id(trajectory.trajectory_id, anchor),
                    candidate_index=candidate,
                    trajectory_id=trajectory.trajectory_id,
                    developer_id=trajectory.developer_id,
                    language=trajectory.language,
                    anchor_index=anchor,
                    requested_context_cap=context_cap,
                    context_length=min(anchor + 1, context_cap),
                    horizon=HORIZON,
                    available_follow_up=num_steps - 1 - anchor,
                ))
    return items


def load_example_ids(path: Path) -> list[str]:
    """Reads a fixed example list: a JSON list of example IDs.

    Args:
        path: The JSON file. Each ID is a make_example_id string such as "t1:0".

    Returns:
        The IDs, in file order.

    Raises:
        ValueError: If the file is not a list of strings, or an ID repeats.
    """
    ids = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ValueError(f"{path}: the example list must be a JSON list of strings")
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate example IDs {duplicates[:10]}")
    return ids


def filter_schedule(schedule: list[ScheduledItem], example_ids: list[str]) -> list[ScheduledItem]:
    """Keeps only the items of the listed examples, in schedule order.

    Every candidate of a kept example is kept.

    Args:
        schedule: The full schedule from build_schedule.
        example_ids: The examples to keep.

    Raises:
        ValueError: If an ID is not in the schedule. The message lists up to 10.
    """
    known = {item.example_id for item in schedule}
    unknown = [i for i in example_ids if i not in known]
    if unknown:
        raise ValueError(f"{len(unknown)} example ID(s) are not in the schedule, for example {unknown[:10]}")
    wanted = set(example_ids)
    return [item for item in schedule if item.example_id in wanted]


def visible_steps(trajectory: Trajectory, anchor_index: int, context_cap: int) -> list[Step]:
    """Returns the steps the model may see: max(0, a-c+1) through a inclusive.

    No step after the anchor is ever included, so the target cannot leak.
    """
    start = max(0, anchor_index - context_cap + 1)
    return trajectory.steps[start:anchor_index + 1]

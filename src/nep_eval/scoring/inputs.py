"""Metric inputs from a resolved schedule (design 6.6.2, cell 8)."""

from nep_eval.anchors import ScheduledItem
from nep_eval.data import Trajectory
from nep_eval.metrics.base import MetricInput


def build_metric_inputs(
    schedule: list[ScheduledItem],
    predicted: dict[str, str | None],
    trajectories: dict[str, Trajectory],
) -> list[MetricInput]:
    """Builds one MetricInput per scheduled example, for candidate 0 only.

    Args:
        schedule: The run's schedule.
        predicted: example_id -> predicted state, or None when there is no
            valid prediction. None is kept, so metrics count it as invalid.
        trajectories: trajectory_id -> trajectory, read from the dataset.

    Returns:
        Inputs in schedule order. The futures are every state after the anchor.

    Raises:
        AssertionError: If an example has no developer_id (clustering needs one).
    """
    inputs: list[MetricInput] = []
    for item in schedule:
        if item.candidate_index != 0:
            continue
        assert item.developer_id is not None, f"{item.example_id}: developer_id is missing"
        trajectory = trajectories[item.trajectory_id]
        a = item.anchor_index
        futures = tuple(trajectory.content(i) for i in range(a + 1, len(trajectory.steps)))
        inputs.append(MetricInput(
            example_id=item.example_id, developer_id=item.developer_id,
            trajectory_id=item.trajectory_id, anchor_index=a,
            current=trajectory.content(a), predicted=predicted[item.example_id], futures=futures))
    return inputs

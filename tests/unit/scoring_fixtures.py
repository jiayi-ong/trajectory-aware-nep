"""Shared metric inputs for the scoring tests, built from the CI fixture trajectories."""

from pathlib import Path

from nep_eval.anchors import make_example_id
from nep_eval.data import load_trajectories
from nep_eval.metrics.base import MetricInput

FIXTURE_TRAJECTORIES = Path(__file__).parent.parent / "fixtures" / "trajectories.jsonl"


def fixture_inputs() -> list[MetricInput]:
    """Returns one MetricInput per anchor of the fixture trajectories.

    Anchor a of a trajectory with n states runs over 0..n-2. The prediction is
    the next state (futures[0]) at even anchors and the unchanged current
    state at odd anchors, so both a perfect and a "no edit" prediction occur.
    The futures are every state after the anchor.
    """
    inputs: list[MetricInput] = []
    for trajectory in load_trajectories(FIXTURE_TRAJECTORIES):
        n = len(trajectory.steps)
        for a in range(n - 1):
            current = trajectory.content(a)
            futures = tuple(trajectory.content(i) for i in range(a + 1, n))
            assert trajectory.developer_id is not None, trajectory.trajectory_id
            inputs.append(MetricInput(
                example_id=make_example_id(trajectory.trajectory_id, a),
                developer_id=trajectory.developer_id, trajectory_id=trajectory.trajectory_id,
                anchor_index=a, current=current,
                predicted=futures[0] if a % 2 == 0 else current, futures=futures))
    return inputs

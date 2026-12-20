"""Dataset-level generation: trajectories, examples, predictions and truth tables.

Typical use, one cell each in a notebook:

    trajectories = simulate_dataset(scenario, n_developers, seed)
    inputs, truth, predictions = predict_dataset(trajectories, policy("next_oracle"),
                                                 scenario, seed)
    references = reference_table(trajectories)

Every anchor a = 0 .. T-2 of every trajectory is one example, so a trajectory
of T snapshots gives T - 1 examples with follow-up F = T - 1 - a.
"""

from collections.abc import Iterator

import numpy as np
import pandas as pd

from nep_assess.simulation.developer import Scenario, SimTrajectory, simulate_developer
from nep_assess.simulation.policies import PolicySpec, Prediction, predict
from nep_assess.simulation.seeding import TRANSFORM, name_code, rng_for
from nep_assess.simulation.truth import prediction_truth, reference_truth
from nep_eval.metrics.base import MetricInput


def simulate_dataset(scenario: Scenario, n_developers: int, root_seed: int,
                     replicate: int = 0) -> list[SimTrajectory]:
    """All trajectories of developers 0 .. n_developers - 1."""
    trajectories: list[SimTrajectory] = []
    for developer in range(n_developers):
        trajectories.extend(simulate_developer(scenario, root_seed, replicate, developer))
    return trajectories


def anchors(trajectories: list[SimTrajectory]) -> Iterator[tuple[SimTrajectory, int, str]]:
    """(trajectory, anchor index, example id) for every example."""
    for traj in trajectories:
        for a in range(len(traj.states) - 1):
            yield traj, a, f"{traj.trajectory_id}-a{a:02d}"


def metric_input(traj: SimTrajectory, a: int, example_id: str,
                 predicted: str | None) -> MetricInput:
    """The metric-facing view of one example: text only."""
    return MetricInput(example_id=example_id, developer_id=traj.developer_id,
                       trajectory_id=traj.trajectory_id, anchor_index=a,
                       current=traj.texts[a], predicted=predicted,
                       futures=traj.texts[a + 1:])


def predict_dataset(trajectories: list[SimTrajectory], spec: PolicySpec, scenario: Scenario,
                    root_seed: int, replicate: int = 0
                    ) -> tuple[list[MetricInput], pd.DataFrame, list[Prediction]]:
    """Runs one policy on every example.

    Returns:
        (inputs, truth, predictions): the metric inputs, one latent truth row
        per predicted change (truth.prediction_truth), and the raw predictions.
    """
    inputs: list[MetricInput] = []
    truth_rows: list[dict] = []
    predictions: list[Prediction] = []
    for traj, a, example_id in anchors(trajectories):
        prediction = predict(spec, traj, a, scenario, root_seed, replicate)
        inputs.append(metric_input(traj, a, example_id, prediction.text))
        truth_rows.extend(prediction_truth(example_id, traj, a, prediction))
        predictions.append(prediction)
    columns = ["example_id", "developer_id", "change_index", "unit_id", "origin", "kind", "op",
               "corrupted", "matches_next", "rho"]
    return inputs, pd.DataFrame(truth_rows, columns=columns), predictions


def reference_table(trajectories: list[SimTrajectory]) -> pd.DataFrame:
    """One latent truth row per next-step change of every example."""
    rows: list[dict] = []
    for traj, a, example_id in anchors(trajectories):
        rows.extend(reference_truth(example_id, traj, a))
    return pd.DataFrame(rows, columns=["example_id", "developer_id", "unit_id", "origin", "rho"])


def transform_uniforms(item: MetricInput, scenario: Scenario, root_seed: int, replicate: int,
                       trajectories_by_id: dict[str, SimTrajectory], purpose: int) -> np.ndarray:
    """The TRANSFORM-stream uniforms of one example, one per future state.

    The same example and purpose always get the same uniforms, whatever the rate.
    """
    traj = trajectories_by_id[item.trajectory_id]
    rng = rng_for(root_seed, TRANSFORM, name_code(scenario.name), replicate, traj.developer,
                  traj.trajectory, item.anchor_index, purpose)
    return rng.random(len(item.futures))

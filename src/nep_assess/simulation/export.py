"""Export of simulated trajectories to the trajectory data contract (nep_eval/data.py).

The evaluation pipeline (evaluation/notebooks/inference.ipynb) reads a dataset
folder holding trajectories.jsonl and manifest.yaml. These helpers write such
a folder from simulated trajectories, so the pipeline can be run end to end on
synthetic data before a real dataset is ready.

Only what a real dataset would hold is exported: the rendered file text of
each state. The latent events, units and states stay behind. No prompt reads
metadata today, but leaving the truth out means no later prompt can leak it.

Why lengths are assigned instead of drawn. For an anchor a below the context
cap c, the context length is a + 1 and the follow-up is F = T - 1 - a. A
trajectory of T states therefore gives exactly one example with context
length a + 1 < c, and its follow-up is T - (a + 1). So the cell
(context length x, follow-up F) with x < c is filled only by trajectories of
exactly T = x + F states. Covering every cell needs every length, which a
log-normal draw does not guarantee at a small size. Each trajectory is
therefore simulated at the largest length and cut to a length taken from a
balanced, shuffled list (balanced_lengths, truncate).
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from nep_assess.simulation.developer import SimTrajectory


def balanced_lengths(n_trajectories: int, lengths: list[int],
                     rng: np.random.Generator) -> list[int]:
    """One length per trajectory, each value of `lengths` used equally often.

    The list `lengths` is repeated up to n_trajectories values, so the counts
    of any two lengths differ by at most one, and then shuffled. Shuffling
    keeps the length from following the trajectory order, which would tie it
    to the developer.

    Args:
        n_trajectories: How many lengths to return.
        lengths: The lengths to use, in states.
        rng: The generator of the shuffle.

    Returns:
        n_trajectories lengths, in shuffled order.
    """
    repeated = np.resize(np.array(lengths), n_trajectories)
    return [int(n) for n in rng.permutation(repeated)]


def truncate(traj: SimTrajectory, n_states: int) -> SimTrajectory:
    """The first n_states states of a trajectory, as a trajectory of its own.

    The developer process only moves forward, so a prefix is a valid
    trajectory of the same process. A transient unit that was due to be
    removed after the cut is simply not seen being removed, as when a real
    recording ends (the simulator ends traces independently of the edits;
    docs/simulation.md, section 6). The base file keeps the size drawn for
    the full length, and `units` still lists units added after the cut; only
    texts, states and events are cut, and only texts are exported.

    Args:
        traj: A simulated trajectory.
        n_states: The number of states to keep, at least 2 and at most the
            trajectory's length.
    """
    assert 2 <= n_states <= len(traj.texts), (
        f"cannot cut {traj.trajectory_id} ({len(traj.texts)} states) to {n_states} states")
    return replace(traj, states=traj.states[:n_states], texts=traj.texts[:n_states],
                   events=traj.events[:n_states - 1])


def contract_record(traj: SimTrajectory, split: str, language: str) -> dict:
    """One simulated trajectory as one JSONL record of the data contract.

    Args:
        traj: A simulated trajectory.
        split: The split to record ("train", "validation" or "test").
        language: The language to record, for example "python".

    Returns:
        A dict with the contract's fields. Each state becomes one step with
        one file. work_id is the trajectory_id, because a simulated trajectory
        is one task on one file.
    """
    file_id = f"{traj.trajectory_id}/main.py"
    steps = [
        {"step_index": i,
         "files": [{"file_id": file_id, "content": text, "cursor": None}],
         "metadata": {}}
        for i, text in enumerate(traj.texts)
    ]
    return {
        "trajectory_id": traj.trajectory_id,
        "developer_id": traj.developer_id,
        "work_id": traj.trajectory_id,
        "split": split,
        "language": language,
        "metadata": {"source": "nep_assess.simulation"},
        "steps": steps,
    }


def write_dataset(records: list[dict], manifest: dict, folder: Path) -> None:
    """Writes trajectories.jsonl and manifest.yaml into a new folder.

    Inference records the sha256 of both files in its run fingerprint. The
    files are therefore written byte-stable: sorted keys and LF line ends on
    every platform, so the same records always give the same bytes.

    Args:
        records: Contract records, for example from contract_record.
        manifest: The manifest; it needs dataset_name, dataset_version and
            normalization (nep_eval.data.MANIFEST_KEYS).
        folder: The dataset folder. It must not exist yet.

    Raises:
        FileExistsError: If the folder exists, so a dataset is never overwritten.
    """
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "trajectories.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, sort_keys=True) + "\n")
    with (folder / "manifest.yaml").open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)

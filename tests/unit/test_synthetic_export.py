"""Tests for exporting simulated trajectories to the trajectory data contract."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from nep_assess.simulation.developer import Scenario
from nep_assess.simulation.export import (
    balanced_lengths, contract_record, truncate, write_dataset,
)
from nep_assess.simulation.generate import simulate_dataset
from nep_eval.data import load_manifest, load_trajectories, select_split

SEED = 5
MANIFEST = {"dataset_name": "synthetic_test", "dataset_version": "1",
            "normalization": "none (simulated)"}


@pytest.fixture(scope="module")
def simulated() -> list:
    """A small simulated dataset: several developers, several trajectories each."""
    return simulate_dataset(Scenario(name="export_test"), n_developers=4, root_seed=SEED)


def test_records_round_trip_through_the_contract_loader(simulated: list, tmp_path: Path) -> None:
    """Every exported trajectory loads back with its identity and its texts unchanged."""
    folder = tmp_path / "dataset"
    write_dataset([contract_record(t, "test", "python") for t in simulated], MANIFEST, folder)

    loaded = select_split(load_trajectories(folder / "trajectories.jsonl"), "test",
                          "developer_disjoint")
    assert [t.trajectory_id for t in loaded] == [t.trajectory_id for t in simulated]
    for original, back in zip(simulated, loaded):
        assert back.developer_id == original.developer_id
        assert back.split == "test" and back.language == "python"
        assert [back.content(i) for i in range(len(back.steps))] == list(original.texts)
    assert load_manifest(folder / "manifest.yaml") == MANIFEST


def test_records_carry_no_latent_truth(simulated: list) -> None:
    """Only what a real dataset would hold is exported: no events, units or states."""
    record = contract_record(simulated[0], "test", "python")
    assert record["metadata"] == {"source": "nep_assess.simulation"}
    assert all(step["metadata"] == {} for step in record["steps"])


def test_writing_the_same_records_twice_gives_identical_bytes(simulated: list,
                                                              tmp_path: Path) -> None:
    """Inference fingerprints the files' sha256, so a regenerated dataset must match byte for byte."""
    records = [contract_record(t, "test", "python") for t in simulated]
    write_dataset(records, MANIFEST, tmp_path / "a")
    write_dataset(records, MANIFEST, tmp_path / "b")
    for name in ("trajectories.jsonl", "manifest.yaml"):
        content = (tmp_path / "a" / name).read_bytes()
        assert content == (tmp_path / "b" / name).read_bytes()
        assert b"\r\n" not in content  # LF line ends on every platform


def test_write_dataset_refuses_an_existing_folder(simulated: list, tmp_path: Path) -> None:
    """A dataset is never overwritten."""
    folder = tmp_path / "dataset"
    folder.mkdir()
    with pytest.raises(FileExistsError):
        write_dataset([contract_record(simulated[0], "test", "python")], MANIFEST, folder)


def test_truncate_keeps_the_first_states_and_their_events(simulated: list) -> None:
    """A cut trajectory is the prefix of the original: same texts, states and events."""
    traj = max(simulated, key=lambda t: len(t.texts))
    assert len(traj.texts) >= 4, "the fixture needs a trajectory of at least 4 states"
    cut = truncate(traj, 3)
    assert cut.texts == traj.texts[:3]
    assert cut.states == traj.states[:3]
    assert cut.events == traj.events[:2]  # one event per transition
    assert cut.trajectory_id == traj.trajectory_id


def test_truncate_refuses_a_length_it_cannot_give(simulated: list) -> None:
    """A trajectory needs at least 2 states, and a cut cannot add states."""
    traj = simulated[0]
    with pytest.raises(AssertionError):
        truncate(traj, 1)
    with pytest.raises(AssertionError):
        truncate(traj, len(traj.texts) + 1)


def test_balanced_lengths_uses_every_length_equally_often() -> None:
    """Counts differ by at most one, so every length is covered once n >= len(lengths)."""
    lengths = [2, 3, 4, 5]
    drawn = balanced_lengths(14, lengths, np.random.default_rng(0))
    counts = Counter(drawn)
    assert len(drawn) == 14 and set(counts) == set(lengths)
    assert max(counts.values()) - min(counts.values()) <= 1


def test_balanced_lengths_order_depends_only_on_the_generator() -> None:
    """The same seed gives the same order; the order is shuffled, not cycled."""
    lengths = list(range(2, 12))
    first = balanced_lengths(30, lengths, np.random.default_rng(3))
    assert first == balanced_lengths(30, lengths, np.random.default_rng(3))
    assert first != (lengths * 3)

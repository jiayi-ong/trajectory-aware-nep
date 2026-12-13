"""End-to-end tests: the notebooks executed headless on the CI fixture with the dummy model (design 8).

The session fixture ci_outputs executes the notebooks once per test session,
in pipeline order, with their committed default settings. Those defaults
write only under the gitignored REPO/outputs/ci/. Later tasks extend the
fixture with the scoring and analysis notebooks.

Fixture facts, from tests/fixtures/expected_scores_derivation.md: under
context cap 3 the schedule has 18 keys (one candidate per example). t5:0 does
not fit max_input_tokens, so it is skipped. The dummy raises for t4:2 on every
attempt, so t4:2 fails max_attempts = 2 times. The other 16 keys complete.
"""

import shutil
from collections import Counter
from pathlib import Path

import pytest

from notebooks import execute_notebook
from nep_eval.inference.run_dir import load_run
from nep_eval.scoring.resolve import resolve_items
from nep_eval.store import read_jsonl, read_observations

REPO = Path(__file__).resolve().parents[2]
CI_ROOT = REPO / "outputs" / "ci"
RUNS = CI_ROOT / "drive" / "runs"
INFERENCE_NB = REPO / "evaluation" / "notebooks" / "inference.ipynb"


@pytest.fixture(scope="session")
def ci_outputs() -> Path:
    """Executes the notebooks on the CI fixture and returns REPO/outputs/ci.

    1. inference.ipynb with its defaults: run ci_cap3 on one cpu device.
    2. inference.ipynb again: a resume of the finished run, which must
       generate nothing.
    3. inference.ipynb as run ci_cap3_2w on two cpu devices, which uses
       spawned worker processes.
    """
    if CI_ROOT.exists():
        shutil.rmtree(CI_ROOT)  # no ignore_errors: a failed delete must stop the tests
    execute_notebook(INFERENCE_NB)
    execute_notebook(INFERENCE_NB)
    execute_notebook(INFERENCE_NB, {'RUN_ID = "ci_cap3"': 'RUN_ID = "ci_cap3_2w"',
                                    'OVERRIDES = {}': 'OVERRIDES = {"devices": ["cpu", "cpu"]}'})
    return CI_ROOT


def resolved_statuses(run_dir: Path) -> dict[tuple[str, int], str]:
    """Maps each scheduled key of a run to its single generation status."""
    resolved = resolve_items(load_run(run_dir)[2], read_observations(run_dir / "observations")[0])
    return {key: value["generation_status"] for key, value in resolved.items()}


def completed_outputs(run_dir: Path) -> dict[tuple[str, int], str]:
    """Maps each completed key of a run to its raw output, checking there is one per key."""
    outputs: dict[tuple[str, int], str] = {}
    for record in read_observations(run_dir / "observations")[0]:
        if record["status"] == "completed":
            key = (record["example_id"], record["candidate_index"])
            assert key not in outputs, f"two completed records for {key}"
            outputs[key] = record["raw_output"]
    return outputs


def test_inference_notebook_on_ci_fixture(ci_outputs: Path) -> None:
    """The single-device run ends with the hand-derived statuses, two sessions and no LOCK."""
    run_dir = RUNS / "ci_cap3"
    counts = Counter(resolved_statuses(run_dir).values())
    assert counts == {"completed": 16, "failed": 1, "skipped": 1}
    assert len(read_jsonl(run_dir / "sessions.jsonl")[0]) == 2  # first run and the resume
    assert not (run_dir / "LOCK").exists()


def test_resume_generated_nothing(ci_outputs: Path) -> None:
    """The resume of the finished run wrote no records and loaded no model."""
    run_dir = RUNS / "ci_cap3"
    sessions, _ = read_jsonl(run_dir / "sessions.jsonl")
    assert len(sessions) == 2
    first, resume = sessions[0]["session_id"], sessions[1]["session_id"]
    records, truncated_files = read_observations(run_dir / "observations")
    assert truncated_files == []
    assert records, "the first session wrote no records"
    assert {r["session_id"] for r in records} == {first}
    # The resume found no work and wrote no worker file, so it loaded no model.
    assert sessions[1]["n_items"] == 0
    assert list((run_dir / "workers").glob(f"{resume}-*")) == []


def test_two_devices_match_single_device(ci_outputs: Path) -> None:
    """Two spawned cpu workers give the same statuses and completed outputs as the single-device loop."""
    single, two = RUNS / "ci_cap3", RUNS / "ci_cap3_2w"
    assert completed_outputs(two) == completed_outputs(single)
    assert resolved_statuses(two) == resolved_statuses(single)
    # Both workers wrote records, so the work really was split over two processes.
    workers = {path.name.split("-")[-2] for path in (two / "observations").glob("*.jsonl")}
    assert workers == {"w00", "w01"}
    assert not (two / "LOCK").exists()

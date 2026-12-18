"""End-to-end test: synthetic_dataset.ipynb executed headless with its default settings.

Only OUT_DIR is changed, to a pytest temporary folder, so the test never
touches a dataset written for real use or the CI outputs of
test_notebooks.py. The notebook itself raises when a (context length,
follow-up) cell has too few examples, so an executed notebook means the
coverage check passed.
"""

from pathlib import Path

from notebooks import execute_notebook
from nep_eval.anchors import build_schedule
from nep_eval.data import load_manifest, load_trajectories, select_split

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO / "evaluation" / "notebooks" / "synthetic_dataset.ipynb"
DEFAULT_OUT_DIR = 'OUT_DIR = REPO / "outputs/datasets" / DATASET_NAME / DATASET_VERSION'


def test_synthetic_dataset_notebook_writes_a_loadable_dataset(tmp_path: Path) -> None:
    out_dir = tmp_path / "synthetic_sim" / "1"
    execute_notebook(NOTEBOOK, {DEFAULT_OUT_DIR: f"OUT_DIR = Path(r'{out_dir}')"})

    manifest = load_manifest(out_dir / "manifest.yaml")
    assert manifest["dataset_name"] == "synthetic_sim"
    assert manifest["generator"]["root_seed"] == 20261213

    trajectories = select_split(load_trajectories(out_dir / "trajectories.jsonl"), "test",
                                "developer_disjoint")
    # Every length from 2 to max(CONTEXT_CAPS) + F_TARGET = 11 states is present,
    # which is what fills every (context length, follow-up) cell.
    assert {len(t.steps) for t in trajectories} == set(range(2, 12))
    assert len({t.developer_id for t in trajectories}) == 18
    assert len(build_schedule(trajectories, context_cap=3, num_candidates=1)) == sum(
        len(t.steps) - 1 for t in trajectories)

"""04_compare_arms executed headless on a small made-up scoring result."""

import json
from pathlib import Path

import pandas as pd
import yaml
from notebooks import execute_notebook

from nep_assess.evaluate import run_metric
from nep_eval.metrics.base import MetricInput
from nep_eval.metrics.registry import METRICS as REGISTRY

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"
NAMES = ["base", "A-s0", "B-s0", "A-s1", "B-s1"]  # seed 2 was not finished
METRICS = {"stable_f1_k4": ("stable_f1", {"k": 4}), "edit_f1": ("edit_f1", {})}

CURRENT = "a\nb\nc\nd\n"
NEXT = "a\nX\nb\nc\nY\nd\n"  # inserts X and Y
LATER = "a\nb\nc\nY\nd\n"  # X is undone, Y lasts
STATES = [CURRENT, NEXT, LATER, LATER, LATER]


def _write_storage(root: Path, n_developers: int = 8) -> Path:
    """Writes an export of `n_developers` test developers, one anchor each, and the scored folders of five models."""
    template = json.loads((FIXTURES / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()[0])
    export = root / yaml.safe_load((REPO / "training/configs/qwen.yaml").read_text(encoding="utf-8"))["export_dir"]
    export.mkdir(parents=True)
    step = template["steps"][0]
    with (export / "trajectories.jsonl").open("w", encoding="utf-8") as stream:
        for n in range(n_developers):
            record = {**template, "trajectory_id": f"t{n}", "developer_id": f"d{n}", "work_id": f"w{n}", "split": "test",
                      "steps": [{**step, "step_index": i, "files": [{**step["files"][0], "content": text}]}
                                for i, text in enumerate(STATES)]}
            stream.write(json.dumps(record) + "\n")

    scoring = root / "qwen" / "scoring"
    ids = [f"t{n}:0" for n in range(n_developers)]
    scored = {}
    for name in NAMES:
        text = {"base": CURRENT}.get(name, NEXT if name.startswith("A") else LATER)  # A predicts both edits, B the lasting one
        folder = scoring / "scored" / f"qwen-{name}" / "s"
        (folder / "evidence").mkdir(parents=True)
        pd.DataFrame({"example_id": ids, "predicted": [text] * n_developers}).to_parquet(folder / "texts.parquet", index=False)
        inputs = [MetricInput(f"t{n}:0", f"d{n}", f"t{n}", 0, CURRENT, text, tuple(STATES[1:])) for n in range(n_developers)]
        for metric, (key, params) in METRICS.items():
            run_metric(key, inputs, params).table.to_parquet(folder / "evidence" / f"{metric}.parquet", index=False)
        scored[name] = f"scored/qwen-{name}/s"
    (scoring / "scored_examples.json").write_text(json.dumps(ids), encoding="utf-8")
    (root / "qwen" / "scoring_complete.json").write_text(json.dumps({
        "models": NAMES, "scored": scored,
        "settings": {"primary_trajectory_metric": "stable_f1_k4", "primary_end_state_metric": "edit_f1"},
    }), encoding="utf-8")
    return root


def _printed(notebook) -> str:
    return "".join(output.get("text", "") for cell in notebook.cells if cell.cell_type == "code"
                   for output in cell.outputs if output.output_type == "stream")


def test_compare_notebook_finds_the_built_in_interaction(tmp_path: Path) -> None:
    storage = _write_storage(tmp_path)
    executed = execute_notebook(REPO / "training" / "notebooks" / "04_compare_arms.ipynb", {
        'STORAGE_ROOT = Path(os.environ.get("NEP_STORAGE_ROOT", REPO / "data/training"))':
            f"STORAGE_ROOT = Path({storage.as_posix()!r})",
        "N_REPLICATES = 10_000": "N_REPLICATES = 200",
    })
    printed = _printed(executed)
    assert "8 examples, 8 developers, seeds [0, 1]" in printed
    # Arm B predicts exactly the edits that last, so it wins on the trajectory metric at any edit volume.
    assert "qwen: The interaction holds in both versions: arm B gains more" in printed


# The X line of each prediction only partly matches, so each example gets a fractional credit. With these
# 12 predictions, the pooled edit F1 of the rows in reverse order differs from the forward one in the last bit.
X_AND_Y_LENGTHS = [(7, 1), (1, 5), (14, 8), (14, 7), (1, 4), (8, 4), (11, 1), (8, 5), (13, 14), (8, 3), (12, 9), (8, 9)]


def test_compare_notebook_accepts_evidence_saved_in_scoring_order(tmp_path: Path) -> None:
    # 03_score saves the evidence in the order it scored the examples (longest file first), not in the
    # order of scored_examples.json. Pooling sums floats, so the order can change the last bit.
    storage = _write_storage(tmp_path, n_developers=len(X_AND_Y_LENGTHS))
    folder = storage / "qwen" / "scoring" / "scored" / "qwen-A-s0" / "s"
    ids = [f"t{n}:0" for n in range(len(X_AND_Y_LENGTHS))]
    texts = [f"a\nX{'q' * x}\nb\nc\nY{'z' * y}\nd\n" for x, y in X_AND_Y_LENGTHS]
    pd.DataFrame({"example_id": ids, "predicted": texts}).to_parquet(folder / "texts.parquet", index=False)
    inputs = [MetricInput(ids[n], f"d{n}", f"t{n}", 0, CURRENT, texts[n], tuple(STATES[1:])) for n in range(len(ids))]
    for metric, (key, params) in METRICS.items():
        run = run_metric(key, inputs, params)
        in_scoring_order = run.table.iloc[::-1].reset_index(drop=True)
        in_scoring_order.to_parquet(folder / "evidence" / f"{metric}.parquet", index=False)
        if metric == "edit_f1":
            assert REGISTRY[key].pool(in_scoring_order, run.params)[REGISTRY[key].primary].value != run.primary

    executed = execute_notebook(REPO / "training" / "notebooks" / "04_compare_arms.ipynb", {
        'STORAGE_ROOT = Path(os.environ.get("NEP_STORAGE_ROOT", REPO / "data/training"))':
            f"STORAGE_ROOT = Path({storage.as_posix()!r})",
        "N_REPLICATES = 10_000": "N_REPLICATES = 200",
    })
    assert "12 examples, 12 developers, seeds [0, 1]" in _printed(executed)

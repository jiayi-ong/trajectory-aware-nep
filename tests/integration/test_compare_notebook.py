"""04_compare_arms executed headless on a small made-up scoring result."""

import json
from pathlib import Path

import pandas as pd
import yaml
from notebooks import execute_notebook

from nep_assess.evaluate import run_metric
from nep_eval.metrics.base import MetricInput

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"
NAMES = ["base", "A-s0", "B-s0", "A-s1", "B-s1"]  # seed 2 was not finished
METRICS = {"stable_f1_k4": ("stable_f1", {"k": 4}), "edit_f1": ("edit_f1", {})}

CURRENT = "a\nb\nc\nd\n"
NEXT = "a\nX\nb\nc\nY\nd\n"  # inserts X and Y
LATER = "a\nb\nc\nY\nd\n"  # X is undone, Y lasts
STATES = [CURRENT, NEXT, LATER, LATER, LATER]


def _write_storage(root: Path) -> Path:
    """Writes an export of 8 test developers and the scored folders of five models."""
    template = json.loads((FIXTURES / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()[0])
    export = root / yaml.safe_load((REPO / "training/configs/qwen.yaml").read_text(encoding="utf-8"))["export_dir"]
    export.mkdir(parents=True)
    step = template["steps"][0]
    with (export / "trajectories.jsonl").open("w", encoding="utf-8") as stream:
        for n in range(8):
            record = {**template, "trajectory_id": f"t{n}", "developer_id": f"d{n}", "work_id": f"w{n}", "split": "test",
                      "steps": [{**step, "step_index": i, "files": [{**step["files"][0], "content": text}]}
                                for i, text in enumerate(STATES)]}
            stream.write(json.dumps(record) + "\n")

    scoring = root / "qwen" / "scoring"
    ids = [f"t{n}:0" for n in range(8)]
    scored = {}
    for name in NAMES:
        text = {"base": CURRENT}.get(name, NEXT if name.startswith("A") else LATER)  # A predicts both edits, B the lasting one
        folder = scoring / "scored" / f"qwen-{name}" / "s"
        (folder / "evidence").mkdir(parents=True)
        pd.DataFrame({"example_id": ids, "predicted": [text] * 8}).to_parquet(folder / "texts.parquet", index=False)
        inputs = [MetricInput(f"t{n}:0", f"d{n}", f"t{n}", 0, CURRENT, text, tuple(STATES[1:])) for n in range(8)]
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

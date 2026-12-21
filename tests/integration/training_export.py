"""A small data export for the training notebook tests, built from the CI fixture.

The export has the files of a data-engineering export: trajectories.jsonl,
manifest.yaml and anchors.parquet. Nothing here is real dataset text.
"""

import json
import shutil
from pathlib import Path

import pandas as pd

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
HORIZONS = (1, 2, 4, 8)


def write_training_export(folder: Path) -> Path:
    """Writes the export folder and returns it.

    Train holds the six fixture trajectories (12 anchors observed at h = 2,
    plus six anchors that are not). Validation and test each hold one copy of
    the fixture trajectory t4 under a new ID and a new developer, with 3
    anchors observed at h = 2.

    Args:
        folder: Folder to create or fill.

    Returns:
        The same folder.
    """
    folder.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in (FIXTURES / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()]
    out = [{**r, "split": "train"} for r in records]
    t4 = next(r for r in records if r["trajectory_id"] == "t4")
    for split, tid, developer in (("validation", "v4", "dv"), ("test", "e4", "de")):
        out.append({**t4, "trajectory_id": tid, "developer_id": developer, "work_id": f"w_{tid}", "split": split})
    with (folder / "trajectories.jsonl").open("w", encoding="utf-8") as stream:
        for record in out:
            stream.write(json.dumps(record) + "\n")
    shutil.copyfile(FIXTURES / "manifest.yaml", folder / "manifest.yaml")

    rows = []
    for record in out:
        n_steps = len(record["steps"])
        for a in range(n_steps - 1):
            row = {"trajectory_id": record["trajectory_id"], "dpos": a, "split": record["split"],
                   "developer": record["developer_id"]}
            for h in HORIZONS:
                row[f"status_h{h}"] = "observed" if a + h < n_steps else "censored_end_of_stream"
                row[f"states_h{h}"] = min(h, n_steps - 1 - a)
            rows.append(row)
    pd.DataFrame(rows).to_parquet(folder / "anchors.parquet", index=False)
    return folder

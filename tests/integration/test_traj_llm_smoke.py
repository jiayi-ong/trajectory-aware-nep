"""Opt-in smoke test of the three stages against the real Claude API (design 6.14). It spends money.

Run it only with the research owner's approval:

    NEP_LLM_SMOKE=1 uv run --env-file .env pytest tests/integration/test_traj_llm_smoke.py -v -s

It uses the example config's model, effort and prompts, on two small
synthetic trajectories, with a $2 cost cap.
"""
import os
from pathlib import Path

import pytest
import yaml

from nep_eval.provenance import REPO_DIR
from nep_eval.store import read_jsonl
from nep_traj_analysis.config import load_analysis_config
from nep_traj_analysis.run_files import read_csv, read_metadata
from nep_traj_analysis.runner import latest_by_group
from nep_traj_analysis.stages import LLM_TABLES, run_annotate, run_prepare, run_synthesize
from traj_helpers import traj_rows, write_parquet

pytestmark = [
    pytest.mark.llm,
    pytest.mark.skipif(os.environ.get("NEP_LLM_SMOKE") != "1", reason="opt-in: spends money"),
]

# Two short trajectories: a function grown in three steps, and a class with a rename that is later undone.
PARSER = [
    "def parse(line):\n    return line.split(',')\n",
    "def parse(line):\n    fields = line.split(',')\n    return [f.strip() for f in fields]\n",
    "def parse(line, sep=','):\n    fields = line.split(sep)\n    return [f.strip() for f in fields]\n",
]
COUNTER = [
    "class Counter:\n    def __init__(self):\n        self.n = 0\n",
    "class Counter:\n    def __init__(self):\n        self.n = 0\n\n    def add(self):\n        self.n += 1\n",
    "class Counter:\n    def __init__(self):\n        self.count = 0\n\n    def add(self):\n        self.count += 1\n",
    "class Counter:\n    def __init__(self):\n        self.n = 0\n\n    def add(self):\n        self.n += 1\n",
]


def test_three_stages_with_real_api(tmp_path: Path) -> None:
    """Every call answers ok and costs money, the tables fill, and the report is written."""
    rows = traj_rows("smoke-parser", PARSER) + traj_rows("smoke-counter", COUNTER)
    write_parquet(tmp_path / "data", "part-0.parquet", rows)
    example = REPO_DIR / "llm-trajectory-analysis" / "configs" / "example.yaml"
    raw = yaml.safe_load(example.read_text(encoding="utf-8"))
    raw.update(run_id="smoke", dataset_dir=str(tmp_path / "data"), output_root=str(tmp_path / "out"),
               results_root=str(tmp_path / "results"))
    raw["sampling"].update(coverage_ratio=1.0, min_per_stratum=0)
    raw["llm"]["max_cost_usd"] = 2.0
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_analysis_config(tmp_path / "config.yaml")

    paths = run_prepare(config)
    run_annotate(config)
    run_synthesize(config)

    records, _ = read_jsonl(paths.raw_dir / "responses.jsonl")
    latest = latest_by_group(records)
    assert {g: r["status"] for g, r in latest.items()} == {"smoke-parser": "ok", "smoke-counter": "ok"}, \
        {g: r.get("error_message") for g, r in latest.items()}
    assert all(r["cost_usd"] > 0 for r in records)
    for name in LLM_TABLES:
        assert len(read_csv(paths.raw_dir / f"llm_{name}.csv")) > 0, name
    synthesis, _ = read_jsonl(paths.raw_dir / "synthesis_responses.jsonl")
    assert synthesis[-1]["status"] == "ok" and synthesis[-1]["cost_usd"] > 0
    assert (paths.results_dir / "cross_trajectory_report.md").exists()

    stages = read_metadata(paths)["stages"]
    per_trajectory = stages["annotate"]["total_cost_usd"] / len(latest)
    print(f"\nannotate: ${stages['annotate']['total_cost_usd']:.4f} total, ${per_trajectory:.4f} per trajectory; "
          f"synthesize: ${stages['synthesize']['cost_usd']:.4f}; usage: {[r['usage'] for r in records]}")

"""05_diagnostics executed headless on small made-up run logs and the scoring result of the 04 test."""

import json
from pathlib import Path

from notebooks import execute_notebook
from test_compare_notebook import _printed, _write_storage

REPO = Path(__file__).resolve().parents[2]
MAIN_RUNS = ["qwen-A-s0", "qwen-B-s0", "qwen-A-s1", "qwen-B-s1"]  # seed 2 was stopped early, as in the 04 test
SEARCH = {"A": {"3e-05": 0.61, "1e-04": 0.60}, "B": {"3e-05": 0.58, "1e-04": 0.59}}


def _write_run(runs: Path, run: str, arm: str, seed: int, lr: float, n_steps: int) -> None:
    """Writes the three logs and the config of one finished run, with one clipped and one overflowing step."""
    folder = runs / run
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"spec": {"arm": arm, "seed": seed, "lr": lr}}), encoding="utf-8")
    steps = [{"step": s, "examples_seen": 16 * (s + 1), "train_nll": 0.1 - 0.001 * s, "target_tokens": 100 + s,
              "grad_norm": {1: 2.0, 2: None}.get(s, 0.05), "loss_scale": 1.0, "skipped": False, "lr": lr,
              "step_seconds": 1.0, "tokens_per_second": 1000.0, "peak_allocated_gb": 1.0, "peak_reserved_gb": 1.5}
             for s in range(n_steps)]
    (folder / "metrics.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps), encoding="utf-8")
    checks = [{"step": s, "examples_seen": 16 * (s + 1), "changed": 0.6 - 0.01 * s, "copied": 0.01, "all": 0.09}
              for s in range(1, n_steps, 2)]
    (folder / "validation.jsonl").write_text("".join(json.dumps(c) + "\n" for c in checks), encoding="utf-8")
    (folder / "finished.json").write_text(json.dumps({
        "steps": n_steps, "examples_seen": 16 * n_steps, "elapsed_seconds": float(n_steps), "plateaued": False,
        "skipped_steps": 0}), encoding="utf-8")


def _write_training(root: Path) -> None:
    """Writes the decisions, runs_complete.json and the run logs of a family with two finished seeds."""
    family = root / "qwen"
    (family / "decisions").mkdir(parents=True)
    (family / "decisions" / "budget.json").write_text(json.dumps({"n_anchors": 48}), encoding="utf-8")
    for arm, nll in SEARCH.items():
        winner = float(min(nll, key=nll.get))
        (family / "decisions" / f"search_{arm}.json").write_text(json.dumps({
            "arm": arm, "nll": nll, "winner": winner, "extra_trial": None}), encoding="utf-8")
        for rate in nll:
            _write_run(family / "runs", f"qwen-{arm}-s0-lr{rate}", arm, 0, float(rate), n_steps=4)
        for seed in (0, 1):
            _write_run(family / "runs", f"qwen-{arm}-s{seed}", arm, seed, winner, n_steps=6)
    (family / "runs_complete.json").write_text(json.dumps({
        "runs": MAIN_RUNS, "unfinished": ["qwen-A-s2", "qwen-B-s2"]}), encoding="utf-8")


def test_diagnostics_notebook_runs_on_two_finished_seeds(tmp_path: Path) -> None:
    storage = _write_storage(tmp_path / "storage")
    _write_training(storage)
    figures = tmp_path / "figures"
    executed = execute_notebook(REPO / "training" / "notebooks" / "05_diagnostics.ipynb", {
        'STORAGE_ROOT = Path(os.environ.get("NEP_STORAGE_ROOT", REPO / "data/training"))':
            f"STORAGE_ROOT = Path({storage.as_posix()!r})",
        'FIGURES_DIR = REPO / "training/figures"': f"FIGURES_DIR = Path({figures.as_posix()!r})",
        "N_REPLICATES = 10_000": "N_REPLICATES = 200",
    })
    printed = _printed(executed)
    assert "4 main runs and 4 search trials" in printed
    assert "8 examples, seeds [0, 1], languages {'python': 8}" in printed
    assert sorted(path.name for path in figures.iterdir()) == [
        "05_qwen_interaction_by_language.svg", "05_qwen_loss_curves.svg"]

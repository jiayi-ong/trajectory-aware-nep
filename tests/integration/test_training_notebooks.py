"""The training notebooks executed headless on a small export and a tiny tokenizer.

The module-scoped fixture `prepared` runs 00_prepare_data once into a temporary
storage root. The fixture `trained` runs 02_train on it with a tiny local model
on CPU: once stopped by CI_STOP_AFTER_STEPS, then to the end. Every test asks
for the fixtures it needs, so each test also runs alone.
"""

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("transformers")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "unit"))

from nbclient.exceptions import CellExecutionError  # noqa: E402
from notebooks import execute_notebook  # noqa: E402
from training_export import write_training_export  # noqa: E402
from train_fixtures import TINY_REVISION, tiny_model_dir  # noqa: E402

pytestmark = pytest.mark.torch

REPO = Path(__file__).resolve().parents[2]
NOTEBOOKS = REPO / "training" / "notebooks"
STORAGE_LINE = 'STORAGE_ROOT = Path(os.environ.get("NEP_STORAGE_ROOT", "/content/drive/MyDrive/capstone_project/training"))'
CONFIG_LINE = 'FAMILY_CONFIG = REPO / f"training/configs/{FAMILY}.yaml"'
TOKENIZER_LINE = "TOKENIZER_PATH = None"
LOCAL_LINE = 'LOCAL_ROOT = Path(os.environ.get("NEP_LOCAL_ROOT", "/content/nep_local"))'
SETTINGS_PATH_LINE = 'SCORING_SETTINGS_PATH = REPO / "training/configs/scoring.yaml"'
SETTINGS_REPO_LINE = "SCORING_SETTINGS_REPO = REPO"
ARMS = ("A", "B")
SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class Prepared:
    storage: Path
    config_path: Path
    examples_dir: Path
    model_dir: Path
    inference_path: Path  # the scoring inference config that 00, 02 and 03 all read


def _tiny_inference(root: Path, model_dir: Path) -> Path:
    """Writes the scoring inference config of every notebook in this module; returns its path.

    It keeps qwen's prompt and input budget, with the tiny local model on CPU in float32.
    Its output budget is 128 tokens: the test anchors' targets have 45 to 70 tokens under
    the tiny tokenizer, and a smaller budget would leave no test anchor to score. 00
    builds the table with it too, so the example settings agree in 02 and 03.
    """
    inference = yaml.safe_load((REPO / "training/configs/inference_qwen.yaml").read_text(encoding="utf-8"))
    inference["model"].update(model_id=model_dir.as_posix(), revision=TINY_REVISION,
                              tokenizer_id=model_dir.as_posix(), tokenizer_revision=TINY_REVISION,
                              precision="float32")
    inference.update(condition_id="qwen-base", max_new_tokens=128, devices=["cpu"])
    inference_path = root / "inference_tiny.yaml"
    inference_path.write_text(yaml.safe_dump(inference, sort_keys=False), encoding="utf-8")
    return inference_path


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> Prepared:
    root = tmp_path_factory.mktemp("training")
    storage = root / "storage"
    write_training_export(storage / "data" / "ci")
    tokenizer_dir = tiny_model_dir(root)
    inference_path = _tiny_inference(root, tokenizer_dir)

    text = (REPO / "training/configs/qwen.yaml").read_text(encoding="utf-8")
    for old, new in (('export_dir: "data/de-v2.0-dedb4b9b020f"', 'export_dir: "data/ci"'),
                     ("validation_anchors: 500", "validation_anchors: 2"),
                     ('scoring_inference_config: "training/configs/inference_qwen.yaml"',
                      f'scoring_inference_config: "{inference_path.as_posix()}"')):  # absolute, so REPO / it is itself
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    config_path = root / "family.yaml"
    config_path.write_text(text, encoding="utf-8")

    execute_notebook(NOTEBOOKS / "00_prepare_data.ipynb", {
        STORAGE_LINE: f"STORAGE_ROOT = Path({storage.as_posix()!r})",
        CONFIG_LINE: f"FAMILY_CONFIG = Path({config_path.as_posix()!r})",
        TOKENIZER_LINE: f"TOKENIZER_PATH = {tokenizer_dir.as_posix()!r}",
    })
    return Prepared(storage, config_path, storage / "qwen" / "examples", tokenizer_dir, inference_path)


def test_prepare_notebook_writes_the_example_table(prepared: Prepared) -> None:
    rows = pd.read_parquet(prepared.examples_dir / "examples.parquet")
    assert set(rows["arm"]) == {"A", "B"}
    for _, group in rows.groupby("split"):
        by_arm = {arm: set(g["example_id"]) for arm, g in group.groupby("arm")}
        assert by_arm["A"] == by_arm["B"]

    validation_ids = json.loads((prepared.examples_dir / "validation_ids.json").read_text(encoding="utf-8"))
    assert len(validation_ids) == 2  # drawn from 3 eligible anchors
    validation_rows = rows[rows["split"] == "validation"]
    assert validation_rows.groupby("example_id")["arm"].apply(lambda arms: sorted(arms)).tolist() == [["A", "B"]] * 2
    assert sorted(set(rows[rows["split"] == "validation"]["example_id"])) == validation_ids

    assert set(rows["split"]) == {"train", "validation"}  # the test split is never read
    assert not rows["trajectory_id"].isin(["e4"]).any()

    provenance = json.loads((prepared.examples_dir / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["export_dir"] == "data/ci"
    assert provenance["retention_version"] == "retention_v1"
    assert provenance["rows"]["train"] == {"A": 12, "B": 12}
    assert provenance["exclusions"]["train"] == {"follow_up": 6}
    assert len(provenance["table_sha256"]) == 64
    assert provenance["example_settings"] == {"prompt": "basic_diffs_v1", "context_cap": 3, "max_input_tokens": 4096,
                                              "max_new_tokens": 128, "label_window_k": 2}
    assert (prepared.examples_dir / "exclusions.parquet").exists()


def test_label_check_notebook_shows_shares(prepared: Prepared) -> None:
    executed = execute_notebook(NOTEBOOKS / "01_label_check.ipynb", {
        STORAGE_LINE: f"STORAGE_ROOT = Path({prepared.storage.as_posix()!r})",
        CONFIG_LINE: f"FAMILY_CONFIG = Path({prepared.config_path.as_posix()!r})",
        "STOP_RULE_RAISES = True": "STOP_RULE_RAISES = False",
    })
    printed = "".join(
        output.get("text", "") for cell in executed.cells if cell.cell_type == "code" for output in cell.outputs)
    assert "differs" in printed and "unchanged_file" in printed and "blocks_dropped" in printed
    assert "Stop rule" in printed
    # The export has train anchors observed at h=4, so the oracle table is printed, not the fallback message.
    assert "no anchors observed at h=4" not in printed
    assert "edit F1 (h=1)" in printed and "B label" in printed


@dataclass(frozen=True)
class Trained:
    storage: Path
    replacements: dict[str, str]  # the settings of 02_train in this module
    config_path: Path
    inference_path: Path
    complete_after_stop: bool  # whether runs_complete.json existed after the first execution


def _tiny_configs(root: Path, model_dir: Path, inference_path: Path) -> Path:
    """Writes a tiny family config that reads `inference_path`; returns its path.

    The family config is qwen.yaml with the tiny local model on CPU in float32, small
    batches and a large GPU budget, so E is set by the pass cap (2 x 12 anchors = 24),
    not by the CPU throughput. The search trials (8 examples) are a multiple of the
    validation interval (8), as a continued run requires.
    """
    family = yaml.safe_load((REPO / "training/configs/qwen.yaml").read_text(encoding="utf-8"))
    family.update(
        model_id=model_dir.as_posix(), revision=TINY_REVISION,
        tokenizer_id=model_dir.as_posix(), tokenizer_revision=TINY_REVISION,
        precision="float32", device="cpu", export_dir="data/ci",
        scoring_inference_config=inference_path.as_posix(),  # absolute: REPO / it is the path itself
        effective_batch=4, microbatch=2, validation_anchors=2, validation_interval_examples=8,
    )
    family["search"].update(lr_grid=[1.0e-3, 3.0e-3, 1.0e-2], lr_extra=3.0e-2, examples=8)
    family["budget"].update(gpu_hours=1.0e6)
    config_path = root / "family_tiny.yaml"
    config_path.write_text(yaml.safe_dump(family, sort_keys=False), encoding="utf-8")
    return config_path


def _train_replacements(storage: Path, local: Path, config_path: Path) -> dict[str, str]:
    return {
        STORAGE_LINE: f"STORAGE_ROOT = Path({storage.as_posix()!r})",
        LOCAL_LINE: f"LOCAL_ROOT = Path({local.as_posix()!r})",
        CONFIG_LINE: f"FAMILY_CONFIG = Path({config_path.as_posix()!r})",
        "SMOKE_MEASURE_STEPS = 20": "SMOKE_MEASURE_STEPS = 2",
    }


@pytest.fixture(scope="module")
def trained(prepared: Prepared, tmp_path_factory: pytest.TempPathFactory) -> Trained:
    root = tmp_path_factory.mktemp("trained")
    config_path = _tiny_configs(root, prepared.model_dir, prepared.inference_path)
    replacements = _train_replacements(prepared.storage, root / "local", config_path)

    with pytest.raises(CellExecutionError, match="stopped after CI_STOP_AFTER_STEPS"):
        execute_notebook(NOTEBOOKS / "02_train.ipynb",
                         {**replacements, "CI_STOP_AFTER_STEPS = None": "CI_STOP_AFTER_STEPS = 1"})
    complete_after_stop = (prepared.storage / "qwen" / "runs_complete.json").exists()

    execute_notebook(NOTEBOOKS / "02_train.ipynb", replacements)
    return Trained(prepared.storage, replacements, config_path, prepared.inference_path, complete_after_stop)


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_train_notebook_end_to_end(trained: Trained) -> None:
    family_dir = trained.storage / "qwen"
    runs = family_dir / "runs"
    assert not trained.complete_after_stop
    assert (family_dir / "runs_complete.json").exists()

    # The first trial was stopped after 1 step, then resumed in the second execution.
    first_trial = runs / "qwen-A-s0-lr1e-03"
    assert [line["step"] for line in _lines(first_trial / "metrics.jsonl")] == [0, 1]
    assert len(json.loads((first_trial / "environment.json").read_text(encoding="utf-8"))) == 2

    decisions = family_dir / "decisions"
    table_sha256 = json.loads((family_dir / "examples" / "provenance.json").read_text(encoding="utf-8"))["table_sha256"]
    smoke = json.loads((decisions / "smoke.json").read_text(encoding="utf-8"))
    assert smoke["stop_resume_ok"] and smoke["measure_steps"] == 2
    assert smoke["table_sha256"] == table_sha256
    winners = {}
    for arm in ARMS:
        decision = json.loads((decisions / f"search_{arm}.json").read_text(encoding="utf-8"))
        assert decision["arm"] == arm and decision["winner"] is not None
        # With 2 steps of a 30-step warm-up the largest learning rate lowers the NLL most, so the
        # top of the grid wins and the extra trial runs; its NLL margins are about 0.005 nats.
        assert decision["extra_trial"] == 3.0e-2
        assert set(decision["nll"]) == {"1e-03", "3e-03", "1e-02", "3e-02"}
        assert (runs / f"qwen-{arm}-s0-lr3e-02" / "finished.json").exists()
        winners[arm] = decision["winner"]
    budget = json.loads((decisions / "budget.json").read_text(encoding="utf-8"))
    assert budget["E"] == 24  # the pass cap: 2 passes x 12 train anchors
    assert budget["table_sha256"] == table_sha256
    assert (budget["n_runs"], budget["n_anchors"], budget["minimum"]) == (6, 12, 8)
    trial_seconds = sum(json.loads((folder / "finished.json").read_text(encoding="utf-8"))["elapsed_seconds"]
                        for folder in runs.glob("qwen-*-s0-lr*"))
    assert budget["hours_used"] == pytest.approx(smoke["elapsed_hours"] + trial_seconds / 3600)

    for arm in ARMS:
        for seed in SEEDS:
            run = runs / f"qwen-{arm}-s{seed}"
            finished = json.loads((run / "finished.json").read_text(encoding="utf-8"))
            assert (finished["steps"], finished["examples_seen"]) == (6, 24)
            assert [line["step"] for line in _lines(run / "metrics.jsonl")] == list(range(6))
            assert (run / "final" / "adapter_sha256.txt").exists()
        # The seed-0 run continued its winning trial: it holds the trial's two steps and its check.
        main = runs / f"qwen-{arm}-s0"
        trial = runs / f"qwen-{arm}-s0-lr{winners[arm]:.0e}"
        spec = json.loads((main / "config.json").read_text(encoding="utf-8"))["spec"]
        assert spec["continues_from"] == trial.name and spec["lr"] == winners[arm]
        assert _lines(main / "metrics.jsonl")[:2] == _lines(trial / "metrics.jsonl")
        assert _lines(main / "validation.jsonl")[0] == _lines(trial / "validation.jsonl")[0]

    complete = json.loads((family_dir / "runs_complete.json").read_text(encoding="utf-8"))
    assert complete["runs"] == [f"qwen-{arm}-s{seed}" for seed in SEEDS for arm in ARMS]
    assert (complete["unfinished"], complete["budget_exhausted"]) == ([], False)
    assert (complete["E"], complete["table_sha256"]) == (24, table_sha256)

    # A third execution after completion only reads back: no decision or completion file changes.
    written = [*sorted(decisions.glob("*.json")), family_dir / "runs_complete.json"]
    before = {path: path.read_bytes() for path in written}
    execute_notebook(NOTEBOOKS / "02_train.ipynb", trained.replacements)
    assert {path: path.read_bytes() for path in written} == before
    assert sorted(decisions.glob("*.json")) == written[:-1]


def test_train_notebook_with_the_budget_exhausted_lists_the_unfinished_runs(trained: Trained, tmp_path: Path) -> None:
    # A copy of the trained storage in which the last main run did not finish before the budget ran out.
    storage = tmp_path / "storage"
    shutil.copytree(trained.storage, storage, ignore=shutil.ignore_patterns("scoring", "scoring_complete.json"))
    family_dir = storage / "qwen"
    trained_complete = json.loads((family_dir / "runs_complete.json").read_text(encoding="utf-8"))
    (family_dir / "runs_complete.json").unlink()
    (family_dir / "runs" / "qwen-B-s2" / "finished.json").unlink()

    execute_notebook(NOTEBOOKS / "02_train.ipynb", {
        **trained.replacements,
        STORAGE_LINE: f"STORAGE_ROOT = Path({storage.as_posix()!r})",
        LOCAL_LINE: f"LOCAL_ROOT = Path({(tmp_path / 'local').as_posix()!r})",
        "TRAINING_STOPPED = os.environ.get(\"NEP_TRAINING_STOPPED\") == \"1\"": "TRAINING_STOPPED = True",
    })

    complete = json.loads((family_dir / "runs_complete.json").read_text(encoding="utf-8"))
    assert complete == {
        "runs": ["qwen-A-s0", "qwen-B-s0", "qwen-A-s1", "qwen-B-s1", "qwen-A-s2"],
        "unfinished": ["qwen-B-s2"],
        "budget_exhausted": True,
        "E": 24,
        "commit": trained_complete["commit"],
        "table_sha256": trained_complete["table_sha256"],
    }
    assert not (family_dir / "runs" / "qwen-B-s2" / "finished.json").exists()  # nothing more was trained
    assert not (tmp_path / "local").exists()


def test_train_and_score_notebooks_refuse_other_example_settings(trained: Trained, tmp_path: Path) -> None:
    # The scoring inference config now has another output budget than the table was built with.
    inference = yaml.safe_load(trained.inference_path.read_text(encoding="utf-8"))
    inference["max_new_tokens"] = 100
    inference_path = tmp_path / "inference_other.yaml"
    inference_path.write_text(yaml.safe_dump(inference, sort_keys=False), encoding="utf-8")
    family = yaml.safe_load(trained.config_path.read_text(encoding="utf-8"))
    family["scoring_inference_config"] = inference_path.as_posix()
    config_path = tmp_path / "family_other.yaml"
    config_path.write_text(yaml.safe_dump(family, sort_keys=False), encoding="utf-8")
    config_line = f"FAMILY_CONFIG = Path({config_path.as_posix()!r})"

    # Both notebooks stop before they write anything.
    with pytest.raises(CellExecutionError, match="training and scoring must use one prompt"):
        execute_notebook(NOTEBOOKS / "02_train.ipynb", {
            **trained.replacements, CONFIG_LINE: config_line,
            LOCAL_LINE: f"LOCAL_ROOT = Path({(tmp_path / 'local').as_posix()!r})"})
    repo = _settings_repo(tmp_path)
    with pytest.raises(CellExecutionError, match="scoring must use the training prompt"):
        execute_notebook(NOTEBOOKS / "03_score.ipynb", {
            STORAGE_LINE: f"STORAGE_ROOT = Path({trained.storage.as_posix()!r})",
            CONFIG_LINE: config_line,
            SETTINGS_PATH_LINE: f"SCORING_SETTINGS_PATH = Path({(repo / 'scoring.yaml').as_posix()!r})",
            SETTINGS_REPO_LINE: f"SCORING_SETTINGS_REPO = Path({repo.as_posix()!r})",
        })


def _settings_repo(root: Path) -> Path:
    """Commits a scoring.yaml with the four deferred settings set into a new git repository."""
    repo = root / "settings_repo"
    repo.mkdir()
    text = (REPO / "training/configs/scoring.yaml").read_text(encoding="utf-8")
    for old, new in (("primary_trajectory_metric: null", "primary_trajectory_metric: stable_f1_k4"),
                     ("primary_end_state_metric: null", "primary_end_state_metric: edit_f1"),
                     ("min_follow_up: null", "min_follow_up: 2"),
                     ("subset_rule: null", "subset_rule: per_developer"),
                     ("timing_examples: 100", "timing_examples: 2")):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (repo / "scoring.yaml").write_text(text, encoding="utf-8")
    git = ["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    for args in (["init", "-q"], ["add", "scoring.yaml"], ["commit", "-q", "-m", "settings"]):
        subprocess.run([*git, *args], check=True, capture_output=True)
    return repo


def test_score_notebook_end_to_end(trained: Trained, tmp_path: Path) -> None:
    repo = _settings_repo(tmp_path)
    replacements = {
        STORAGE_LINE: f"STORAGE_ROOT = Path({trained.storage.as_posix()!r})",
        CONFIG_LINE: f"FAMILY_CONFIG = Path({trained.config_path.as_posix()!r})",
        SETTINGS_PATH_LINE: f"SCORING_SETTINGS_PATH = Path({(repo / 'scoring.yaml').as_posix()!r})",
        SETTINGS_REPO_LINE: f"SCORING_SETTINGS_REPO = Path({repo.as_posix()!r})",
    }
    execute_notebook(NOTEBOOKS / "03_score.ipynb", replacements)

    family_dir = trained.storage / "qwen"
    scoring = family_dir / "scoring"
    test_ids = json.loads((scoring / "test_examples.json").read_text(encoding="utf-8"))
    assert test_ids == ["e4:0", "e4:1", "e4:2"]  # the test anchors observed at h = 2
    plan = json.loads((scoring / "scoring_plan.json").read_text(encoding="utf-8"))
    assert plan["fits"] and plan["n_models"] == 7 and plan["n_scored_examples"] == 3
    assert plan["timing_seed"] == 0 and plan["timing_failed_records"] == 0
    assert len(plan["timing_example_ids"]) == 2 and set(plan["timing_example_ids"]) <= set(test_ids)
    timing_config = yaml.safe_load((scoring / "runs" / "qwen-timing" / "run_config.yaml").read_text(encoding="utf-8"))
    assert timing_config["condition_id"] == "qwen-timing"
    assert timing_config["model"]["adapter_sha256"] is None
    assert json.loads((scoring / "scored_examples.json").read_text(encoding="utf-8")) == test_ids
    assert plan["settings_commit"] == subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                                     capture_output=True, text=True, check=True).stdout.strip()

    names = ["base"] + [f"{arm}-s{seed}" for seed in SEEDS for arm in ARMS]
    generated = {}  # model name -> {example ID: generated token ids}
    for name in names:
        run_dir = scoring / "runs" / f"qwen-{name}"
        [scored] = list((scoring / "scored" / f"qwen-{name}").glob("*/scoring_metadata.json"))
        assert json.loads(scored.read_text(encoding="utf-8"))["n_scheduled"] == 3
        run_config = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
        assert run_config["condition_id"] == f"qwen-{name}"
        records = [r for path in (run_dir / "observations").glob("*.jsonl") for r in _lines(path)]
        assert {r["status"] for r in records} == {"completed"}  # every example went through the generator
        generated[name] = {r["example_id"]: r["generated_token_ids"] for r in records}
        if name == "base":
            assert run_config["model"]["adapter_sha256"] is None
        else:
            final = family_dir / "runs" / f"qwen-{name}" / "final"
            assert run_config["model"]["adapter_sha256"] == (final / "adapter_sha256.txt").read_text(encoding="utf-8")
            assert Path(run_config["model"]["adapter_path"]) == final / "adapter"
    # Every trained adapter loads and changes the model: its greedy outputs differ from the base
    # model's on at least one of the same examples. A no-op adapter would give the base outputs.
    for name in names[1:]:
        assert generated[name].keys() == generated["base"].keys() == set(test_ids)
        assert generated[name] != generated["base"], f"{name} generates exactly what the base model does"
    complete = json.loads((family_dir / "scoring_complete.json").read_text(encoding="utf-8"))
    assert complete["models"] == names

    # A second execution finds every model scored and changes nothing.
    scored_before = sorted(scoring.glob("scored/*/*"))
    execute_notebook(NOTEBOOKS / "03_score.ipynb", replacements)
    assert sorted(scoring.glob("scored/*/*")) == scored_before

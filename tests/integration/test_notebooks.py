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

import json
import shutil
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pandas as pd
import pytest
import yaml
from nbclient.exceptions import CellExecutionError

from notebooks import execute_notebook
from nep_eval.inference.run_dir import load_run
from nep_eval.metrics.registry import METRICS, resolve_params
from nep_eval.scoring.resolve import resolve_items
from nep_eval.store import read_jsonl, read_observations

REPO = Path(__file__).resolve().parents[2]
CI_ROOT = REPO / "outputs" / "ci"
RUNS = CI_ROOT / "drive" / "runs"
INFERENCE_NB = REPO / "evaluation" / "notebooks" / "inference.ipynb"
SCORING_NB = REPO / "evaluation" / "notebooks" / "scoring_v1.ipynb"
SCORED = CI_ROOT / "drive" / "scored"
EXPECTED = yaml.safe_load((REPO / "tests" / "fixtures" / "expected_scores.yaml").read_text(encoding="utf-8"))
EXPECTED_POOLED_CAP3 = {
    output: value for group in EXPECTED["conditions"]["cap3"]["pooled"].values() for output, value in group.items()}
EXPECTED_POOLED_NO_CHANGE = {
    output: value for group in EXPECTED["conditions"]["no_change"]["pooled"].values() for output, value in group.items()}

# Hand-scored pooled key -> (metric name in the scoring config, pooled output name).
POOLED_MAP = {
    "em_h1": ("em_h1", "exact_match"),
    "em_h1_valid_only": ("em_h1", "exact_match_valid_only"),
    "em_h2": ("em_h2", "exact_match"),
    "em_h2_valid_only": ("em_h2", "exact_match_valid_only"),
    "jaccard_macro": ("line_jaccard", "jaccard_macro"),
    "edit_precision": ("edit_f1", "edit_precision"),
    "edit_recall": ("edit_f1", "edit_recall"),
    "edit_f1": ("edit_f1", "edit_f1"),
    "fir": ("fir", "fir"),
    "no_edit_prevalence": ("fir", "no_edit_prevalence"),
    "work_reduction": ("work_reduction", "work_reduction"),
}
# Hand-scored per-example field -> (metric name, evidence column).
EXAMPLE_MAP = {
    "match_credit": ("edit_f1", "match_credit"),
    "n_pred_blocks": ("edit_f1", "n_pred_blocks"),
    "n_ref_blocks": ("edit_f1", "n_ref_blocks"),
    "work_needed": ("work_reduction", "work_needed"),
    "work_remaining": ("work_reduction", "work_remaining"),
    "jaccard": ("line_jaccard", "jaccard"),
    "em_h1": ("em_h1", "em"),
    "em_h2": ("em_h2", "em"),
}


@pytest.fixture(scope="session")
def ci_outputs() -> Path:
    """Executes the notebooks on the CI fixture and returns REPO/outputs/ci.

    1. inference.ipynb with its defaults: run ci_cap3 on one cpu device.
    2. inference.ipynb again: a resume of the finished run, which must
       generate nothing.
    3. inference.ipynb as run ci_cap3_2w on two cpu devices, which uses
       spawned worker processes.
    4. scoring_v1.ipynb on ci_cap3 with the model predictions.
    5. scoring_v1.ipynb on ci_cap3 with the no-change baseline.
    6. scoring_v1.ipynb on ci_cap3_2w with the model predictions.
    """
    if CI_ROOT.exists():
        shutil.rmtree(CI_ROOT)  # no ignore_errors: a failed delete must stop the tests
    execute_notebook(INFERENCE_NB)
    execute_notebook(INFERENCE_NB)
    execute_notebook(INFERENCE_NB, {'RUN_ID = "ci_cap3"': 'RUN_ID = "ci_cap3_2w"',
                                    'OVERRIDES = {}': 'OVERRIDES = {"devices": ["cpu", "cpu"]}'})
    # 4. scoring_v1.ipynb with its defaults: ci_cap3 scored with the model predictions.
    execute_notebook(SCORING_NB)
    # 5. The same run scored with the no-change baseline.
    execute_notebook(SCORING_NB, {"scoring/example.yaml": "scoring/no_change.yaml"})
    # 6. The two-device run scored with the model predictions.
    execute_notebook(SCORING_NB, {'RUN_ID = "ci_cap3"': 'RUN_ID = "ci_cap3_2w"'})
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


def scored_dir(run_id: str, predictions: str) -> Path:
    """Finds the scored folder of a run whose metadata says it used the given predictions."""
    matches = [d for d in (SCORED / run_id).iterdir()
               if json.loads((d / "scoring_metadata.json").read_text(encoding="utf-8"))["predictions"] == predictions]
    assert len(matches) == 1, f"expected one {predictions} scoring of {run_id}, found {matches}"
    return matches[0]


def pooled(scored: Path, name: str) -> dict:
    """Pools the saved evidence table of one metric with the registry, with the metric's saved params."""
    identity = json.loads((scored / "scoring_metadata.json").read_text(encoding="utf-8"))["identity"]
    entry = next(m for m in identity["metrics"] if m["name"] == name)
    params = resolve_params(METRICS[entry["key"]], entry["params"])
    return METRICS[entry["key"]].pool(pd.read_parquet(scored / "evidence" / f"{name}.parquet"), params)


def check_pooled(scored: Path, expected: dict) -> None:
    """Compares the registry's pooled values of a scored folder with the hand-derived ones."""
    for field, (name, output) in POOLED_MAP.items():
        got, hand = pooled(scored, name)[output], expected[field]
        if hand["value"] is None:
            assert got.value is None, f"{field}: hand value is unavailable, got {got.value}"
        else:
            assert got.value == pytest.approx(float(Fraction(hand["value"]))), field
        assert got.n_eligible == hand["n_eligible"], field


def test_scoring_matches_hand_scores(ci_outputs: Path) -> None:
    """Pooled values and every per-example field equal the hand-derived expected_scores.yaml."""
    d = scored_dir("ci_cap3", predictions="model")
    check_pooled(d, EXPECTED_POOLED_CAP3)
    examples = pd.read_parquet(d / "examples.parquet").set_index("example_id")
    hand_examples = EXPECTED["conditions"]["cap3"]["examples"]
    assert set(examples.index) == set(hand_examples)
    evidence = {name: pd.read_parquet(d / "evidence" / f"{name}.parquet").set_index("example_id")
                for name in {name for name, _ in EXAMPLE_MAP.values()}}
    for example_id, hand in hand_examples.items():
        for column in ("generation_status", "parse_status", "parse_reason"):
            assert examples.loc[example_id, column] == hand[column] or (
                hand[column] is None and pd.isna(examples.loc[example_id, column])), (example_id, column)
        for field, (name, column) in EXAMPLE_MAP.items():
            got = evidence[name].loc[example_id, column]
            if hand[field] is None:
                assert pd.isna(got), (example_id, field, got)
            else:
                assert float(got) == pytest.approx(float(Fraction(str(hand[field])))), (example_id, field)
        assert evidence["em_h2"].loc[example_id, "status"] == ("ok" if hand["em_h2_status"] == "ok" else "censored")


def test_no_change_matches_hand_scores(ci_outputs: Path) -> None:
    """The baseline's pooled values equal the hand-derived ones, and its rows are marked baseline."""
    d = scored_dir("ci_cap3", predictions="no_change")
    check_pooled(d, EXPECTED_POOLED_NO_CHANGE)
    for field, (name, output) in (("em_h1", ("em_h1", "exact_match")), ("em_h1_valid_only", ("em_h1", "exact_match_valid_only")),
                                  ("em_h2", ("em_h2", "exact_match")), ("em_h2_valid_only", ("em_h2", "exact_match_valid_only"))):
        assert pooled(d, name)[output].value == pytest.approx(float(Fraction(EXPECTED_POOLED_NO_CHANGE[field]["value"])))
    examples = pd.read_parquet(d / "examples.parquet")
    assert set(examples["generation_status"]) == {"baseline"}
    assert set(examples["condition_id"]) == {"no_change"}


def test_two_device_run_scores_like_single_device(ci_outputs: Path) -> None:
    """The two-device run, scored, gives the same pooled values as the single-device run."""
    check_pooled(scored_dir("ci_cap3_2w", predictions="model"), EXPECTED_POOLED_CAP3)


def test_scoring_metadata_schema(ci_outputs: Path) -> None:
    """scoring_metadata.json has exactly the agreed keys, with counts taken from the examples table."""
    d = scored_dir("ci_cap3", predictions="model")
    meta = json.loads((d / "scoring_metadata.json").read_text(encoding="utf-8"))
    assert set(meta) == {
        "scoring_id", "notebook_version", "run_id", "predictions", "created_utc", "condition_id", "identity",
        "dataset_sha", "schedule_hash", "n_scheduled", "generation_counts", "parse_counts", "n_valid",
        "n_missing", "coverage", "run", "provenance", "environment"}
    assert meta["scoring_id"] == d.name and meta["notebook_version"] == "scoring_v1"
    assert meta["condition_id"] == "cap3" == meta["run"]["condition_id"]
    assert meta["generation_counts"] == {"completed": 16, "failed": 1, "skipped": 1}
    assert meta["n_scheduled"] == 18 and meta["n_valid"] == 14 and meta["n_missing"] == 0
    assert meta["coverage"] == pytest.approx(14 / 18)
    baseline = json.loads((scored_dir("ci_cap3", "no_change") / "scoring_metadata.json").read_text(encoding="utf-8"))
    assert baseline["condition_id"] == "no_change" and baseline["run"]["condition_id"] == "cap3"
    assert baseline["generation_counts"] == {"baseline": 18} and baseline["coverage"] == 1.0


def test_scored_folder_split(ci_outputs: Path) -> None:
    """Only texts.parquet holds code; examples and evidence tables hold none."""
    d = scored_dir("ci_cap3", predictions="model")
    assert set(pd.read_parquet(d / "texts.parquet").columns) == {"example_id", "prompt_text", "raw_output", "predicted"}
    for f in [d / "examples.parquet", *(d / "evidence").glob("*.parquet")]:
        assert not {"prompt_text", "raw_output", "predicted"} & set(pd.read_parquet(f).columns)


def test_rescoring_refuses_overwrite(ci_outputs: Path) -> None:
    """Scoring the same run with the same config again stops, and the folder stays."""
    # The pattern needs a real scoring ID: the cell's source text, which the error also
    # shows, writes "{scored_dir} already exists" and cannot match it.
    with pytest.raises(CellExecutionError, match=r"scoring_v1-[0-9a-f]{8} already exists"):
        execute_notebook(SCORING_NB)


def test_incomplete_run_refused(ci_outputs: Path) -> None:
    """A model scoring of a run with unfinished work stops and names allow_incomplete_run."""
    incomplete = RUNS / "ci_incomplete"
    shutil.copytree(RUNS / "ci_cap3", incomplete)
    for path in (incomplete / "observations").glob("*.jsonl"):
        path.unlink()
    # "of run ci_incomplete still need" appears only in the raised message, not in the cell's source.
    with pytest.raises(CellExecutionError, match=r"(?s)of run ci_incomplete still need generation.*allow_incomplete_run"):
        execute_notebook(SCORING_NB, {'RUN_ID = "ci_cap3"': 'RUN_ID = "ci_incomplete"'})

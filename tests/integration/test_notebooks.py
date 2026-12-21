"""End-to-end tests: the notebooks executed headless on the CI fixture with the dummy model (design 8).

The session fixture ci_outputs executes the notebooks once per test session,
in pipeline order, with their committed default settings. Those defaults
write only under the gitignored REPO/outputs/ci/.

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

import nbformat
import pandas as pd
import pytest
import yaml
from nbclient.exceptions import CellExecutionError

from notebooks import execute_notebook
from nep_assess.stats.inference import power_normal
from nep_eval.data import load_trajectories
from nep_eval.inference.run_dir import load_run
from nep_eval.metrics.registry import METRICS, resolve_params
from nep_eval.scoring.resolve import resolve_items
from nep_eval.store import append_records, read_jsonl, read_observations

REPO = Path(__file__).resolve().parents[2]
CI_ROOT = REPO / "outputs" / "ci"
RUNS = CI_ROOT / "drive" / "runs"
INFERENCE_NB = REPO / "evaluation" / "notebooks" / "inference.ipynb"
SCORING_NB = REPO / "evaluation" / "notebooks" / "scoring_v1.ipynb"
ANALYSIS_NB = REPO / "evaluation" / "notebooks" / "analysis_v1.ipynb"
CASES_NB = REPO / "evaluation" / "notebooks" / "cases.ipynb"
SCORED = CI_ROOT / "drive" / "scored"
ANALYSIS = CI_ROOT / "analysis" / "ci"
FIXTURE = REPO / "tests" / "fixtures" / "trajectories.jsonl"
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
    "stable_precision": ("stable_f1_k3", "stable_precision"),
    "stable_recall": ("stable_f1_k3", "stable_recall"),
    "stable_f1": ("stable_f1_k3", "stable_f1"),
    "stable_reference_prevalence": ("stable_f1_k3", "stable_reference_prevalence"),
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
    "n_stable_ref_k3": ("stable_f1_k3", "n_stable_ref"),
    "match_credit_stable_k3": ("stable_f1_k3", "match_credit"),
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
    7. analysis_v1.ipynb over the three scored folders, with 200 bootstrap
       replicates instead of 2000 to keep the test fast, and a smallest effect
       of interest for exact match, so power at SESOI is computed (and meets
       SE = 0 on the identical pair). Its executed copy is saved in the
       analysis folder, as a person would save it.
    8. cases.ipynb on one example of ci_cap3. Its outputs hold code, so the
       executed copy stays in memory and is never written.
    """
    if CI_ROOT.exists():
        shutil.rmtree(CI_ROOT)  # no ignore_errors: a failed delete must stop the tests
    execute_notebook(INFERENCE_NB)
    execute_notebook(INFERENCE_NB)
    execute_notebook(INFERENCE_NB, {'else "ci_cap3"': 'else "ci_cap3_2w"',
                                    'OVERRIDES = {}': 'OVERRIDES = {"devices": ["cpu", "cpu"]}'})
    # 4. scoring_v1.ipynb with its defaults: ci_cap3 scored with the model predictions.
    execute_notebook(SCORING_NB)
    # 5. The same run scored with the no-change baseline.
    execute_notebook(SCORING_NB, {"scoring/example.yaml": "scoring/no_change.yaml"})
    # 6. The two-device run scored with the model predictions.
    execute_notebook(SCORING_NB, {'RUN_ID = "ci_cap3"': 'RUN_ID = "ci_cap3_2w"'})
    # 7. The analysis of the three scored folders, written to outputs/ci/analysis/ci.
    executed = execute_notebook(ANALYSIS_NB, {"N_REPLICATES = 2000": "N_REPLICATES = 200",
                                              "SESOI = {}": 'SESOI = {"em_h1": 0.1}'})
    nbformat.write(executed, ANALYSIS / "analysis.ipynb")
    # 8. The cases notebook with its defaults. It writes no file.
    execute_notebook(CASES_NB)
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


def test_inference_notebook_with_example_list(tmp_path: Path) -> None:
    """A config naming an example list schedules only those examples, in schedule order."""
    ids = ["t1:0", "t2:1", "t3:0"]
    ids_path = tmp_path / "example_ids.json"
    ids_path.write_text(json.dumps(ids), encoding="utf-8")
    ci_yaml = (REPO / "evaluation" / "configs" / "inference" / "ci.yaml").read_text(encoding="utf-8")
    config_path = tmp_path / "ids.yaml"
    config_path.write_text(ci_yaml + f"example_ids_path: {json.dumps(str(ids_path))}\n", encoding="utf-8")
    drive = tmp_path / "drive"
    execute_notebook(INFERENCE_NB, {
        'CONFIG_PATH = REPO / "evaluation/configs/inference/ci.yaml"': f"CONFIG_PATH = Path({str(config_path)!r})",
        'RUN_ID = None if IN_COLAB else "ci_cap3"': 'RUN_ID = "ci_ids"',
        'DRIVE_ROOT = REPO / "outputs/ci/drive"': f"DRIVE_ROOT = Path({str(drive)!r})",
    })
    schedule = load_run(drive / "runs" / "ci_ids")[2]
    assert [item.example_id for item in schedule] == ids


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
        assert evidence["stable_f1_k3"].loc[example_id, "status"] == hand["stable_k3_status"], (example_id, "stable_k3_status")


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
        "n_missing", "max_attempts_used", "coverage", "run", "provenance", "environment"}
    assert meta["scoring_id"] == d.name and meta["notebook_version"] == "scoring_v1"
    assert meta["condition_id"] == "cap3" == meta["run"]["condition_id"]
    assert meta["generation_counts"] == {"completed": 16, "failed": 1, "skipped": 1}
    assert meta["n_scheduled"] == 18 and meta["n_valid"] == 14 and meta["n_missing"] == 0
    assert meta["coverage"] == pytest.approx(14 / 18)
    assert meta["max_attempts_used"] == 2  # the last session's max_attempts, used by the completeness check
    baseline = json.loads((scored_dir("ci_cap3", "no_change") / "scoring_metadata.json").read_text(encoding="utf-8"))
    assert baseline["condition_id"] == "no_change" and baseline["run"]["condition_id"] == "cap3"
    assert baseline["generation_counts"] == {"baseline": 18} and baseline["coverage"] == 1.0
    assert baseline["max_attempts_used"] is None  # the baseline does not apply the completeness check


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


def test_completeness_check_uses_the_last_session(ci_outputs: Path) -> None:
    """The completeness check uses max_attempts of the last session in sessions.jsonl, not of run_config.yaml.

    t4:2 failed max_attempts = 2 times, so under run_config.yaml (2) the run
    is finished. A later session that raised max_attempts to 3 would retry
    t4:2, so under the last session's setting one key still needs generation.
    """
    raised = RUNS / "ci_raised_attempts"
    shutil.copytree(RUNS / "ci_cap3", raised)
    sessions, _ = read_jsonl(raised / "sessions.jsonl")
    append_records(raised / "sessions.jsonl", [{**sessions[-1], "session_id": "20261214T100000-abcd", "max_attempts": 3}])
    # "of run ci_raised_attempts still need" appears only in the raised message, not in the cell's source.
    with pytest.raises(CellExecutionError, match=r"1 scheduled keys of run ci_raised_attempts still need generation"):
        execute_notebook(SCORING_NB, {'RUN_ID = "ci_cap3"': 'RUN_ID = "ci_raised_attempts"'})


TABLES = {"coverage", "population_counts", "pooled_scores", "pooled_common_support", "breakdown_language",
          "breakdown_context_length", "breakdown_work_bin", "performance", "rankings", "condition_intervals",
          "paired_differences", "ranking_flips", "power_mde", "mde_projection"}
# The exact columns of the inferential tables (the Task 12 brief).
TABLE_COLUMNS = {
    "paired_differences": ["label_a", "label_b", "metric_name", "n_common", "n_excluded_not_valid_a",
                           "n_excluded_not_valid_b", "estimate_diff", "lower", "upper", "undefined_share",
                           "status", "reason", "p", "p_holm", "resolved"],
    "ranking_flips": ["label_a", "label_b", "conventional", "novel", "delta_c", "delta_n", "resolved_c",
                      "resolved_n", "point_flip", "class", "flip_support", "delta_c_common_support",
                      "n_common_support", "population_driven"],
    "power_mde": ["label_a", "label_b", "metric_name", "se", "mde_nominal", "mde_bonferroni", "power_at_sesoi",
                  "design_effect", "design_effect_reason"],
    "mde_projection": ["label_a", "label_b", "metric_name", "n_clusters", "se", "mde"],
    "condition_intervals": ["label", "metric_name", "estimate", "lower", "upper", "undefined_share", "status",
                            "reason"],
}
FLIP_CLASSES = {"confirmed flip", "agreement", "resolved under c only", "resolved under n only", "neither resolved"}
TESTED = ["em_h1", "edit_f1", "stable_f1_k3", "future_at_w", "durability", "rollback_at_h"]


def analysis_table(name: str) -> pd.DataFrame:
    """Reads one table that the analysis notebook wrote."""
    return pd.read_csv(ANALYSIS / "tables" / f"{name}.csv")


def pair_rows(table: pd.DataFrame, a: str, b: str) -> tuple[pd.DataFrame, int]:
    """The rows of the pair of labels a and b, stored in either order.

    The pair order follows the selection order, which depends on scoring IDs
    (hashes). Returns the rows and the sign that orients a difference as a - b:
    1 when the rows are stored as (a, b), -1 when stored as (b, a).
    """
    forward = table[(table["label_a"] == a) & (table["label_b"] == b)]
    backward = table[(table["label_a"] == b) & (table["label_b"] == a)]
    assert (len(forward) > 0) != (len(backward) > 0), f"expected the pair ({a}, {b}) in exactly one order"
    return (forward, 1) if len(forward) else (backward, -1)


def test_analysis_outputs(ci_outputs: Path) -> None:
    """The analysis folder holds every table, the settings, selection, metadata and figures."""
    assert {p.stem for p in (ANALYSIS / "tables").glob("*.csv")} == TABLES
    assert {"settings.json", "selection.csv", "metadata.json"} <= {p.name for p in ANALYSIS.iterdir()}
    assert any((ANALYSIS / "figures").glob("*.png"))
    settings = json.loads((ANALYSIS / "settings.json").read_text(encoding="utf-8"))
    assert settings["N_REPLICATES"] == 200  # the test's replacement reached the notebook
    assert len(pd.read_csv(ANALYSIS / "selection.csv")) == 3
    metadata = json.loads((ANALYSIS / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["notebook_version"] == "analysis_v1"
    for name, columns in TABLE_COLUMNS.items():
        assert list(analysis_table(name).columns) == columns, name


def test_analysis_outputs_hold_no_home_path(ci_outputs: Path) -> None:
    """Analysis outputs may be committed, so no file names the local home folder.

    The home folder is searched as written by Windows, with forward slashes,
    and as escaped inside a JSON string.
    """
    home = str(Path.home())
    forms = {home, Path.home().as_posix(), json.dumps(home)[1:-1]}
    for path in sorted(p for p in ANALYSIS.rglob("*") if p.is_file()):
        content = path.read_bytes()
        found = [form for form in forms if form.encode("utf-8") in content]
        assert not found, f"{path.relative_to(ANALYSIS)} holds {found}"


def test_identical_runs_differ_by_zero(ci_outputs: Path) -> None:
    """ci_cap3 and ci_cap3_2w have identical outputs, so every defined difference and bound is 0."""
    rows, _ = pair_rows(analysis_table("paired_differences"), "ci_cap3", "ci_cap3_2w")
    assert sorted(rows["metric_name"]) == sorted(TESTED)
    defined = rows[rows["estimate_diff"].notna()]
    assert len(defined) > 0
    for column in ("estimate_diff", "lower", "upper"):
        assert (defined[column].dropna() == 0).all(), column
    ok = rows[rows["status"] == "ok"]
    assert len(ok) > 0 and (ok["p"] == 1).all() and not ok["resolved"].any()


def test_power_at_sesoi(ci_outputs: Path) -> None:
    """Power at SESOI is the normal formula where SE > 0, and empty, without a crash, where SE = 0.

    ci_cap3 and ci_cap3_2w are identical, so every replicate difference is 0
    and SE = 0: the normal approximation is degenerate there.
    """
    power = analysis_table("power_mde")
    rows, _ = pair_rows(power, "ci_cap3", "ci_cap3_2w")
    identical_em = rows[rows["metric_name"] == "em_h1"]
    assert identical_em["se"].item() == 0 and pd.isna(identical_em["power_at_sesoi"].item())
    rows, _ = pair_rows(power, "ci_cap3", "no_change")
    em = rows[rows["metric_name"] == "em_h1"]
    se = em["se"].item()
    assert se > 0
    assert em["power_at_sesoi"].item() == pytest.approx(power_normal(0.1, se, 0.05))
    assert power.loc[power["metric_name"] != "em_h1", "power_at_sesoi"].isna().all()  # no SESOI for them


def test_model_vs_baseline_em(ci_outputs: Path) -> None:
    """Exact match at h = 1: the model hits 5 of 18 scheduled examples, the baseline 3, so the difference is 1/9."""
    rows, sign = pair_rows(analysis_table("paired_differences"), "ci_cap3", "no_change")
    em = rows[rows["metric_name"] == "em_h1"]
    assert len(em) == 1
    assert sign * em["estimate_diff"].item() == pytest.approx(1 / 9)
    assert em["n_common"].item() == 18  # a "scheduled" metric pairs every shared example


def test_flip_classes_and_unavailable_rows(ci_outputs: Path) -> None:
    """Every flip has one of the five classes; durability against the baseline is unavailable and not resolved."""
    flips = analysis_table("ranking_flips")
    assert len(flips) == 3 * 2 * 4  # 3 pairs x 2 conventional x 4 novel metrics
    assert set(flips["class"]) <= FLIP_CLASSES
    diffs = analysis_table("paired_differences")
    rows, _ = pair_rows(diffs, "ci_cap3", "no_change")
    durability = rows[rows["metric_name"] == "durability"]
    assert durability["status"].item() == "unavailable"
    assert durability["reason"].item() == "point estimate undefined"
    assert not durability["resolved"].item() and pd.isna(durability["p"].item())
    # Unavailable tests are outside the Holm family: p_holm is given exactly for the ok tests.
    assert (diffs["p_holm"].notna() == (diffs["status"] == "ok")).all()
    flip_rows, _ = pair_rows(flips, "ci_cap3", "no_change")
    with_durability = flip_rows[flip_rows["novel"] == "durability"]
    assert len(with_durability) == 2
    assert not with_durability["resolved_n"].any()
    # An undefined difference gives an undefined point flip, never "no flip".
    assert with_durability["point_flip"].isna().all() and with_durability["population_driven"].isna().all()


def test_single_condition_analysis_skips_the_forest_plot(ci_outputs: Path) -> None:
    """With one selected condition there is no pair: the forest plot is skipped with a note, and no warning is shown.

    An empty plot would make matplotlib warn about identical y limits, and
    the warning text holds a temporary path inside the home folder.
    """
    single = CI_ROOT / "analysis" / "ci_single"
    executed = execute_notebook(ANALYSIS_NB, {
        'ANALYSIS_ID = "ci"': 'ANALYSIS_ID = "ci_single"',
        'SELECT = {"scoring_version": "scoring_v1"}': 'SELECT = {"run_id": "ci_cap3", "predictions": "model"}',
        "N_REPLICATES = 2000": "N_REPLICATES = 200"})
    texts = [output.get("text", "") for cell in executed.cells if cell.cell_type == "code" for output in cell.outputs]
    assert any("there is no forest plot" in text for text in texts)
    assert not any("ylims" in text for text in texts)
    assert len(pd.read_csv(single / "selection.csv")) == 1
    assert not (single / "figures" / "paired_differences.png").exists()
    assert (single / "figures" / "example_values.png").exists()  # Part 4 still draws its figure


def test_analysis_outputs_hold_no_code(ci_outputs: Path) -> None:
    """No line of fixture code (10 characters or more) appears in any analysis table or JSON file."""
    lines = {line.strip() for t in load_trajectories(FIXTURE) for s in t.steps
             for line in s.files[0].content.splitlines() if len(line.strip()) >= 10}
    for f in ANALYSIS.rglob("*"):
        if f.is_file() and f.suffix in {".csv", ".json"}:
            text = f.read_text(encoding="utf-8")
            assert not [line for line in lines if line in text], f.name

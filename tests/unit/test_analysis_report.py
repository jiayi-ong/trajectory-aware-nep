"""Tests for the analysis steps (load, check, score and comparison tables, breakdown,
performance, figures) and case inspection.

Hand-made conditions used by the analysis step tests (see hand_condition):
- Four examples e0..e3 from developers d1, d1, d2, d3. All rows have
  requested_context_cap 2; e1 has context_length_used 1, the others 2, so the
  exact-context IDs are {e0, e2, e3}.
- Arm "cA": all valid. (em_h1, M, |P|, |R|) = e0 (1, 1, 1, 1), e1 (0, 0, 1, 1),
  e2 (1, 0, 0, 0), e3 (0, 0.5, 1, 1).
  em_h1 = 2/4 = 0.5; edit_f1 = 2 * 1.5 / (3 + 3) = 0.5 over 4 valid rows.
- Arm "cB": like cA, except e0 is a miss with M = 0 (em_h1 0) and e3 is invalid.
  em_h1 = 1/4 = 0.25; edit_f1 = 2 * 0 / (2 + 2) = 0 over 3 valid rows.
- Paired up_to, edit_f1 on IDs valid in both {e0, e1, e2}:
  cA = 2 * 1 / (2 + 2) = 0.5, cB = 0, difference 0.5. Exclusions: exact filter 0,
  not valid in cA 0, not valid in cB 1 (e3), ineligible 0.
- Paired up_to, em_h1 on all 4 rows: 0.5 - 0.25 = 0.25. No exclusions (a
  "scheduled" metric counts no not-valid rows).
- Paired up_to, fir: base {e0, e1, e2}, eligible only e2 (|R| = 0), so 2 ineligible.
- Paired exact, edit_f1 on {e0, e2} (exact and valid in both):
  cA = 2 * 1 / (1 + 1) = 1, cB = 0, difference 1.0. Exclusions: exact filter 1
  (e1), not valid in cA 0, not valid in cB 1 (e3), ineligible 0.
- Batches: e0, e1 in batch 0 (latency 2.0), e2, e3 in batch 1 (latency 4.0),
  10 generated tokens per row. tokens/s = 40 / 6, median latency 3.0.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nep_eval.analysis.bootstrap import check_clusters, draw_resamples
from nep_eval.analysis.comparisons import comparison_table
from nep_eval.analysis.conditions import (
    ProcessedCondition,
    check_comparable,
    load_condition,
    load_processed,
)
from nep_eval.analysis.figures import write_histogram, write_stability_figure
from nep_eval.analysis.inspect import show_case
from nep_eval.analysis.scores import score_table
from nep_eval.analysis.specs import MetricSpec, metric_specs
from nep_eval.analysis.tables import breakdown, performance_table, stability_diagnostics
from nep_eval.config import AnalysisConfig, ComparisonConfig, ScoringConfig, save_config
from nep_eval.inference.main import run_inference
from nep_eval.metrics.edit_f1 import pooled_edit
from nep_eval.scoring.main import run_scoring
from test_inference import make_config
from test_scoring import scoring_config

EDIT = MetricSpec("edit", pooled_edit, "valid")
SAME_PROVENANCE = {"dataset_sha": "sha0", "parser_version": "fenced_v1",
                   "diff_version": "diff_v1", "match_version": "match_v1",
                   "retention_version": "retention_v1", "stable_k": 2}


def hand_condition(condition_id: str) -> pd.DataFrame:
    """Builds the examples table of arm cA or cB described in the module docstring."""
    em = [1, 0, 1, 0]
    match = [1.0, 0.0, 0.0, 0.5]
    n_pred = [1, 1, 0, 1]
    valid = [True, True, True, True]
    if condition_id == "cB":
        em[0], match[0] = 0, 0.0
        valid[3] = False
    frame = pd.DataFrame({
        "condition_id": [condition_id] * 4,
        "example_id": ["e0", "e1", "e2", "e3"],
        "developer_id": ["d1", "d1", "d2", "d3"],
        "generation_status": ["completed"] * 4,
        "failure_reason": pd.array([None] * 4, dtype="string"),
        "parse_status": ["valid" if v else "invalid" for v in valid],
        "parse_reason": [None if v else "unterminated" for v in valid],
        "is_valid": valid,
        "em_h1": em,
        "em_h1_status": ["ok"] * 4,
        "jaccard": [1.0, 0.5, 1.0, 0.0],
        "match_credit": match,
        "n_pred_blocks": n_pred,
        "n_ref_blocks": [1, 1, 0, 1],
        "stable_h2_status": ["ok", "ok", "ok", "ok"],
        "n_ref_stable_h2": [1, 0, 0, 1],
        "match_credit_stable_h2": [0.0 if condition_id == "cB" else 1.0, 0.0, 0.0, 0.5],
        "work_needed": [1, 2, 0, 2],
        "work_remaining": [0, 2, 0, 1],
        "requested_context_cap": [2, 2, 2, 2],
        "context_length_used": [2, 1, 2, 2],
        "segment_id": [0, 0, 0, 0],
        "worker_id": [0, 0, 0, 0],
        "batch_id": [0, 0, 1, 1],
        "batch_latency_s": [2.0, 2.0, 4.0, 4.0],
        "generated_token_count": [10, 10, 10, 10],
        "gpu_peak_allocated_bytes": pd.array([None] * 4, dtype="Int64"),
        "gpu_peak_reserved_bytes": pd.array([None] * 4, dtype="Int64"),
    })
    # Invalid rows have null prediction-side values, as scoring writes them.
    for column in ("jaccard", "match_credit", "work_remaining"):
        frame[column] = frame[column].astype("Float64")
        frame.loc[~frame["is_valid"], column] = pd.NA
    frame["n_pred_blocks"] = frame["n_pred_blocks"].astype("Int64")
    frame.loc[~frame["is_valid"], "n_pred_blocks"] = pd.NA
    frame["n_ref_stable_h2"] = frame["n_ref_stable_h2"].astype("Int64")
    frame["match_credit_stable_h2"] = frame["match_credit_stable_h2"].astype("Float64")
    frame.loc[~frame["is_valid"], ["n_ref_stable_h2", "match_credit_stable_h2"]] = pd.NA
    frame.loc[~frame["is_valid"], "stable_h2_status"] = "no_prediction"
    return frame


def write_processed(root: Path, name: str, examples: pd.DataFrame, em_horizons: list[int],
                    num_candidates: int = 1, provenance: dict | None = None) -> Path:
    """Writes a minimal processed directory, and a run dir holding only run_config.yaml.

    provenance.json gets a tag and, unless given, the same dataset and version
    fields for every condition.
    """
    run_dir = root / "runs" / name
    run_dir.mkdir(parents=True)
    save_config(make_config(root, num_candidates=num_candidates), run_dir / "run_config.yaml")
    processed = root / "processed" / name
    processed.mkdir(parents=True)
    examples.to_parquet(processed / "examples.parquet", index=False)
    config = ScoringConfig(processing_id=name, output_root=str(root), run_dir=str(run_dir),
                           dataset_path="unused", predictions="model", parser="fenced_v1",
                           candidate_policy="first", em_horizons=em_horizons)
    save_config(config, processed / "processing_config.yaml")
    if provenance is None:
        provenance = dict(SAME_PROVENANCE)
    (processed / "provenance.json").write_text(json.dumps({"tag": name, **provenance}), encoding="utf-8")
    return processed


def analysis_config(root: Path, processed_dirs: list[Path], **overrides: object) -> AnalysisConfig:
    """Builds an analysis config comparing cA with cB, up-to and exact."""
    config = AnalysisConfig(
        analysis_id="a1", output_root=str(root), processed_dirs=[str(p) for p in processed_dirs],
        cluster_unit="developer_id", n_replicates=20, bootstrap_seed=0, confidence=0.95,
        comparisons=[ComparisonConfig("ab_up_to", "cA", "cB", "up_to"),
                     ComparisonConfig("ab_exact", "cA", "cB", "exact")],
        breakdowns=["context_length_used", "work_bin"], work_bins=[0.0, 1.0, 10.0],
    )
    return dataclasses.replace(config, **overrides)  # type: ignore[arg-type]


def hand_dirs(root: Path) -> list[Path]:
    """Writes the processed dirs of arms cA and cB."""
    return [write_processed(root, "pA", hand_condition("cA"), [1]),
            write_processed(root, "pB", hand_condition("cB"), [1])]


def load_all(processed_dirs: list[Path]) -> list[ProcessedCondition]:
    """Loads every processed dir, as cell 2 of notebooks/03_analysis.ipynb does."""
    return [load_condition(str(processed)) for processed in processed_dirs]


def analyse(config: AnalysisConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs the steps of notebooks/03_analysis.ipynb up to the score and comparison tables.

    These are the notebook's cells 2 to 6: load, check comparability, draw the
    shared resamples, then build both tables.
    """
    loaded = [load_condition(processed) for processed in config.processed_dirs]
    check_comparable(loaded)
    conditions = {condition.condition_id: condition.examples for condition in loaded}
    first = loaded[0].examples
    check_clusters(first, config.cluster_unit)
    clusters = sorted(set(first[config.cluster_unit].astype(str)))
    resamples = draw_resamples(clusters, config.n_replicates, config.bootstrap_seed)
    specs = metric_specs(loaded[0].em_horizons)
    shared = (specs, config.cluster_unit, resamples, config.confidence,
              config.max_undefined_replicate_share, len(clusters))
    return (score_table(conditions, *shared),
            comparison_table(conditions, config.comparisons, *shared))


def test_breakdown_counts() -> None:
    """Rows with context_length_used 2 (three) and 1 (one) form two groups."""
    frame = hand_condition("cB")
    out = breakdown(frame, "context_length_used", [EDIT])
    f1 = out[out["metric"] == "edit_f1"].set_index("context_length_used")
    assert f1.loc[2, "n_rows"] == 3
    assert f1.loc[1, "n_rows"] == 1
    # Group 2 is e0, e2, e3 with e3 invalid: coverage 2/3, F1 = 2*0/(1+1) = 0.
    assert f1.loc[2, "coverage"] == pytest.approx(2 / 3)
    assert f1.loc[2, "n_eligible"] == 2
    assert f1.loc[2, "value"] == 0.0
    # Group 1 is e1 alone: F1 = 0 / (1 + 1) = 0 with one eligible row.
    assert f1.loc[1, "n_eligible"] == 1
    assert set(out["metric"]) == {"edit_precision", "edit_recall", "edit_f1"}


def test_breakdown_work_bins() -> None:
    """work_needed [1, 2, 0, 2] in bins [0, 1), [1, 10) gives 1 and 3 rows."""
    out = breakdown(hand_condition("cA"), "work_bin", [EDIT], work_bins=[0.0, 1.0, 10.0])
    f1 = out[out["metric"] == "edit_f1"]
    assert dict(zip(f1["work_bin"].astype(str), f1["n_rows"])) == {"[0.0, 1.0)": 1, "[1.0, 10.0)": 3}
    with pytest.raises(AssertionError, match="work_bins"):
        breakdown(hand_condition("cA"), "work_bin", [EDIT])


def test_breakdown_missing_column_raises() -> None:
    """A breakdown column absent from the examples table raises."""
    with pytest.raises(ValueError, match="language"):
        breakdown(hand_condition("cA"), "language", [EDIT])


def test_performance_dedupes_batches() -> None:
    """Two rows of one batch (latency 2.0, 10 tokens each) give 20 / 2.0 tokens/s."""
    frame = pd.DataFrame({
        "condition_id": ["c1", "c1", "no_change"],
        "generation_status": ["completed", "completed", "baseline"],
        "segment_id": pd.array([0, 0, None], dtype="Int64"),
        "worker_id": pd.array([0, 0, None], dtype="Int64"),
        "batch_id": pd.array([0, 0, None], dtype="Int64"),
        "batch_latency_s": pd.array([2.0, 2.0, None], dtype="Float64"),
        "generated_token_count": pd.array([10, 10, None], dtype="Int64"),
        "gpu_peak_allocated_bytes": pd.array([5, 7, None], dtype="Int64"),
        "gpu_peak_reserved_bytes": pd.array([None, None, None], dtype="Int64"),
    })
    out = performance_table(frame, {"c1": 1})
    assert list(out["condition_id"]) == ["c1"]  # the baseline is excluded
    row = out.iloc[0]
    assert (row["status"], row["reason"]) == ("ok", None)
    assert row["n_batches"] == 1
    assert row["median_batch_latency_s"] == 2.0
    assert row["generated_tokens_per_s"] == 20 / 2.0
    assert row["examples_per_s"] == 2 / 2.0
    assert row["max_gpu_peak_allocated_bytes"] == 7
    assert row["max_gpu_peak_reserved_bytes"] is None


def test_performance_unavailable_with_several_candidates() -> None:
    """A run with num_candidates 2 gets a row with null values and the stated reason."""
    frame = pd.DataFrame({
        "condition_id": ["c2"], "generation_status": ["completed"],
        "segment_id": pd.array([0], dtype="Int64"), "worker_id": pd.array([0], dtype="Int64"),
        "batch_id": pd.array([0], dtype="Int64"),
        "batch_latency_s": pd.array([2.0], dtype="Float64"),
        "generated_token_count": pd.array([10], dtype="Int64"),
        "gpu_peak_allocated_bytes": pd.array([None], dtype="Int64"),
        "gpu_peak_reserved_bytes": pd.array([None], dtype="Int64"),
    })
    row = performance_table(frame, {"c2": 2}).iloc[0]
    assert row["condition_id"] == "c2"
    assert row["status"] == "unavailable"
    assert row["reason"] == "num_candidates > 1: examples table holds candidate 0 only"
    for column in ("n_batches", "median_batch_latency_s", "generated_tokens_per_s",
                   "examples_per_s", "max_gpu_peak_allocated_bytes"):
        assert row[column] is None


def test_show_case_contains_both_diffs() -> None:
    """A valid row shows the status lines and both unified diffs."""
    frame = pd.DataFrame({
        "condition_id": ["c1"], "example_id": ["t1:0"], "generation_status": ["completed"],
        "failure_reason": [None], "parse_status": ["valid"], "parse_reason": [None],
        "is_valid": [True], "current_state": ["a = 1\n"], "target_state": ["a = 1\nb = 2\n"],
        "predicted_state": ["a = 1\nb = 9\n"],
    })
    text = show_case(frame, "t1:0", "c1")
    assert "generation_status: completed" in text
    assert "current→target" in text and "current→predicted" in text
    assert "+b = 2\n" in text
    assert "+b = 9\n" in text


def test_show_case_invalid_shows_reasons() -> None:
    """An invalid row shows its parse and generation reasons instead of a second diff."""
    frame = pd.DataFrame({
        "condition_id": ["c1"], "example_id": ["t1:1"], "generation_status": ["completed"],
        "failure_reason": [None], "parse_status": ["invalid"], "parse_reason": ["unterminated"],
        "is_valid": [False], "current_state": ["a = 1\n"], "target_state": ["a = 2"],
        "predicted_state": [None],
    })
    text = show_case(frame, "t1:1", "c1")
    assert "current→predicted" not in text
    assert "parse_status: invalid" in text and "parse_reason: unterminated" in text
    assert "\\ No newline at end of file" in text  # target "a = 2" has no final newline


def test_analysis_hand_values(tmp_path: Path) -> None:
    """The score, comparison and performance tables hold the hand values."""
    dirs = hand_dirs(tmp_path)
    score_rows, comparison_rows = analyse(analysis_config(tmp_path, dirs))

    scores = score_rows.set_index(["condition_id", "metric"])
    assert scores.loc[("cA", "edit_f1"), "estimate"] == pytest.approx(0.5)
    assert scores.loc[("cA", "edit_f1"), "n_eligible"] == 4
    assert scores.loc[("cB", "edit_f1"), "estimate"] == 0.0
    assert scores.loc[("cB", "edit_f1"), "n_eligible"] == 3
    assert scores.loc[("cA", "stable_f1_h2"), "estimate"] == pytest.approx(3 / 5)
    assert scores.loc[("cA", "stable_f1_h2"), "n_eligible"] == 4
    assert scores.loc[("cA", "stable_f1_h2"), "numerator"] == 3
    assert scores.loc[("cA", "stable_f1_h2"), "denominator"] == 5
    assert scores.loc[("cB", "stable_f1_h2"), "estimate"] == 0.0
    assert scores.loc[("cA", "em_h1"), "estimate"] == pytest.approx(0.5)
    assert scores.loc[("cB", "em_h1"), "estimate"] == pytest.approx(0.25)
    assert scores.loc[("cB", "em_h1"), "valid"] == 3
    assert scores.loc[("cB", "em_h1"), "invalid"] == 1
    assert scores.loc[("cB", "em_h1"), "coverage"] == pytest.approx(0.75)
    assert scores.loc[("cA", "em_h1"), "n_clusters"] == 3
    assert scores.loc[("cA", "em_h1"), "aggregation_weighting"] == "pooled_counts"
    assert scores.loc[("cA", "em_h1"), "n_replicates"] == 20

    comps = comparison_rows.set_index(["comparison", "metric"])
    up_f1 = comps.loc[("ab_up_to", "edit_f1")]
    assert up_f1["estimate_diff"] == pytest.approx(0.5)
    exclusions = ["n_base", "n_common_eligible", "n_excluded_exact_filter",
                  "n_excluded_not_valid_a", "n_excluded_not_valid_b", "n_excluded_ineligible"]
    assert tuple(up_f1[exclusions]) == (3, 3, 0, 0, 1, 0)
    assert comps.loc[("ab_up_to", "stable_f1_h2"), "estimate_diff"] == pytest.approx(2 / 3)
    up_em = comps.loc[("ab_up_to", "em_h1")]
    assert up_em["estimate_diff"] == pytest.approx(0.25)
    assert tuple(up_em[exclusions]) == (4, 4, 0, 0, 0, 0)
    # FIR: the base is the 3 IDs valid in both arms, but only e2 has |R| = 0.
    up_fir = comps.loc[("ab_up_to", "fir")]
    assert tuple(up_fir[exclusions]) == (3, 1, 0, 0, 1, 2)
    exact_f1 = comps.loc[("ab_exact", "edit_f1")]
    assert exact_f1["estimate_diff"] == pytest.approx(1.0)
    assert tuple(exact_f1[exclusions]) == (2, 2, 1, 0, 1, 0)
    # em_h1 keeps the invalid e3: only the exact filter (e1) removes a row.
    assert tuple(comps.loc[("ab_exact", "em_h1")][exclusions]) == (3, 3, 1, 0, 0, 0)
    assert exact_f1["context_match"] == "exact"
    assert exact_f1["note"] == ""
    assert up_f1["note"] == ("up-to comparison: early anchors receive identical prompts "
                             "in both arms, which dilutes the difference")

    both = pd.concat([hand_condition("cA"), hand_condition("cB")], ignore_index=True)
    perf = performance_table(both, {"cA": 1, "cB": 1}).set_index("condition_id")
    assert perf.loc["cA", "n_batches"] == 2
    assert perf.loc["cA", "median_batch_latency_s"] == pytest.approx(3.0)
    assert perf.loc["cA", "generated_tokens_per_s"] == pytest.approx(40 / 6)
    assert perf.loc["cA", "status"] == "ok"


def test_stability_diagnostic_denominators_and_figure(tmp_path: Path) -> None:
    """The synthetic rows expose the population, retained blocks and pooled denominator."""
    table = stability_diagnostics({"cA": hand_condition("cA"), "cB": hand_condition("cB")})
    a = table.set_index("condition_id").loc["cA"]
    assert (a["scheduled"], a["valid"], a["eligible_h2"]) == (4, 4, 4)
    assert (a["immediate_reference_blocks"], a["stable_reference_blocks"]) == (3, 2)
    assert (a["stable_f1_numerator"], a["stable_f1_denominator"]) == (3, 5)
    out = tmp_path / "stability.png"
    write_stability_figure(table, out)
    assert out.stat().st_size > 1000


def test_load_condition(tmp_path: Path) -> None:
    """load_condition returns the condition_id, em_horizons, the run's num_candidates and provenance."""
    processed = write_processed(tmp_path, "pA", hand_condition("cA"), [1], num_candidates=3)
    condition = load_condition(str(processed))
    assert condition.processed_dir == str(processed)
    assert condition.condition_id == "cA"
    assert list(condition.examples["example_id"]) == ["e0", "e1", "e2", "e3"]
    assert condition.em_horizons == [1]
    assert condition.num_candidates == 3
    assert condition.provenance == {"tag": "pA", **SAME_PROVENANCE}


@pytest.mark.parametrize("key", ["dataset_sha", "parser_version", "diff_version", "match_version"])
def test_different_processing_provenance_raises(tmp_path: Path, key: str) -> None:
    """Conditions scored with a different dataset or processing version are not compared."""
    other = {**SAME_PROVENANCE, key: "other"}
    dirs = [write_processed(tmp_path, "pA", hand_condition("cA"), [1]),
            write_processed(tmp_path, "pB", hand_condition("cB"), [1], provenance=other)]
    with pytest.raises(ValueError, match=key):
        check_comparable(load_all(dirs))


def test_missing_processing_provenance_key_raises(tmp_path: Path) -> None:
    """A provenance.json without dataset_sha cannot be checked, so it raises."""
    lacking = {k: v for k, v in SAME_PROVENANCE.items() if k != "dataset_sha"}
    dirs = [write_processed(tmp_path, "pA", hand_condition("cA"), [1]),
            write_processed(tmp_path, "pB", hand_condition("cB"), [1], provenance=lacking)]
    with pytest.raises(ValueError, match="dataset_sha"):
        check_comparable(load_all(dirs))


def test_same_seed_same_intervals(tmp_path: Path) -> None:
    """Two analyses with the same seed give identical score tables."""
    dirs = hand_dirs(tmp_path)
    first, _ = analyse(analysis_config(tmp_path, dirs, analysis_id="x"))
    second, _ = analyse(analysis_config(tmp_path, dirs, analysis_id="y"))
    pd.testing.assert_frame_equal(first, second)


def test_exact_comparison_drops_clusters(tmp_path: Path) -> None:
    """Exact matching that removes whole clusters still runs on the shared resamples.

    With e0 and e1 at context 1, cluster d1 has no exact rows; edit_f1 is then
    computed on {e2} only, where both arms have |P| + |R| = 0, so it is undefined.
    With no exact rows at all, every difference is unavailable.
    """
    a, b = hand_condition("cA"), hand_condition("cB")
    for frame in (a, b):
        frame.loc[frame["example_id"] == "e0", "context_length_used"] = 1
    dirs = [write_processed(tmp_path, "pA", a, [1]), write_processed(tmp_path, "pB", b, [1])]
    exact = [ComparisonConfig("ab_exact", "cA", "cB", "exact")]
    _, comparison_rows = analyse(analysis_config(tmp_path, dirs, comparisons=exact, analysis_id="some"))
    comps = comparison_rows.set_index("metric")
    assert comps.loc["edit_f1", "n_base"] == comps.loc["edit_f1", "n_common_eligible"] == 1
    assert comps.loc["edit_f1", "status"] == "unavailable"
    assert comps.loc["em_h1", "n_base"] == comps.loc["em_h1", "n_common_eligible"] == 2  # e2 and e3

    for frame in (a, b):
        frame["context_length_used"] = 1
    dirs = [write_processed(tmp_path / "none", "pA", a, [1]),
            write_processed(tmp_path / "none", "pB", b, [1])]
    _, comps = analyse(analysis_config(tmp_path, dirs, comparisons=exact, analysis_id="none"))
    assert (comps["n_base"] == 0).all()
    assert (comps["n_common_eligible"] == 0).all()
    assert (comps["status"] == "unavailable").all()


def test_missing_run_config_raises(tmp_path: Path) -> None:
    """A model condition whose run_config.yaml is missing raises."""
    dirs = hand_dirs(tmp_path)
    (tmp_path / "runs" / "pA" / "run_config.yaml").unlink()
    with pytest.raises(FileNotFoundError, match="run_config.yaml"):
        load_condition(str(dirs[0]))


def test_duplicate_condition_raises(tmp_path: Path) -> None:
    """Two processed dirs with the same condition_id raise."""
    dirs = [write_processed(tmp_path, "p1", hand_condition("cA"), [1]),
            write_processed(tmp_path, "p2", hand_condition("cA"), [1])]
    with pytest.raises(ValueError, match="cA"):
        check_comparable(load_all(dirs))


def test_em_horizons_mismatch_raises(tmp_path: Path) -> None:
    """Processed dirs scored with different em_horizons raise."""
    dirs = [write_processed(tmp_path, "pA", hand_condition("cA"), [1]),
            write_processed(tmp_path, "pB", hand_condition("cB"), [1, 2])]
    with pytest.raises(AssertionError, match="em_horizons"):
        check_comparable(load_all(dirs))


def test_load_processed(tmp_path: Path) -> None:
    """load_processed returns the examples table and the processing config dict."""
    processed = write_processed(tmp_path, "pA", hand_condition("cA"), [1])
    examples, config = load_processed(processed)
    assert list(examples["example_id"]) == ["e0", "e1", "e2", "e3"]
    assert config["em_horizons"] == [1]


def test_analysis_end_to_end(tmp_path: Path) -> None:
    """The real inference and scoring outputs (model and baseline) analyse without error."""
    run_dir = run_inference(make_config(tmp_path))
    model = run_scoring(scoring_config(tmp_path, run_dir))
    base = run_scoring(scoring_config(tmp_path, run_dir, predictions="no_change",
                                      processing_id="base"))
    config = AnalysisConfig(
        analysis_id="e2e", output_root=str(tmp_path / "out"),
        processed_dirs=[str(model), str(base)], cluster_unit="trajectory_id",
        n_replicates=20, bootstrap_seed=1, confidence=0.95,
        comparisons=[ComparisonConfig("model_vs_base", "c1", "no_change", "up_to")],
        breakdowns=["available_follow_up", "work_bin"], work_bins=[0.0, 1.0, 100.0],
    )
    scores, comps = analyse(config)
    assert set(scores["condition_id"]) == {"c1", "no_change"}
    assert set(comps["comparison"]) == {"model_vs_base"}
    # make_config generates 2 candidates per example, so performance is unavailable.
    loaded = load_all([model, base])
    num_candidates = {c.condition_id: c.num_candidates for c in loaded if c.num_candidates is not None}
    perf = performance_table(pd.concat([c.examples for c in loaded], ignore_index=True), num_candidates)
    assert list(perf["condition_id"]) == ["c1"]
    assert list(perf["status"]) == ["unavailable"]


def test_histograms_do_not_switch_matplotlib_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """write_histogram writes a PNG, with and without data, without calling matplotlib.use."""
    import matplotlib

    def refuse(*args: object, **kwargs: object) -> None:
        """Fails the test if any code switches the backend."""
        raise AssertionError("matplotlib.use was called")

    monkeypatch.setattr(matplotlib, "use", refuse)
    write_histogram({"cA": np.array([1.0, 0.5, 1.0, 0.0])}, "jaccard (valid rows)", "no jaccard data",
                    tmp_path / "fig_jaccard_hist.png")
    write_histogram({}, "batch_latency_s (one value per batch)", "no latency data",
                    tmp_path / "fig_latency_hist.png")
    for name in ("fig_jaccard_hist.png", "fig_latency_hist.png"):
        assert (tmp_path / name).read_bytes().startswith(b"\x89PNG"), name

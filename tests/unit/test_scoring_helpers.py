"""Tests for the scoring helpers: identity, inputs, tables and the writer (design 6.3, 6.4, 6.6)."""

import dataclasses
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from nep_eval.analysis.output import ANALYSIS_ALLOWED_COLUMNS
from nep_eval.anchors import ScheduledItem, build_schedule
from nep_eval.config import MetricEntry, ScoringConfig
from nep_eval.data import load_trajectories
from nep_eval.metrics.registry import METRICS, evidence_table, resolve_params
from nep_eval.scoring.inputs import build_metric_inputs
from nep_eval.scoring.metadata import make_scoring_id, schedule_hash, scoring_identity
from nep_eval.scoring.resolve import resolve_items
from nep_eval.scoring.tables import (
    EXAMPLE_COLUMNS, assert_code_free, examples_table, texts_table,
)
from nep_eval.scoring.write import write_scored
from scoring_fixtures import FIXTURE_TRAJECTORIES, fixture_inputs


@pytest.fixture
def cfg() -> ScoringConfig:
    return ScoringConfig(
        predictions="model", parser="fenced_v1", candidate_policy="first",
        allow_incomplete_run=False,
        metrics=[MetricEntry("edit_f1", {}), MetricEntry("stable_f1", {"k": 3}, "stable_f1_k3")])


def with_params(config: ScoringConfig, name: str, params: dict) -> ScoringConfig:
    """Returns the config with the params of the named metric entry replaced."""
    metrics = [dataclasses.replace(m, params=params) if (m.name or m.key) == name else m
               for m in config.metrics]
    return dataclasses.replace(config, metrics=metrics)


def test_scoring_id_stable_and_sensitive(cfg: ScoringConfig) -> None:
    sid = make_scoring_id("scoring_v1", scoring_identity(cfg))
    assert re.fullmatch(r"scoring_v1-[0-9a-f]{8}", sid)
    assert sid == make_scoring_id("scoring_v1", scoring_identity(cfg))
    k3 = with_params(cfg, "stable_f1_k3", {"k": 2})
    assert make_scoring_id("scoring_v1", scoring_identity(k3)) != sid


def test_scoring_id_ignores_explicit_defaults(cfg: ScoringConfig) -> None:
    """An empty params dict and the metric's default params give the same scoring ID (design 6.3: the resolved scoring config)."""
    implicit = dataclasses.replace(cfg, metrics=[MetricEntry("stable_f1", {})])
    explicit = dataclasses.replace(cfg, metrics=[MetricEntry("stable_f1", {"k": 2})])  # 2 is the default k
    assert (make_scoring_id("scoring_v1", scoring_identity(implicit))
            == make_scoring_id("scoring_v1", scoring_identity(explicit)))


def test_scoring_id_changes_with_metric_version(cfg: ScoringConfig, monkeypatch) -> None:
    sid = make_scoring_id("scoring_v1", scoring_identity(cfg))
    monkeypatch.setitem(METRICS, "edit_f1", dataclasses.replace(METRICS["edit_f1"], version="edit_f1_v999"))
    assert make_scoring_id("scoring_v1", scoring_identity(cfg)) != sid


def test_identity_resolves_defaults_and_rejects_bad_entries(cfg: ScoringConfig) -> None:
    identity = scoring_identity(cfg)
    by_name = {m["name"]: m for m in identity["metrics"]}
    assert by_name["stable_f1_k3"]["params"] == {"k": 3, "gap_allowance": 0}  # default filled in
    assert by_name["edit_f1"]["version"] == METRICS["edit_f1"].version
    assert identity["parser_version"] == "fenced_v1"
    unknown = dataclasses.replace(cfg, metrics=[MetricEntry("nope", {})])
    with pytest.raises(ValueError, match="nope"):
        scoring_identity(unknown)
    repeated = dataclasses.replace(cfg, metrics=[MetricEntry("edit_f1", {}), MetricEntry("edit_f1", {})])
    with pytest.raises(ValueError, match="edit_f1"):
        scoring_identity(repeated)
    for field, bad in (("predictions", "oracle"), ("parser", "fenced_v2"), ("candidate_policy", "best")):
        with pytest.raises(ValueError, match=field):
            scoring_identity(dataclasses.replace(cfg, **{field: bad}))


def test_build_metric_inputs() -> None:
    trajectories = {t.trajectory_id: t for t in load_trajectories(FIXTURE_TRAJECTORIES)}
    schedule = build_schedule(list(trajectories.values()), context_cap=3, num_candidates=2)
    predicted: dict[str, str | None] = {s.example_id: None for s in schedule}
    inputs = build_metric_inputs(schedule, predicted, trajectories)
    assert len(inputs) == len([s for s in schedule if s.candidate_index == 0])  # candidate 1 skipped
    first = inputs[0]
    trajectory = trajectories[first.trajectory_id]
    assert first.predicted is None  # a missing prediction is kept as None
    assert first.futures == tuple(trajectory.content(i) for i in range(first.anchor_index + 1, len(trajectory.steps)))
    assert first.current == trajectory.content(first.anchor_index)
    no_developer = [dataclasses.replace(schedule[0], developer_id=None)]
    with pytest.raises(AssertionError, match="developer_id"):
        build_metric_inputs(no_developer, predicted, trajectories)


def test_assert_code_free_rejects_text_column() -> None:
    with pytest.raises(ValueError, match="prompt_text"):
        assert_code_free(pd.DataFrame({"example_id": ["a"], "prompt_text": ["x"]}), "examples")
    assert_code_free(pd.DataFrame({"example_id": ["a"], "status": ["ok"], "n": [1]}), "evidence")
    # An object column of True and None holds no text, so it passes.
    assert_code_free(pd.DataFrame({"hit": pd.Series([True, None], dtype=object)}), "evidence")


def test_assert_code_free_analysis_allow_list_is_scoped() -> None:
    """The analysis allow-list admits its label columns; the default check for scored tables still refuses them."""
    analysis_table = pd.DataFrame({"label": ["ci_cap3"], "metric_name": ["em_h1"], "value": [0.5]})
    with pytest.raises(ValueError, match="label"):
        assert_code_free(analysis_table, "examples")
    assert_code_free(analysis_table, "coverage", allowed=ANALYSIS_ALLOWED_COLUMNS)
    with pytest.raises(ValueError, match="prompt_text"):
        assert_code_free(pd.DataFrame({"label": ["a"], "prompt_text": ["x"]}), "coverage",
                         allowed=ANALYSIS_ALLOWED_COLUMNS)


def _record(item: ScheduledItem, status: str, **fields: object) -> dict:
    return {"example_id": item.example_id, "candidate_index": 0, "status": status, "error": None,
            "prompt_text": "PROMPT", "raw_output": "OUT", "stop_reason": "stop_string",
            "hit_max_new_tokens": False, "prompt_token_count": 10, "generated_token_count": 5,
            "session_id": "s1", "worker_id": 0, "batch_id": 1, "batch_size": 2,
            "batch_latency_s": 0.5, "batch_duration_s": 0.6, "context_length_used": 2,
            "dropped_diffs": 1, "peak_memory": {"allocated_bytes": 7, "reserved_bytes": 9}, **fields}


def _four_state_world() -> tuple[list[ScheduledItem], dict, dict, dict]:
    trajectories = {t.trajectory_id: t for t in load_trajectories(FIXTURE_TRAJECTORIES)}
    schedule = build_schedule(list(trajectories.values()), context_cap=3, num_candidates=1)[:4]
    done, failed, skipped, missing = schedule
    error = {"type": "OOM", "message": "boom", "stage": "generate", "traceback": ""}
    records = [
        _record(done, "completed"),
        _record(failed, "failed", error=error, context_length_used=3, prompt_token_count=11,
                dropped_diffs=0, raw_output=None, peak_memory={"allocated_bytes": 1, "reserved_bytes": 2}),
        _record(skipped, "skipped", skip_reason="context_overflow", prompt_text=None, raw_output=None,
                context_length_used=None, dropped_diffs=None, peak_memory=None),
    ]
    resolved = resolve_items(schedule, records)
    parsed = {done.example_id: ("new text", "valid", None),
              failed.example_id: (None, "no_prediction", "OOM"),
              skipped.example_id: (None, "no_prediction", "context_overflow"),
              missing.example_id: (None, "no_prediction", "missing")}
    return schedule, resolved, parsed, trajectories


def test_examples_table_rows_and_dtypes() -> None:
    schedule, resolved, parsed, trajectories = _four_state_world()
    table = examples_table("run", "scoring_v1-abcd1234", "cond", "model", schedule, resolved, parsed, trajectories)
    assert list(table.columns) == list(EXAMPLE_COLUMNS)
    assert {c: str(t) for c, t in table.dtypes.items()} == EXAMPLE_COLUMNS
    assert_code_free(table, "examples")
    done, failed, skipped, missing = (table.iloc[i] for i in range(4))
    assert done["is_valid"] and done["context_length_used"] == 2 and done["n_dropped_diffs"] == 1
    assert done["gpu_peak_reserved_bytes"] == 9 and done["session_id"] == "s1"
    # A failed row keeps the context and token count of its last failed attempt.
    assert failed["generation_status"] == "failed" and failed["context_length_used"] == 3
    assert failed["failure_reason"] == "OOM"  # the exception type only, never its message
    assert failed["prompt_token_count"] == 11 and pd.isna(failed["stop_reason"])
    assert pd.isna(skipped["context_length_used"]) and skipped["failure_reason"] == "context_overflow"
    assert missing["generation_status"] == "missing" and missing["attempts"] == 0
    assert not missing["is_valid"] and (table["n_ref_blocks"] >= 0).all()


def test_no_change_tables_and_bad_predictions() -> None:
    schedule, resolved, parsed, trajectories = _four_state_world()
    table = examples_table("run", "sid", "no_change", "no_change", schedule, resolved, parsed, trajectories)
    assert (table["generation_status"] == "baseline").all()
    assert (table["context_length_used"] == table["context_length"]).all()
    generation = ["attempts", "failure_reason", "stop_reason", "hit_max_new_tokens", "prompt_token_count",
                  "generated_token_count", "n_dropped_diffs", "session_id", "worker_id", "batch_id",
                  "batch_size", "batch_latency_s", "batch_duration_s", "gpu_peak_allocated_bytes",
                  "gpu_peak_reserved_bytes"]
    assert table[generation].isna().all().all()
    assert list(table["parse_status"]) == [parsed[e][1] for e in table["example_id"]]
    texts = texts_table("no_change", schedule, resolved, parsed)
    assert texts["prompt_text"].isna().all() and texts["raw_output"].isna().all()
    assert list(texts["predicted"].isna()) == [parsed[e][0] is None for e in texts["example_id"]]
    with pytest.raises(ValueError, match="predictions"):
        examples_table("run", "sid", "c", "oracle", schedule, resolved, parsed, trajectories)
    with pytest.raises(ValueError, match="predictions"):
        texts_table("oracle", schedule, resolved, parsed)


def test_texts_table_columns() -> None:
    schedule, resolved, parsed, _ = _four_state_world()
    table = texts_table("model", schedule, resolved, parsed)
    assert list(table.columns) == ["example_id", "prompt_text", "raw_output", "predicted"]
    assert table.iloc[0]["prompt_text"] == "PROMPT" and table.iloc[0]["predicted"] == "new text"
    assert table.iloc[1]["prompt_text"] == "PROMPT" and pd.isna(table.iloc[1]["raw_output"])
    assert pd.isna(table.iloc[3]["prompt_text"])


def test_schedule_hash_ignores_order_and_later_candidates() -> None:
    trajectories = load_trajectories(FIXTURE_TRAJECTORIES)
    one = build_schedule(trajectories, 3, 1)
    two = build_schedule(trajectories, 3, 2)
    assert schedule_hash(one) == schedule_hash(list(reversed(one))) == schedule_hash(two)


def _write(tmp_path: Path, cfg: ScoringConfig, out_dir: Path) -> None:
    schedule, resolved, parsed, trajectories = _four_state_world()
    examples = examples_table("run", "sid", "cond", "model", schedule, resolved, parsed, trajectories)
    write_scored(out_dir, examples, {}, texts_table("model", schedule, resolved, parsed), cfg,
                 {"identity": scoring_identity(cfg)})


def test_write_scored_refuses_existing_dir(tmp_path: Path, cfg: ScoringConfig) -> None:
    existing = tmp_path / "scored"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        _write(tmp_path, cfg, existing)
    out = tmp_path / "new"
    _write(tmp_path, cfg, out)
    for name in ("examples.parquet", "texts.parquet", "scoring_config.yaml", "scoring_metadata.json"):
        assert (out / name).is_file()
    with pytest.raises(FileExistsError):
        _write(tmp_path, cfg, out)


def test_write_scored_checks_code_free_before_creating(tmp_path: Path, cfg: ScoringConfig) -> None:
    out = tmp_path / "bad"
    with pytest.raises(ValueError, match="prompt_text"):
        write_scored(out, pd.DataFrame({"example_id": ["a"], "prompt_text": ["x"]}), {},
                     pd.DataFrame(), cfg, {})
    assert not out.exists()


def test_evidence_round_trip_preserves_pooled_values(tmp_path: Path, cfg: ScoringConfig) -> None:
    inputs = fixture_inputs()
    evidence: dict[str, pd.DataFrame] = {}
    tables: dict[str, pd.DataFrame] = {}
    for key, definition in METRICS.items():
        tables[key] = evidence_table(definition, inputs, resolve_params(definition, {}))
        evidence[key] = tables[key].assign(run_id="run", scoring_id="sid")
    schedule, resolved, parsed, trajectories = _four_state_world()
    examples = examples_table("run", "sid", "cond", "model", schedule, resolved, parsed, trajectories)
    identity = {"metrics": [{"name": k, "key": k, "version": METRICS[k].version,
                             "params": resolve_params(METRICS[k], {})} for k in METRICS]}
    out = tmp_path / "scored"
    write_scored(out, examples, evidence, texts_table("model", schedule, resolved, parsed), cfg,
                 {"identity": identity})
    stored = json.loads((out / "scoring_metadata.json").read_text(encoding="utf-8"))["identity"]["metrics"]
    stored_params = {m["name"]: m["params"] for m in stored}
    for key, definition in METRICS.items():
        reread = pd.read_parquet(out / "evidence" / f"{key}.parquet")
        reread_params = resolve_params(definition, stored_params[key])
        assert definition.pool(reread, reread_params) == definition.pool(
            tables[key], resolve_params(definition, {})), key

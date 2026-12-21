"""Fake scored folders for the analysis tests (design 6.7), built on fixture_inputs()."""

from pathlib import Path

import pandas as pd

from nep_eval.config import MetricEntry, ScoringConfig
from nep_eval.metrics.registry import METRICS, evidence_table, resolve_params
from nep_eval.scoring.metadata import make_scoring_id, scoring_identity
from nep_eval.scoring.tables import EXAMPLE_COLUMNS, typed_table
from nep_eval.scoring.write import write_scored
from scoring_fixtures import fixture_inputs

# Fixture trajectory -> language label (the fixture is all python; labels only give two cells).
LANGUAGES = {"t1": "python", "t2": "javascript", "t3": "python", "t4": "javascript", "t5": "python", "t6": "javascript"}


def scoring_config(predictions: str = "model", k: int = 3) -> ScoringConfig:
    """Returns a scoring config with edit_f1 and a stable F1 named stable_f1_k<k>."""
    return ScoringConfig(
        predictions=predictions, parser="fenced_v1", candidate_policy="first",
        allow_incomplete_run=False,
        metrics=[MetricEntry("edit_f1", {}), MetricEntry("stable_f1", {"k": k}, f"stable_f1_k{k}")])


def examples_for(run_id: str, scoring_id: str, condition_id: str) -> pd.DataFrame:
    """Returns an examples table of the fixture inputs with every column filled or null."""
    rows = []
    for item in fixture_inputs():
        row = {name: None for name in EXAMPLE_COLUMNS}
        row.update(
            run_id=run_id, scoring_id=scoring_id, condition_id=condition_id,
            example_id=item.example_id, candidate_index=0, trajectory_id=item.trajectory_id,
            developer_id=item.developer_id, language=LANGUAGES[item.trajectory_id],
            anchor_index=item.anchor_index, context_length=100 + 100 * (item.anchor_index % 2),
            available_follow_up=len(item.futures), generation_status="completed",
            parse_status="valid", is_valid=True, n_ref_blocks=1, work_needed=item.anchor_index)
        rows.append(row)
    return typed_table(rows, EXAMPLE_COLUMNS)


def evidence_for(config: ScoringConfig, identity: dict) -> dict[str, pd.DataFrame]:
    """Returns metric name -> evidence table for the fixture inputs."""
    tables = {}
    for metric in identity["metrics"]:
        definition = METRICS[metric["key"]]
        tables[metric["name"]] = evidence_table(definition, fixture_inputs(), metric["params"])
    return tables


def metadata_for(config: ScoringConfig, run_id: str, condition_id: str, **run_overrides: object) -> dict:
    """Returns a scoring_metadata.json dict, with the same keys the scoring notebook writes (design 6.6.2)."""
    identity = scoring_identity(config)
    scoring_id = make_scoring_id("scoring_v1", identity)
    run = {"condition_id": condition_id, "model_id": "m", "revision": "r", "precision": "fp16",
           "quantization": "none", "prompt": "p1", "context_cap": 3, "decoding": {"temperature": 0.0},
           "generation_seed": 1, "split": "test", "operator": "op"}
    run.update(run_overrides)
    return {
        "scoring_id": scoring_id, "notebook_version": "scoring_v1", "run_id": run_id,
        "predictions": config.predictions, "created_utc": "2026-12-13T00:00:00+00:00",
        "condition_id": "no_change" if config.predictions == "no_change" else condition_id,
        "identity": identity, "dataset_sha": "sha-a", "schedule_hash": "hash-a",
        "n_scheduled": len(fixture_inputs()), "generation_counts": {}, "parse_counts": {},
        "n_valid": len(fixture_inputs()), "n_missing": 0, "coverage": 1.0, "run": run,
        "provenance": {}, "environment": {},
    }


def write_fake_scored(root: Path, run_id: str, condition_id: str, predictions: str = "model",
                      k: int = 3, **metadata_overrides: object) -> Path:
    """Writes one scored folder under root/<run_id>/<scoring_id>/ and returns its path."""
    config = scoring_config(predictions, k)
    metadata = metadata_for(config, run_id, condition_id)
    metadata.update(metadata_overrides)
    out_dir = root / run_id / metadata["scoring_id"]
    texts = pd.DataFrame({"example_id": [i.example_id for i in fixture_inputs()]})
    examples = examples_for(run_id, metadata["scoring_id"], metadata["condition_id"])
    write_scored(out_dir, examples, evidence_for(config, metadata["identity"]), texts, config, metadata)
    return out_dir


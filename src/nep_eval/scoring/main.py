"""Scoring pipeline: saved observations to per-example and per-block evidence tables (spec 8.1).

Scoring only reads the run directory. It writes to a separate directory
<output_root>/processed/<processing_id>/, which must not exist yet, so a run's
raw observations are never modified and a processed result is never overwritten.
"""

import json
from pathlib import Path

from nep_eval.anchors import ScheduledItem
from nep_eval.config import InferenceConfig, ScoringConfig, load_config, save_config
from nep_eval.data import Trajectory, file_sha256, load_trajectories
from nep_eval.diffs import DIFF_VERSION
from nep_eval.inference.work import Key
from nep_eval.matching import MATCH_VERSION
from nep_eval.metrics.stable_f1 import RETENTION_VERSION, STABLE_K
from nep_eval.parsing import PARSER_VERSION
from nep_eval.provenance import REPO_DIR, collect_provenance
from nep_eval.scoring.columns import BLOCK_COLUMNS, example_columns, typed_table
from nep_eval.scoring.resolve import resolve_items
from nep_eval.scoring.rows import score_row
from nep_eval.store import IntegrityError, read_jsonl, read_observations


def _check_scoring_config(config: ScoringConfig) -> None:
    """Raises ValueError on an unsupported predictions, parser or candidate_policy value."""
    if config.predictions not in ("model", "no_change"):
        raise ValueError(f"unknown predictions {config.predictions!r}")
    if config.parser != PARSER_VERSION:
        raise ValueError(f"unknown parser {config.parser!r}")
    if config.candidate_policy != "first":
        raise ValueError(f"unsupported candidate_policy {config.candidate_policy!r}; only 'first'")


def _load_references(
    config: ScoringConfig, fingerprint: dict, schedule: list[ScheduledItem]
) -> tuple[str, dict[str, Trajectory]]:
    """Loads the reference trajectories and checks they match the run.

    Returns:
        (dataset_sha, trajectories keyed by trajectory_id).

    Raises:
        IntegrityError: If the dataset differs from the run's, or a scheduled
            trajectory is missing.
    """
    # References must come from the exact dataset the run was generated from.
    dataset_path = Path(config.dataset_path)
    dataset_sha = file_sha256(dataset_path)
    if dataset_sha != fingerprint["inputs"]["dataset_sha"]:
        raise IntegrityError(f"dataset sha {dataset_sha} differs from the run's "
                             f"{fingerprint['inputs']['dataset_sha']}")
    trajectories = {t.trajectory_id: t for t in load_trajectories(dataset_path)}
    for s in schedule:
        if s.trajectory_id not in trajectories:
            raise IntegrityError(f"scheduled trajectory {s.trajectory_id!r} is not in the dataset")
    return dataset_sha, trajectories


def _resolve_condition(
    config: ScoringConfig, run_dir: Path, schedule: list[ScheduledItem], run_config: InferenceConfig
) -> tuple[dict[Key, dict], str, list[str] | None]:
    """Resolves every scheduled key to one generation status.

    Returns:
        (resolved, condition_id, truncated_files). truncated_files is None for
        the baseline, which does not read observations.
    """
    if config.predictions == "model":
        # A truncated tail is an unfinished write and is ignored, as on resume (spec 7.6).
        records, truncated_files = read_observations(run_dir / "observations")
        return resolve_items(schedule, records), run_config.condition_id, truncated_files
    # The baseline uses the schedule only; observations are not read.
    baseline = {"generation_status": "baseline", "attempts": None,
                "failure_reason": None, "record": None}
    resolved = {(s.example_id, s.candidate_index): baseline for s in schedule}
    return resolved, "no_change", None  # observations were not read


def _write_processed(
    processed_dir: Path,
    config: ScoringConfig,
    example_rows: list[dict],
    block_rows: list[dict],
    fingerprint: dict,
    dataset_sha: str,
    truncated_files: list[str] | None,
) -> None:
    """Creates the processed directory and writes both tables, the config and provenance.json."""
    processed_dir.mkdir(parents=True)
    typed_table(example_rows, example_columns(config.em_horizons)).to_parquet(
        processed_dir / "examples.parquet", engine="pyarrow", index=False)
    typed_table(block_rows, BLOCK_COLUMNS).to_parquet(
        processed_dir / "blocks.parquet", engine="pyarrow", index=False)
    save_config(config, processed_dir / "processing_config.yaml")
    provenance = {
        **collect_provenance(REPO_DIR),
        "parser_version": PARSER_VERSION, "diff_version": DIFF_VERSION, "match_version": MATCH_VERSION,
        "retention_version": RETENTION_VERSION, "stable_k": STABLE_K,
        "run_fingerprint": fingerprint["fingerprint"], "dataset_sha": dataset_sha,
        "predictions": config.predictions, "candidate_policy": config.candidate_policy,
        "truncated_observation_files": truncated_files,
    }
    (processed_dir / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")


def run_scoring(config: ScoringConfig) -> Path:
    """Scores one run (or the no-change baseline over its schedule) and writes the tables.

    Args:
        config: The scoring config.

    Returns:
        The processed directory <output_root>/processed/<processing_id>/.

    Raises:
        ValueError: On an unsupported predictions, parser or candidate_policy value.
        FileExistsError: If the processed directory already exists.
        IntegrityError: If the dataset differs from the run's, a scheduled
            trajectory is missing, or the observations are damaged.
    """
    _check_scoring_config(config)
    processed_dir = Path(config.output_root) / "processed" / config.processing_id
    if processed_dir.exists():
        raise FileExistsError(f"processed directory already exists: {processed_dir}")

    run_dir = Path(config.run_dir)
    run_config = load_config(run_dir / "run_config.yaml", InferenceConfig)
    fingerprint = json.loads((run_dir / "fingerprint.json").read_text(encoding="utf-8"))
    schedule = [ScheduledItem(**row) for row in read_jsonl(run_dir / "schedule.jsonl")[0]]
    dataset_sha, trajectories = _load_references(config, fingerprint, schedule)
    resolved, condition_id, truncated_files = _resolve_condition(config, run_dir, schedule, run_config)

    example_rows: list[dict] = []
    block_rows: list[dict] = []
    for s in schedule:
        if s.candidate_index != 0:  # candidate_policy "first"
            continue
        row, blocks = score_row(s, resolved[(s.example_id, s.candidate_index)],
                                trajectories[s.trajectory_id], config.em_horizons, config.predictions)
        example_rows.append({"condition_id": condition_id, "run_id": run_config.run_id, **row})
        block_rows.extend(blocks)

    _write_processed(processed_dir, config, example_rows, block_rows, fingerprint, dataset_sha,
                     truncated_files)
    return processed_dir

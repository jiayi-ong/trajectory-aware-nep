"""Loading processed conditions and checking that they can be compared (spec 9)."""

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from nep_eval.analysis.pairing import assert_same_schedule
from nep_eval.config import InferenceConfig, ScoringConfig, load_config

# provenance.json keys that must be equal across all processed dirs of one analysis.
SAME_PROVENANCE_KEYS = ("dataset_sha", "parser_version", "diff_version", "match_version",
                        "retention_version", "stable_k")


@dataclass(frozen=True)
class ProcessedCondition:
    """One processed directory, holding one condition.

    Attributes:
        processed_dir: The processed directory, as given in the analysis config.
        condition_id: The single condition_id of the examples table.
        examples: The examples table.
        em_horizons: The em_horizons the condition was scored with.
        num_candidates: The run's num_candidates, or None for the no-change
            baseline, which has no run of its own.
        provenance: The directory's provenance.json.
    """

    processed_dir: str
    condition_id: str
    examples: pd.DataFrame
    em_horizons: list[int]
    num_candidates: int | None
    provenance: dict


def load_processed(processed_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Loads one processed directory written by run_scoring.

    Args:
        processed_dir: A <output_root>/processed/<processing_id>/ directory.

    Returns:
        The examples table and the processing config as a dict.
    """
    examples = pd.read_parquet(processed_dir / "examples.parquet")
    config = load_config(processed_dir / "processing_config.yaml", ScoringConfig)
    return examples, dataclasses.asdict(config)


def load_condition(processed_dir: str) -> ProcessedCondition:
    """Loads one processed directory with its run's num_candidates and its provenance.

    Args:
        processed_dir: A <output_root>/processed/<processing_id>/ directory.

    Returns:
        The loaded condition.

    Raises:
        ValueError: If the directory does not hold exactly one condition_id.
        FileNotFoundError: If a model condition's run_config.yaml is missing.
    """
    examples, processing = load_processed(Path(processed_dir))
    ids = sorted(examples["condition_id"].unique())
    if len(ids) != 1:
        raise ValueError(f"{processed_dir} must hold exactly one condition_id, found {ids}")
    num_candidates = None
    if processing["predictions"] == "model":
        # load_config raises if the run's config file is missing.
        run_config = load_config(Path(processing["run_dir"]) / "run_config.yaml", InferenceConfig)
        num_candidates = run_config.num_candidates
    provenance = json.loads((Path(processed_dir) / "provenance.json").read_text(encoding="utf-8"))
    return ProcessedCondition(processed_dir=processed_dir, condition_id=str(ids[0]), examples=examples,
                              em_horizons=processing["em_horizons"], num_candidates=num_candidates,
                              provenance=provenance)


def check_comparable(loaded: list[ProcessedCondition]) -> None:
    """Checks that the loaded conditions can be analysed and compared together.

    Args:
        loaded: The loaded conditions, at least one.

    Raises:
        ValueError: If a condition_id appears twice, the schedules differ, or
            the conditions differ in (or lack) any SAME_PROVENANCE_KEYS value.
        AssertionError: If the conditions used different em_horizons.
    """
    assert loaded, "no processed_dirs given"
    seen: set[str] = set()
    for condition in loaded:
        if condition.condition_id in seen:
            raise ValueError(f"condition_id {condition.condition_id!r} appears in more than one processed dir")
        seen.add(condition.condition_id)
    horizons = [condition.em_horizons for condition in loaded]
    assert all(h == horizons[0] for h in horizons), (
        f"processed dirs have different em_horizons: {horizons}"
    )

    first = loaded[0].examples
    for condition in loaded:
        assert_same_schedule(first, condition.examples)
    # Equal schedules are not enough: conditions are only comparable if they
    # were scored against the same dataset file with the same parser, diff and
    # matching rules.
    for key in SAME_PROVENANCE_KEYS:
        values = {condition.processed_dir: condition.provenance.get(key) for condition in loaded}
        if None in values.values() or len(set(values.values())) != 1:
            raise ValueError(f"processed dirs differ in (or lack) provenance {key!r}: {values}")

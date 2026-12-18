"""Writing a scored folder, never over an existing one (design 6.4, 6.6.2 cell 11)."""

import dataclasses
import json
from pathlib import Path

import pandas as pd
import yaml

from nep_eval.config import ScoringConfig
from nep_eval.scoring.tables import assert_code_free


def write_scored(
    out_dir: Path,
    examples: pd.DataFrame,
    evidence: dict[str, pd.DataFrame],
    texts: pd.DataFrame,
    config: ScoringConfig,
    metadata: dict,
) -> None:
    """Writes one scored folder.

    The folder holds examples.parquet, evidence/<metric_name>.parquet,
    texts.parquet, scoring_config.yaml and scoring_metadata.json. The checks
    run before anything is created, so a refused write leaves no folder.

    Args:
        out_dir: The folder to create. It must not exist.
        examples: The code-free examples table.
        evidence: metric_name -> code-free evidence table.
        texts: The code-bearing texts table (not checked).
        config: The scoring config, saved as YAML.
        metadata: The scoring metadata dict, saved as JSON as given.

    Raises:
        FileExistsError: If out_dir exists.
        ValueError: If examples or an evidence table is not code-free.
    """
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; a scored folder is never overwritten")
    assert_code_free(examples, "examples")
    for name, table in evidence.items():
        assert_code_free(table, f"evidence/{name}")
    (out_dir / "evidence").mkdir(parents=True)
    examples.to_parquet(out_dir / "examples.parquet", index=False)
    for name, table in evidence.items():
        table.to_parquet(out_dir / "evidence" / f"{name}.parquet", index=False)
    texts.to_parquet(out_dir / "texts.parquet", index=False)
    (out_dir / "scoring_config.yaml").write_text(
        yaml.safe_dump(dataclasses.asdict(config), sort_keys=False), encoding="utf-8")
    (out_dir / "scoring_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

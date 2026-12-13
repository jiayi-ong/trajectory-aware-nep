"""Gathering and selecting scored folders (design 6.7.2, 6.7.3).

Analysis reads only code-free files: examples.parquet, evidence/*.parquet and
scoring_metadata.json. It never reads texts.parquet or the dataset (design 6.4).
"""

import json
from pathlib import Path

import pandas as pd

from nep_eval.metrics.registry import METRICS, resolve_params

BASELINE = "no_change"


def read_scoring_metadata(scored_dir: Path) -> dict:
    """Returns the parsed scoring_metadata.json of one scored folder."""
    return json.loads((scored_dir / "scoring_metadata.json").read_text(encoding="utf-8"))


def scan_scored(root: Path) -> pd.DataFrame:
    """Builds the index table: one row per scored folder under root/<run_id>/<scoring_id>/.

    Every cell is a scalar, so equality filters and differing_fields work.
    The metric names are joined by "," in config order, the decoding dict is
    a canonical JSON string and path is a string.

    Args:
        root: The folder that holds the downloaded scored outputs.

    Returns:
        The index table, sorted by scored_key.

    Raises:
        FileNotFoundError: If no scoring_metadata.json is found.
    """
    files = sorted(root.glob("*/*/scoring_metadata.json"))
    if not files:
        raise FileNotFoundError(f"no scoring_metadata.json found under {root}/<run_id>/<scoring_id>/")
    rows = []
    for file in files:
        meta = read_scoring_metadata(file.parent)
        run, identity = meta["run"], meta["identity"]
        rows.append({
            "scored_key": f"{meta['run_id']}/{meta['scoring_id']}",
            "run_id": meta["run_id"], "scoring_id": meta["scoring_id"],
            "scoring_version": meta["notebook_version"],
            "predictions": meta["predictions"], "condition_id": meta["condition_id"],
            "model_id": run["model_id"], "revision": run["revision"],
            "precision": run["precision"], "quantization": run["quantization"],
            "prompt": run["prompt"], "context_cap": run["context_cap"],
            "decoding": json.dumps(run["decoding"], sort_keys=True),
            "generation_seed": run["generation_seed"], "operator": run["operator"],
            "dataset_sha": meta["dataset_sha"], "schedule_hash": meta["schedule_hash"],
            "parser_version": identity["parser_version"], "diff_version": identity["diff_version"],
            "match_version": identity["match_version"],
            "metric_names": ",".join(m["name"] for m in identity["metrics"]),
            "n_scheduled": meta["n_scheduled"], "coverage": meta["coverage"],
            "path": str(file.parent),
        })
    return pd.DataFrame(rows)


def select_scored(
    index: pd.DataFrame,
    select: dict | None,
    select_ids: list[tuple[str, str]] | None,
    include_baseline: bool,
) -> pd.DataFrame:
    """Selects rows of the index table.

    Args:
        index: The table from scan_scored.
        select: Column -> value equality filters, or None.
        select_ids: Exact (run_id, scoring_id) pairs, or None. With both
            select and select_ids None, every row is selected.
        include_baseline: If False, rows with predictions == "no_change" are dropped.

    Raises:
        ValueError: If both select and select_ids are given, a filter names
            an unknown column, an id pair is not in the index, or the
            selection is empty.
    """
    if select and select_ids:
        raise ValueError("give either select or select_ids, not both")
    chosen = index
    if select:
        for column, value in select.items():
            if column not in index.columns:
                raise ValueError(f"select column {column!r} is not in the index; columns: {list(index.columns)}")
            chosen = chosen[chosen[column] == value]
    if select_ids:
        known = set(zip(index["run_id"], index["scoring_id"]))
        for pair in select_ids:
            if tuple(pair) not in known:
                raise ValueError(f"select_ids pair {pair} is not in the index")
        keep = [tuple(pair) in {tuple(p) for p in select_ids}
                for pair in zip(chosen["run_id"], chosen["scoring_id"])]
        chosen = chosen[keep]
    if not include_baseline:
        chosen = chosen[chosen["predictions"] != BASELINE]
    if chosen.empty:
        raise ValueError("the selection is empty")
    return chosen.reset_index(drop=True)


def condition_labels(selected: pd.DataFrame, labels: dict[str, str]) -> dict[str, str]:
    """Maps scored_key to a unique label.

    The label is labels[scored_key] if given, else run_id for a model row and
    "no_change" for a baseline row.

    Raises:
        ValueError: Naming any repeated label.
    """
    result: dict[str, str] = {}
    for _, row in selected.iterrows():
        key = row["scored_key"]
        default = BASELINE if row["predictions"] == BASELINE else row["run_id"]
        result[key] = labels.get(key, default)
    values = list(result.values())
    repeated = sorted({v for v in values if values.count(v) > 1})
    if repeated:
        raise ValueError(f"condition labels must be unique; repeated: {repeated}. Give LABELS by scored_key.")
    return result


def load_examples(scored_dir: Path) -> pd.DataFrame:
    """Reads examples.parquet of one scored folder."""
    return pd.read_parquet(scored_dir / "examples.parquet")


def load_evidence(scored_dir: Path, metric_name: str) -> pd.DataFrame:
    """Reads evidence/<metric_name>.parquet of one scored folder."""
    return pd.read_parquet(scored_dir / "evidence" / f"{metric_name}.parquet")


def metric_info(metadata: dict) -> dict[str, dict]:
    """Returns metric name -> key, version, params, direction, primary, unit, population.

    The params are re-resolved through resolve_params, so params that went
    through JSON still pool correctly. The direction, primary output, unit
    and population come from the current registry.

    Raises:
        ValueError: If a metric's stored version differs from the registry's,
            so an older scoring is never re-pooled with newer code.
    """
    info: dict[str, dict] = {}
    for metric in metadata["identity"]["metrics"]:
        definition = METRICS[metric["key"]]
        if metric["version"] != definition.version:
            raise ValueError(
                f"metric {metric['name']!r}: scored with version {metric['version']!r} but the "
                f"registry now has {definition.version!r}; re-score before analysing")
        info[metric["name"]] = {
            "key": metric["key"], "version": metric["version"],
            "params": resolve_params(definition, metric["params"]),
            "direction": definition.direction, "primary": definition.primary,
            "unit": definition.unit, "population": definition.population,
        }
    return info

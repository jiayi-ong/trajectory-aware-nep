"""The scoring identity, the scoring ID and the run summary (design 6.3, 6.6.2)."""

import dataclasses
import hashlib
import json

from nep_eval.anchors import ScheduledItem
from nep_eval.config import InferenceConfig, ScoringConfig, metric_name
from nep_eval.diffs import DIFF_VERSION
from nep_eval.matching import MATCH_VERSION
from nep_eval.metrics.registry import METRICS, resolve_params
from nep_eval.parsing import PARSER_VERSION

ALLOWED_PREDICTIONS = ("model", "no_change")
ALLOWED_PARSERS = (PARSER_VERSION,)
ALLOWED_CANDIDATE_POLICIES = ("first",)


def scoring_identity(config: ScoringConfig) -> dict:
    """Returns everything that decides what a scoring computes (design 6.3).

    The identity holds the resolved scoring config (no paths, each metric's
    params resolved against its defaults), the parser,
    diff and match versions, and each configured metric's registry version
    with its parameters resolved against the metric's defaults. The git
    commit is deliberately left out, so it does not change the scoring ID.

    Args:
        config: The scoring config.

    Returns:
        A JSON-serialisable dict with config, parser_version, diff_version,
        match_version and metrics (a list of name, key, version, params).

    Raises:
        ValueError: If predictions, parser or candidate_policy has a value
            that is not allowed, a metric key is unknown, a metric name
            repeats, or a metric parameter is unknown.
    """
    for field, value, allowed in (
        ("predictions", config.predictions, ALLOWED_PREDICTIONS),
        ("parser", config.parser, ALLOWED_PARSERS),
        ("candidate_policy", config.candidate_policy, ALLOWED_CANDIDATE_POLICIES),
    ):
        if value not in allowed:
            raise ValueError(f"scoring config {field}={value!r} is not allowed; allowed: {list(allowed)}")
    metrics: list[dict] = []
    seen_names: set[str] = set()
    for entry in config.metrics:
        name = metric_name(entry)
        if entry.key not in METRICS:
            raise ValueError(f"metric {name!r}: unknown key {entry.key!r}; known: {sorted(METRICS)}")
        if name in seen_names:
            raise ValueError(f"metric name {name!r} is used more than once")
        seen_names.add(name)
        definition = METRICS[entry.key]
        metrics.append({"name": name, "key": entry.key, "version": definition.version,
                        "params": resolve_params(definition, entry.params)})
    # The config in the identity holds each metric's resolved params, so an empty
    # params dict and an explicit default give the same scoring ID (design 6.3).
    config_dict = dataclasses.asdict(config)
    for config_entry, metric in zip(config_dict["metrics"], metrics):
        config_entry["params"] = metric["params"]
    return {"config": config_dict, "parser_version": PARSER_VERSION,
            "diff_version": DIFF_VERSION, "match_version": MATCH_VERSION, "metrics": metrics}


def make_scoring_id(notebook_version: str, identity: dict) -> str:
    """Returns "<notebook_version>-<first 8 hex of sha256 of the identity>".

    The identity is serialised as JSON with sorted keys, so the same identity
    always gives the same ID.
    """
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return f"{notebook_version}-{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:8]}"


def schedule_hash(schedule: list[ScheduledItem]) -> str:
    """Returns the SHA-256 of the sorted candidate-0 example IDs, joined by newlines."""
    ids = sorted(item.example_id for item in schedule if item.candidate_index == 0)
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def run_summary(run_config: InferenceConfig, run_metadata: dict) -> dict:
    """Returns the run's descriptive fields, copied into the scoring metadata.

    Analysis can then describe a condition without opening the run folder
    (design 6.6.2).

    Args:
        run_config: The run's inference config.
        run_metadata: The run's run_metadata.json, as written by the
            inference notebook.
    """
    return {
        "condition_id": run_config.condition_id,
        "model_id": run_config.model.model_id,
        "revision": run_config.model.revision,
        "precision": run_config.model.precision,
        "quantization": run_config.model.quantization,
        "prompt": run_config.prompt,
        "context_cap": run_config.context_cap,
        "decoding": dataclasses.asdict(run_config.decoding),
        "generation_seed": run_config.generation_seed,
        "split": run_config.split,
        "operator": run_metadata["operator"],
        "run_created_utc": run_metadata["created_utc"],
        "run_git_commit": run_metadata["provenance"]["git_commit"],
    }

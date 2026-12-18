"""The run fingerprint: a hash of every setting that determines model outputs (spec 7.6)."""

import dataclasses
import hashlib
import json

from nep_eval.anchors import ScheduledItem
from nep_eval.config import InferenceConfig
from nep_eval.prompts import get_prompt


def _canonical_json(value: object) -> str:
    """Returns JSON with sorted keys, so equal values always hash the same."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _sha256_text(text: str) -> str:
    """Returns the hex SHA-256 of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint_inputs(
    config: InferenceConfig, dataset_sha: str, manifest_sha: str, schedule: list[ScheduledItem],
    dummy_sha: str | None, example_ids_sha: str | None = None,
) -> dict:
    """Collects every setting that determines model outputs (spec 7.6, design 6.5.1).

    The whole model block is included, so model.quantization is fingerprinted.
    The runtime fields batch_size, devices, max_attempts, expected_exceptions,
    progress_interval_s, chunk_records and lock_timeout_min are left out on
    purpose: they may change on resume, and each session records them in
    sessions.jsonl instead.
    """
    prompt = get_prompt(config.prompt)
    model = dataclasses.asdict(config.model)
    # The adapter path differs between machines; the checksum is the identity.
    # An absent checksum is dropped so fingerprints from before adapters stay valid.
    del model["adapter_path"]
    if model["adapter_sha256"] is None:
        del model["adapter_sha256"]
    inputs = {
        # Every record carries condition_id, so a resume under another
        # condition would mix two labels in one run.
        "condition_id": config.condition_id,
        "dataset_sha": dataset_sha,
        # The manifest describes the dataset version and normalization, so a
        # changed manifest is a changed input even if the data file is equal.
        "manifest_sha": manifest_sha,
        "split": config.split,
        "split_policy": config.split_policy,
        "schedule_sha": _sha256_text(_canonical_json([dataclasses.asdict(s) for s in schedule])),
        "prompt_name": prompt.name,
        "prompt_version": prompt.version,
        "context_cap": config.context_cap,
        "max_input_tokens": config.max_input_tokens,
        "max_new_tokens": config.max_new_tokens,
        "num_candidates": config.num_candidates,
        "generation_seed": config.generation_seed,
        "model": model,
        "decoding": dataclasses.asdict(config.decoding),
        "dummy_sha": dummy_sha,
    }
    # Present only when a fixed example list is used, so earlier fingerprints stay valid.
    if example_ids_sha is not None:
        inputs["example_ids_sha"] = example_ids_sha
    return inputs


def compute_fingerprint(
    config: InferenceConfig, dataset_sha: str, manifest_sha: str, schedule: list[ScheduledItem],
    dummy_sha: str | None, example_ids_sha: str | None = None,
) -> str:
    """Returns the SHA-256 of the canonical JSON of the fingerprint inputs.

    Args:
        config: The inference config.
        dataset_sha: SHA-256 of the dataset file.
        manifest_sha: SHA-256 of the dataset manifest file.
        schedule: The schedule to run, in build_schedule order.
        dummy_sha: SHA-256 of the dummy outputs file, or None for other backends.
        example_ids_sha: SHA-256 of the example list file, or None when none is used.
    """
    return _sha256_text(_canonical_json(
        fingerprint_inputs(config, dataset_sha, manifest_sha, schedule, dummy_sha, example_ids_sha)))

"""Typed training config for one model family, loaded from YAML (spec 5.2, 5.6-5.8)."""

import re
from dataclasses import dataclass
from pathlib import Path

from nep_eval.config import load_config

_HEX40 = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class LoraSettings:
    rank: int
    alpha: int
    dropout: float
    targets: list[str]  # names of the linear layers that receive an adapter


@dataclass(frozen=True)
class OptimizerSettings:
    betas: list[float]  # AdamW (beta1, beta2)
    eps: float
    weight_decay: float
    max_grad_norm: float
    warmup_steps: int


@dataclass(frozen=True)
class SearchSettings:
    lr_grid: list[float]  # write 1.0e-5, not 1e-5: PyYAML reads the latter as a string
    lr_extra: float  # tried only if the best grid value is the largest one
    examples: int  # training examples seen per search run
    tie_decimals: int  # validation losses are rounded to this many decimals before comparing


@dataclass(frozen=True)
class BudgetSettings:
    gpu_hours: float
    margin_hours: float
    pass_cap: int


@dataclass(frozen=True)
class FamilyConfig:
    family: str
    model_id: str
    revision: str
    tokenizer_id: str
    tokenizer_revision: str
    precision: str  # "bfloat16" | "float16" | "float32" (float32 is for CPU tests only)
    device: str
    export_dir: str  # relative to the storage root
    scoring_inference_config: str  # repo-relative path of an InferenceConfig YAML
    label_window_k: int
    arms: list[str]
    seeds: list[int]
    effective_batch: int
    microbatch: int
    validation_anchors: int
    validation_seed: int
    validation_interval_examples: int
    checkpoint_interval_min: float
    max_skipped_steps: int
    plateau_rel: float
    plateau_checks: int
    lora: LoraSettings
    optimizer: OptimizerSettings
    search: SearchSettings
    budget: BudgetSettings


def load_family(path: Path) -> FamilyConfig:
    """Loads a family config and checks that both revisions are full commit hashes.

    Args:
        path: Path of the family YAML file.

    Returns:
        The family config.

    Raises:
        AssertionError: If `revision` or `tokenizer_revision` is not 40 lowercase hex characters,
            or if a search trial is not a whole number of optimizer steps and validation intervals.
            Training asserts both too, but only after the smoke test has used GPU time.
    """
    cfg = load_config(path, FamilyConfig)
    for name in ("revision", "tokenizer_revision"):
        value = getattr(cfg, name)
        assert _HEX40.fullmatch(value), f"{name} must be a 40-character hex commit hash, got {value!r}"
    for name, unit in (("effective_batch", cfg.effective_batch),
                       ("validation_interval_examples", cfg.validation_interval_examples)):
        assert cfg.search.examples % unit == 0, (
            f"search.examples ({cfg.search.examples}) is not a multiple of {name} ({unit})")
    return cfg

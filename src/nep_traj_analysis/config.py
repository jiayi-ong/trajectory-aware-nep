"""Typed run config for LLM-assisted trajectory analysis (design 6.2).

The YAML file is loaded with nep_eval.config.load_config, which refuses unknown
and missing keys. No field has a default: every value is visible in the file.
"""
from dataclasses import dataclass
from pathlib import Path

from nep_eval.config import ConfigError, load_config

__all__ = [
    "ConfigError", "EFFORTS", "LlmConfig", "Prices", "RESUME_IGNORED_FIELDS",
    "SamplingConfig", "TrajectoryAnalysisConfig", "load_analysis_config",
]

EFFORTS = ("low", "medium", "high", "xhigh", "max")

# Fields that may change between sessions of one run without changing any
# output: they control pacing, spending and labelling only (design 6.9).
RESUME_IGNORED_FIELDS = ("description", "llm.concurrency", "llm.max_cost_usd", "llm.progress_interval_s")


@dataclass(frozen=True)
class SamplingConfig:
    """Eligibility filters and the stratified sample (design 6.3)."""

    sampling_seed: int
    coverage_ratio: float
    min_snapshots: int
    max_trajectory_chars: int
    strata_edges: list[int]
    min_per_stratum: int


@dataclass(frozen=True)
class Prices:
    """US dollars per million tokens, copied from the pricing page."""

    input: float
    output: float
    cache_write: float
    cache_read: float


@dataclass(frozen=True)
class LlmConfig:
    """Model, request and runner settings (design 6.8 and 6.9)."""

    model: str
    effort: str
    max_tokens: int
    concurrency: int
    sdk_max_retries: int
    max_attempts: int
    timeout_s: float
    max_cost_usd: float
    progress_interval_s: float
    trajectory_prompt: str
    synthesis_prompt: str
    prices_usd_per_mtok: Prices
    prices_source: str


@dataclass(frozen=True)
class TrajectoryAnalysisConfig:
    """One analysis run."""

    run_id: str
    description: str
    dataset_dir: str
    output_root: str
    results_root: str
    sampling: SamplingConfig
    llm: LlmConfig


def load_analysis_config(path: Path) -> TrajectoryAnalysisConfig:
    """Loads a run config and checks the values the sampling and requests depend on.

    Args:
        path: The YAML config file.

    Returns:
        The config.

    Raises:
        ConfigError: If keys are unknown or missing, or a value is out of range.
    """
    config = load_config(path, TrajectoryAnalysisConfig)
    sampling = config.sampling
    edges = sampling.strata_edges
    # Strata must start where eligibility starts, or some eligible groups
    # would belong to no stratum.
    if not edges or edges[0] != sampling.min_snapshots:
        raise ConfigError(f"sampling.strata_edges: first edge must equal min_snapshots ({sampling.min_snapshots}), got {edges}")
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise ConfigError(f"sampling.strata_edges: must strictly increase, got {edges}")
    if not 0 < sampling.coverage_ratio <= 1:
        raise ConfigError(f"sampling.coverage_ratio: must be in (0, 1], got {sampling.coverage_ratio}")
    if config.llm.concurrency < 1:
        raise ConfigError(f"llm.concurrency: must be at least 1, got {config.llm.concurrency}")
    if config.llm.effort not in EFFORTS:
        raise ConfigError(f"llm.effort: must be one of {EFFORTS}, got {config.llm.effort!r}")
    return config

"""Typed config for the exploratory data-engineering notebooks.

The YAML file (data_engineering/archive/de-exploration-v1/configs/notebooks.yaml) is loaded with
nep_eval.config.load_config, which refuses unknown and missing keys and does
not coerce types. No field has a default, so every value is visible in the
file. Each notebook reads its own section plus the shared ones.
"""
from dataclasses import dataclass
from pathlib import Path

from nep_eval.config import ConfigError, load_config
from nep_eval.provenance import REPO_DIR

__all__ = [
    "BootstrapConfig", "ComputeConfig", "ConfigError", "FORMAT_RULES", "FeaturesConfig", "FormattingConfig", "NotebooksConfig", "ParsingConfig", "PathsConfig", "AdequacyConfig", "HorizonsConfig", "SegmentationConfig", "TypologyConfig",
    "SeedsConfig", "UnitsConfig", "load_notebooks_config", "resolve",
]


@dataclass(frozen=True)
class PathsConfig:
    """Where the notebooks read and write. Relative paths start at the repository root."""

    raw_dir: str
    llm_run_dirs: list[str]
    interim_root: str
    results_dir: str


@dataclass(frozen=True)
class SeedsConfig:
    """One seed per source of randomness, so that changing one leaves the others unchanged."""

    split_seed: int
    subset_seed: int
    audit_seed: int
    bootstrap_seed: int
    clara_seed: int


@dataclass(frozen=True)
class ComputeConfig:
    """Limits for deciding whether a step runs on all the data or on the subset only."""

    full_run_budget_s: float


@dataclass(frozen=True)
class BootstrapConfig:
    """Stream-level bootstrap intervals: whole streams are resampled, never single transitions."""

    n_replicates: int
    confidence: float


@dataclass(frozen=True)
class UnitsConfig:
    """Notebook 01: streams, the developer split, sessions and the exploration subset."""

    split_fractions: list[float]
    split_volume_quantiles: list[float]
    redaction_placeholders: list[str]
    capture_min_gap_s: int
    typing_mode_max_h: float
    overnight_mode_h: list[float]
    kde_bandwidth_factors: list[float]
    compare_session_gaps_h: list[float]
    continuation_max_gap_h: float
    continuation_min_similarity: float
    subset_length_edges: list[int]
    subset_per_stratum: int


@dataclass(frozen=True)
class ParsingConfig:
    """Notebook 02: language family, parse errors, mid-edit states and the two audits."""

    grammars: list[str]
    mid_edit_window_lines: int
    cut_tail_min_lines: int
    cut_tail_restore_share: float
    audit_language_close: int
    audit_language_random: int
    audit_language_lines: int
    audit_truncation_groups: int
    audit_context_lines: int


FORMAT_RULES = ("fmt_layout", "fmt_tokens", "fmt_tokens_no_comments")


@dataclass(frozen=True)
class FormattingConfig:
    """Notebook 03: which formatting rule defines the formatting-collapsed states, and the audit sheet size."""

    collapse_rule: str
    audit_diff_lines: int


@dataclass(frozen=True)
class FeaturesConfig:
    """Notebook 04: boundary features on state transitions."""

    rank_min_transitions: int


@dataclass(frozen=True)
class SegmentationConfig:
    """Notebook 05: change-point segmentation of sessions (run_0002 section 5.4)."""

    lambda_grid: list[float]
    beta_min: float
    beta_max: float
    beta_step: float
    boundary_tolerance: int
    matched_rate_tolerance: float


@dataclass(frozen=True)
class TypologyConfig:
    """Notebook 06: segment descriptors, CLARA k-medoids, the choice of K and the clusterability guard (run_0002 section 5.6)."""

    file_switch_similarity: float
    k_min: int
    k_max: int
    clara_samples: int
    clara_sample_size: int
    stability_replicates: int
    stability_stream_fraction: float
    silhouette_min: float
    jaccard_min: float
    min_type_share: float
    min_type_streams: int
    guard_shuffles: int
    guard_min_gain: float


@dataclass(frozen=True)
class HorizonsConfig:
    """Notebook 07: what a horizon of h states means, and whether resampling hides near returns (run_0002 section 5.3, step 7)."""

    offsets: list[int]
    reference_minutes: float
    clear_return_margin: float
    state_steps: list[int]
    time_steps_s: list[float]
    work_steps_lines: list[float]


@dataclass(frozen=True)
class AdequacyConfig:
    """Notebook 08: training windows, token budgets and evaluation precision per stratum."""

    context_sizes: list[int]
    horizons: list[int]
    paper_training_pairs: int
    chars_per_token: float
    chars_per_token_low: float
    token_budgets: list[int]
    z: float
    target_half_width: float
    developer_cap: int


@dataclass(frozen=True)
class NotebooksConfig:
    """The whole config file: shared sections, then one section per notebook."""

    paths: PathsConfig
    seeds: SeedsConfig
    compute: ComputeConfig
    bootstrap: BootstrapConfig
    units: UnitsConfig
    parsing: ParsingConfig
    formatting: FormattingConfig
    features: FeaturesConfig
    segmentation: SegmentationConfig
    typology: TypologyConfig
    horizons: HorizonsConfig
    adequacy: AdequacyConfig


def resolve(path_text: str) -> Path:
    """Resolves a config path: relative paths are taken from the repository root.

    Args:
        path_text: A path as written in the config.

    Returns:
        An absolute path.
    """
    path = Path(path_text)
    return path if path.is_absolute() else REPO_DIR / path


def load_notebooks_config(path: Path) -> NotebooksConfig:
    """Loads the notebooks config and checks the values that have a fixed meaning.

    Args:
        path: Path of the YAML file.

    Returns:
        The frozen config.

    Raises:
        ConfigError: If a key is unknown or missing, or a value is out of range.
    """
    config = load_config(path, NotebooksConfig)
    units = config.units
    fractions = units.split_fractions
    if len(fractions) != 3 or any(f <= 0 for f in fractions) or abs(sum(fractions) - 1.0) > 1e-9:
        raise ConfigError(f"units.split_fractions must be 3 positive numbers summing to 1, got {fractions}")
    quantiles = units.split_volume_quantiles
    if any(not 0 < q < 1 for q in quantiles) or quantiles != sorted(set(quantiles)):
        raise ConfigError(f"units.split_volume_quantiles must increase strictly inside (0, 1), got {quantiles}")
    low, high = units.overnight_mode_h
    if not units.typing_mode_max_h < low < high:
        raise ConfigError("units: need typing_mode_max_h < overnight_mode_h[0] < overnight_mode_h[1]")
    edges = units.subset_length_edges
    if edges != sorted(set(edges)) or edges[0] < 2:
        raise ConfigError(f"units.subset_length_edges must increase strictly from at least 2, got {edges}")
    if not 0 < config.bootstrap.confidence < 1:
        raise ConfigError(f"bootstrap.confidence must lie in (0, 1), got {config.bootstrap.confidence}")
    unknown = sorted(set(config.parsing.grammars) - {"python", "javascript", "typescript"})
    if unknown:
        raise ConfigError(f"parsing.grammars: unknown grammars {unknown}")
    if config.formatting.collapse_rule not in FORMAT_RULES:
        raise ConfigError(f"formatting.collapse_rule must be one of {FORMAT_RULES}, got {config.formatting.collapse_rule}")
    seg = config.segmentation
    if not seg.lambda_grid or any(value <= 0 for value in seg.lambda_grid):
        raise ConfigError(f"segmentation.lambda_grid must hold positive values, got {seg.lambda_grid}")
    if not (seg.beta_min < seg.beta_max and seg.beta_step > 0 and seg.boundary_tolerance >= 0 and 0 < seg.matched_rate_tolerance < 1):
        raise ConfigError("segmentation: need beta_min < beta_max, beta_step > 0, boundary_tolerance >= 0 and 0 < matched_rate_tolerance < 1")
    ty = config.typology
    if not (2 <= ty.k_min <= ty.k_max and 0 < ty.stability_stream_fraction < 1 and ty.clara_samples >= 1 and ty.guard_shuffles >= 1):
        raise ConfigError("typology: need 2 <= k_min <= k_max, 0 < stability_stream_fraction < 1, clara_samples >= 1, guard_shuffles >= 1")
    hz = config.horizons
    for name, values in [("offsets", hz.offsets), ("state_steps", hz.state_steps), ("time_steps_s", hz.time_steps_s),
                         ("work_steps_lines", hz.work_steps_lines)]:
        if not values or any(v <= 0 for v in values) or list(values) != sorted(values):
            raise ConfigError(f"horizons.{name}: need a non-empty, increasing list of positive values")
    if hz.clear_return_margin <= 0:
        raise ConfigError("horizons.clear_return_margin must be positive (margin > 0 is already the plain definition)")
    ad = config.adequacy
    if not (0 < ad.chars_per_token_low <= ad.chars_per_token and ad.z > 0 and 0 < ad.target_half_width < 0.5
            and min(ad.context_sizes + ad.horizons) >= 1 and min(ad.token_budgets) > 0 and ad.developer_cap >= 1):
        raise ConfigError("adequacy: need 0 < chars_per_token_low <= chars_per_token, z > 0, 0 < target_half_width < 0.5, "
                          "positive context sizes, horizons, budgets and developer_cap")
    return config

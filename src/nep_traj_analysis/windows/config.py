"""Typed run config for labelling windows of clean streams (stream-window labelling design, section 2).

The YAML file is loaded with nep_eval.config.load_config, which refuses unknown and missing keys. No field has a
default: every value is visible in the file. The `llm` section is v1's `LlmConfig`; its `synthesis_prompt` is
required there but not used by window labelling.
"""
from dataclasses import dataclass
from pathlib import Path

from nep_eval.config import ConfigError, load_config
from nep_traj_analysis.config import EFFORTS, LlmConfig


@dataclass(frozen=True)
class WindowSamplingConfig:
    """How streams are cut into windows, and which windows are drawn.

    Attributes:
        seed: Seeds both the reserved-developer rule and the draw of windows.
        reserved_share: The share of developers the hash rule reserves for labelling development (before their
            content clusters are added).
        window_steps: The most labelled steps in one window.
        context_steps: Steps shown before a window's labelled steps (not for a stream's first window). The model
            labels them too, but their labels are kept apart.
        min_steps: Windows with fewer labelled steps are not drawn.
        max_prompt_chars: Windows whose rendered prompt is longer are not drawn.
        windows_per_stratum: Windows drawn from each stratum (family x size band), or all of them if fewer.
        max_windows_per_developer: The most windows of one developer that the run may draw, or None for no limit.
            A few developers hold many of the windows, so without a limit they fill the sample.
        exclude_runs: Earlier runs whose drawn windows cannot be drawn again (read from their windows.csv under
            output_root), so that a new prompt is measured on windows nobody has read. Empty for none.
    """

    seed: int
    reserved_share: float
    window_steps: int
    context_steps: int
    min_steps: int
    max_prompt_chars: int
    windows_per_stratum: int
    max_windows_per_developer: int | None
    exclude_runs: list[str]


@dataclass(frozen=True)
class WindowLabelConfig:
    """One window-labelling run.

    Attributes:
        api_schema: Whether the API enforces the prompt's schema while the model writes (output_config.format).
            If false, the schema is appended to the system prompt instead. Every answer is checked locally either
            way. trajectory_v2's runs used false; trajectory_v3's schema is small enough for the API to enforce.
    """

    run_id: str
    description: str
    clean_streams_dir: str
    output_root: str
    results_root: str
    sampling: WindowSamplingConfig
    api_schema: bool
    llm: LlmConfig


def load_window_config(path: Path) -> WindowLabelConfig:
    """Loads a window-labelling config and checks the values that cutting, drawing and calls depend on.

    Args:
        path: The YAML config file.

    Returns:
        The config.

    Raises:
        ConfigError: If keys are unknown or missing, or a value is out of range.
    """
    config = load_config(path, WindowLabelConfig)
    s = config.sampling
    if not 0 < s.reserved_share <= 1:
        raise ConfigError(f"sampling.reserved_share: must be in (0, 1], got {s.reserved_share}")
    if not 1 <= s.min_steps <= s.window_steps:
        raise ConfigError(f"sampling.min_steps: must be in [1, window_steps], got {s.min_steps}")
    if s.context_steps < 0:
        raise ConfigError(f"sampling.context_steps: must be at least 0, got {s.context_steps}")
    if s.windows_per_stratum < 1:
        raise ConfigError(f"sampling.windows_per_stratum: must be at least 1, got {s.windows_per_stratum}")
    if s.max_windows_per_developer is not None and s.max_windows_per_developer < 1:
        raise ConfigError(f"sampling.max_windows_per_developer: at least 1, or null, got {s.max_windows_per_developer}")
    if config.llm.concurrency < 1:
        raise ConfigError(f"llm.concurrency: must be at least 1, got {config.llm.concurrency}")
    if config.llm.effort not in EFFORTS:
        raise ConfigError(f"llm.effort: must be one of {EFFORTS}, got {config.llm.effort!r}")
    return config

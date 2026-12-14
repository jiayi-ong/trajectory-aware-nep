"""Typed config of one human labelling sheet, and the folders it uses (human labelling design, section 1).

A sheet belongs to one or two window-labelling runs over the same windows: a run and its repeat. It has its own
config, so that a run can have several sheets and the run's own config stays as it was run. The YAML file is loaded
with nep_eval.config.load_config, which refuses unknown and missing keys. No field has a default.
"""
import re
from dataclasses import dataclass
from pathlib import Path

from nep_eval.config import ConfigError, load_config
from nep_traj_analysis.run_files import resolve

ALL = "all"
NAME_PATTERN = r"[A-Za-z0-9_-]+"


@dataclass(frozen=True)
class DrawConfig:
    """Which labelled steps of the runs go on the sheet.

    Attributes:
        stratify_by: An enum field of the prompt's step schema, such as intent_change. A step's stratum is its label
            in the one run, or "both <label>" / "runs differ" over two runs.
        quotas: The number of steps to draw from each stratum, or "all" for every step of the stratum. Strata that
            are not listed are not drawn.
        max_per_window: The most steps drawn from one window, or None for no limit. One step per window spreads a
            small sheet over many histories; "all" needs None, since it cannot honour a limit.
        seed: Seeds the draw and the order of the items.
    """

    stratify_by: str
    quotas: dict[str, int | str]
    max_per_window: int | None
    seed: int


@dataclass(frozen=True)
class SheetConfig:
    """One human labelling sheet.

    Attributes:
        sheet_name: Names the sheet's folders and starts its sheet_id; letters, digits, "_" and "-" only.
        runs: One or two window-labelling runs with the same windows and prompt. The first is the one the human
            labels score and complete; the second, a repeat, only adds to the strata.
        output_root: The raw folder of the runs; the sheet's raw folder goes below the first run's.
        results_root: The results folder of the runs; the sheet's aggregate tables go below the first run's.
        clean_streams_dir: The clean streams the runs were cut from; the sheet rebuilds its windows from them.
    """

    sheet_name: str
    description: str
    runs: list[str]
    output_root: str
    results_root: str
    clean_streams_dir: str
    draw: DrawConfig


@dataclass(frozen=True)
class SheetPaths:
    """The folders of one sheet.

    Attributes:
        sheet_dir: The page; give this folder to the labellers.
        key_dir: The item key and the provenance; keep this folder from the labellers.
        responses_dir: Where the labellers' exported files are collected by hand.
        review_dir: Row-level review tables (one row per step); gitignored like the rest of the raw folder.
        results_dir: Aggregate tables, safe to commit.
    """

    sheet_dir: Path
    key_dir: Path
    responses_dir: Path
    review_dir: Path
    results_dir: Path


def load_sheet_config(path: Path) -> SheetConfig:
    """Loads a sheet config and checks the values the draw depends on.

    Whether each stratum name can occur depends on the prompt's options, so that check is draw.check_quotas.

    Args:
        path: The YAML config file.

    Returns:
        The config.

    Raises:
        ConfigError: If keys are unknown or missing, or a value is out of range.
    """
    config = load_config(path, SheetConfig)
    if not re.fullmatch(NAME_PATTERN, config.sheet_name):
        raise ConfigError(f"sheet_name: letters, digits, '_' and '-' only, got {config.sheet_name!r}")
    if not 1 <= len(config.runs) <= 2 or len(set(config.runs)) != len(config.runs):
        raise ConfigError(f"runs: one run, or a run and its repeat, got {config.runs}")
    d = config.draw
    if not isinstance(d.quotas, dict) or not d.quotas:
        raise ConfigError("draw.quotas: a mapping from stratum to a number of steps or 'all'")
    if d.max_per_window is not None and d.max_per_window < 1:
        raise ConfigError(f"draw.max_per_window: at least 1, or null, got {d.max_per_window}")
    for stratum, quota in d.quotas.items():
        if quota == ALL:
            if d.max_per_window is not None:
                raise ConfigError(f"draw.quotas[{stratum!r}]: 'all' needs max_per_window null")
        elif isinstance(quota, bool) or not isinstance(quota, int) or quota < 1:
            raise ConfigError(f"draw.quotas[{stratum!r}]: a number of at least 1, or 'all', got {quota!r}")
    return config


def sheet_paths(config: SheetConfig) -> SheetPaths:
    """The sheet's folders: <output_root>/<first run>/human/<sheet_name>/... and its results folder."""
    raw = resolve(config.output_root) / config.runs[0] / "human" / config.sheet_name
    return SheetPaths(sheet_dir=raw / "sheet", key_dir=raw / "key", responses_dir=raw / "responses",
                      review_dir=raw / "review",
                      results_dir=resolve(config.results_root) / config.runs[0] / "human" / config.sheet_name)

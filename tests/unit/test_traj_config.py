"""Tests for the trajectory-analysis config (design 6.2)."""
from pathlib import Path

import pytest
import yaml

from nep_traj_analysis.config import ConfigError, load_analysis_config

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "llm-trajectory-analysis" / "configs" / "example.yaml"


def write_variant(tmp_path: Path, path: tuple[str, ...], value: object) -> Path:
    """Writes a copy of example.yaml with one nested key changed, and returns its path."""
    data = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    node = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    out = tmp_path / "variant.yaml"
    out.write_text(yaml.safe_dump(data), encoding="utf-8")
    return out


def test_example_config_loads() -> None:
    """The example config loads and carries the values agreed in the design."""
    config = load_analysis_config(EXAMPLE)
    assert config.sampling.coverage_ratio == 0.02
    assert config.sampling.strata_edges == [2, 4, 9, 22]
    assert config.sampling.min_snapshots == 2
    assert config.sampling.max_trajectory_chars == 80000
    assert config.llm.model == "claude-opus-5-5"
    assert config.llm.effort == "high"


def test_output_root_ignored_results_root_not() -> None:
    """Raw outputs go to a gitignored folder; consolidated results do not."""
    raw = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    ignored = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert f"{Path(raw['output_root']).parts[0]}/" in ignored
    assert f"{Path(raw['results_root']).parts[0]}/" not in ignored


@pytest.mark.parametrize("path, value", [
    (("sampling", "strata_edges"), [3, 4, 9, 22]),
    (("sampling", "strata_edges"), [2, 9, 4]),
    (("sampling", "coverage_ratio"), 0.0),
    (("sampling", "coverage_ratio"), 1.5),
    (("llm", "concurrency"), 0),
    (("llm", "effort"), "extreme"),
])
def test_invalid_values_raise(tmp_path: Path, path: tuple[str, ...], value: object) -> None:
    """Values that would make sampling or requests ill-defined are refused."""
    with pytest.raises(ConfigError):
        load_analysis_config(write_variant(tmp_path, path, value))


def test_unknown_key_raises(tmp_path: Path) -> None:
    """An unknown top-level key is refused, not silently ignored."""
    data = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    data["extra"] = 1
    out = tmp_path / "extra.yaml"
    out.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_analysis_config(out)

"""Tests for the data-engineering notebooks config and the interim-table helpers."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from nep_data.config import ConfigError, load_notebooks_config, resolve
from nep_data.interim import read_provenance, read_table, write_tables
from nep_eval.provenance import REPO_DIR

CONFIG = REPO_DIR / "data_engineering" / "archive" / "de-exploration-v1" / "configs" / "notebooks.yaml"


def write_variant(tmp_path: Path, path: tuple[str, ...], value: object) -> Path:
    """Writes a copy of notebooks.yaml with one nested key changed, and returns its path."""
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    node = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    out = tmp_path / "variant.yaml"
    out.write_text(yaml.safe_dump(data), encoding="utf-8")
    return out


def test_committed_config_loads() -> None:
    """The committed config loads and keeps the paper's 80/10/10 developer split."""
    config = load_notebooks_config(CONFIG)
    assert config.units.split_fractions == [0.8, 0.1, 0.1]
    assert config.units.capture_min_gap_s == 10


def test_interim_root_is_gitignored() -> None:
    """Intermediate tables hold code text, so they must go to a gitignored folder."""
    config = load_notebooks_config(CONFIG)
    ignored = (REPO_DIR / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert f"{Path(config.paths.interim_root).parts[0]}/" in ignored


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("units", "split_fractions"), [0.8, 0.1]),
        (("units", "split_fractions"), [0.8, 0.1, 0.2]),
        (("units", "split_volume_quantiles"), [0.5, 0.25]),
        (("units", "overnight_mode_h"), [0.5, 48.0]),
        (("units", "subset_length_edges"), [1, 4]),
    ],
)
def test_out_of_range_values_raise(tmp_path: Path, path: tuple[str, ...], value: object) -> None:
    """Values with a fixed meaning are range-checked."""
    with pytest.raises(ConfigError):
        load_notebooks_config(write_variant(tmp_path, path, value))


def test_unknown_key_raises(tmp_path: Path) -> None:
    """A misspelled key is refused rather than silently ignored."""
    with pytest.raises(ConfigError):
        load_notebooks_config(write_variant(tmp_path, ("units", "split_fraction"), [0.8, 0.1, 0.1]))


def test_resolve_is_repo_relative() -> None:
    """Relative config paths start at the repository root; absolute ones are kept."""
    assert resolve("data/raw") == REPO_DIR / "data" / "raw"
    assert resolve(str(REPO_DIR)) == REPO_DIR


def test_tables_round_trip_with_version_check(tmp_path: Path) -> None:
    """A table written with a dataset version reads back only under that version."""
    frame = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    write_tables(tmp_path, {"t": frame}, {"dataset_version": "v1", "note": "test"})
    assert read_provenance(tmp_path)["tables"] == {"t": 2}
    pd.testing.assert_frame_equal(read_table(tmp_path, "t", "v1"), frame)
    with pytest.raises(ValueError, match="expected"):
        read_table(tmp_path, "t", "v2")
    with pytest.raises(ValueError, match="no table"):
        read_table(tmp_path, "missing", "v1")


def test_write_requires_dataset_version(tmp_path: Path) -> None:
    """Every interim folder records the raw dataset version it came from."""
    with pytest.raises(ValueError):
        write_tables(tmp_path, {"t": pd.DataFrame()}, {})

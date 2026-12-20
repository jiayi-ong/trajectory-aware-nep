"""Tests for provenance collection."""
from pathlib import Path

import pytest

from nep_eval.provenance import collect_provenance, cpu_rss_bytes


def test_provenance_keys() -> None:
    """All documented keys are present, there is no dirty flag, and numpy has a version string."""
    info = collect_provenance(Path(__file__).parent)
    for key in ("git_commit", "python_version", "platform", "packages", "timestamp_utc"):
        assert key in info
    assert "git_dirty" not in info
    assert isinstance(info["packages"]["numpy"], str)
    assert "PyYAML" not in info["packages"] and "pyyaml" in info["packages"]


def test_provenance_outside_git_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Outside a git repo the commit is None with a non-empty reason."""
    # The temp dir may sit inside a parent git repo (for example a home-directory
    # repo). The ceiling stops git from searching upward past tmp_path's parent.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    info = collect_provenance(tmp_path)
    assert info["git_commit"] is None
    assert isinstance(info["git_commit_reason"], str) and info["git_commit_reason"]


def test_cpu_rss_bytes_positive() -> None:
    """The sampled resident memory is a positive integer."""
    assert cpu_rss_bytes() > 0

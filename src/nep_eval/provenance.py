"""Run provenance: code version, environment and package versions."""
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import psutil

# The repository root (this file is src/nep_eval/provenance.py). The editable
# install keeps the package inside the repository, so git can be read from here.
REPO_DIR = Path(__file__).resolve().parents[2]

# Result key -> distribution name used by importlib.metadata.
# pyyaml is installed under the distribution name "PyYAML".
_PACKAGES: dict[str, str] = {
    "numpy": "numpy",
    "pandas": "pandas",
    "pyarrow": "pyarrow",
    "scipy": "scipy",
    "rapidfuzz": "rapidfuzz",
    "pyyaml": "PyYAML",
    "psutil": "psutil",
    "matplotlib": "matplotlib",
    "torch": "torch",
    "transformers": "transformers",
    "bitsandbytes": "bitsandbytes",
    "tqdm": "tqdm",
}


def _package_version(distribution: str) -> str | None:
    """Return the installed version, or None if the package is not installed."""
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _git(repo_dir: Path, *args: str) -> tuple[int, str, str]:
    """Run git in repo_dir. Returns (return code, stdout, stderr); never raises.

    A missing git executable is reported as return code -1 with a reason.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_dir), *args], capture_output=True, text=True
        )
    except FileNotFoundError as error:
        return -1, "", f"git executable not found: {error}"
    return result.returncode, result.stdout, result.stderr


def collect_provenance(repo_dir: Path) -> dict:
    """Collect code and environment details for a run.

    `git_commit` is None when it cannot be read (for example, no commits yet or
    not a repository); `git_commit_reason` then holds git's stderr. `git_dirty`
    is None when `git status` itself fails.

    Args:
        repo_dir: Directory in which git commands are run.

    Returns:
        A dict with git state, Python and platform strings, package versions
        (None when not installed) and a UTC ISO 8601 timestamp.
    """
    info: dict = {}
    code, out, err = _git(repo_dir, "rev-parse", "HEAD")
    if code == 0:
        info["git_commit"] = out.strip()
    else:
        info["git_commit"] = None
        info["git_commit_reason"] = err.strip() or "git rev-parse failed with no message"

    code, out, _ = _git(repo_dir, "status", "--porcelain")
    info["git_dirty"] = bool(out.strip()) if code == 0 else None

    info["python_version"] = sys.version
    info["platform"] = platform.platform()
    info["packages"] = {key: _package_version(dist) for key, dist in _PACKAGES.items()}
    info["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    return info


def cpu_rss_bytes() -> int:
    """Return this process's resident memory in bytes.

    This is a single sampled reading at the moment of the call, not a peak.
    """
    return psutil.Process().memory_info().rss

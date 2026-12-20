"""Small file helpers shared by the pipeline's command-line steps.

- read_id_file: read a local list of trajectory IDs. ID lists stay in gitignored files
  (for example data/studied/rule_calibration.txt) because this repo is public and DECODE
  IDs must never be committed.
- refuse_to_overwrite: stop a step before it replaces an earlier output.
- file_sha256, git_version: provenance recorded next to outputs (export manifest, detector settings).
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


def read_id_file(path: Path) -> list[str]:
    """Read trajectory IDs from a text file with one ID per line, keeping the file's order.

    Order is kept on purpose: seg.sample adds these IDs first, so their order decides the
    transition numbering (T001, T002, ...) of a labeling kit.

    Raises:
        SystemExit: if the file lists the same ID twice.
    """
    ids = Path(path).read_text(encoding="utf-8").split()
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{path} lists the same trajectory ID more than once")
    return ids


def refuse_to_overwrite(paths: list[Path]) -> None:
    """Stop before any work if one of a step's output files already exists.

    Label sheets and merged labels can hold hours of review work, and exports and
    detector outputs are recorded by hash, so a rerun must never replace them without
    warning. Choose a new --out folder, or move the old files away first.

    Raises:
        SystemExit: listing every output file that already exists.
    """
    existing = [str(p) for p in paths if Path(p).exists()]
    if existing:
        raise SystemExit("refusing to overwrite these existing outputs (choose a new --out, or move them first):\n  "
                         + "\n  ".join(existing))


def file_sha256(p: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_version() -> str:
    """Return this repo's short HEAD commit, with "-dirty" if the working tree has any change.

    Returns "unknown" when git is unavailable. A dirty tree means the commit alone does not
    identify the code that ran, so callers should also record a hash of the code itself.
    """
    try:
        here = Path(__file__).resolve().parent
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True,
                               text=True, check=True).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"

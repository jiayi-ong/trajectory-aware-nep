"""Folder layout of one model family on storage and on the local disk (spec 7)."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FamilyPaths:
    """Paths for one family. Every property returns a path and creates nothing.

    Attributes:
        storage_root: Durable root (Google Drive or a GCP disk).
        local_root: Fast local disk that the training loop writes to first.
        family: Family name, used as the first folder under both roots.
    """

    storage_root: Path
    local_root: Path
    family: str

    @property
    def examples_dir(self) -> Path:
        return self.storage_root / self.family / "examples"

    @property
    def runs_dir(self) -> Path:
        return self.storage_root / self.family / "runs"

    @property
    def local_runs_dir(self) -> Path:
        return self.local_root / self.family / "runs"

    @property
    def decisions_dir(self) -> Path:
        return self.storage_root / self.family / "decisions"

    @property
    def scoring_dir(self) -> Path:
        return self.storage_root / self.family / "scoring"

    @property
    def runs_complete(self) -> Path:
        return self.storage_root / self.family / "runs_complete.json"

    @property
    def scoring_complete(self) -> Path:
        return self.storage_root / self.family / "scoring_complete.json"

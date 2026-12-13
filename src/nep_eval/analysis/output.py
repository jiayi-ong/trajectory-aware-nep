"""Preparing the analysis output folder (design 6.7.1)."""

from pathlib import Path

ALLOWED_EXISTING = {"analysis.ipynb", ".ipynb_checkpoints"}


def prepare_analysis_dir(path: Path) -> None:
    """Creates tables/ and figures/ in the analysis folder.

    The folder may exist only if it holds nothing but the notebook copy
    (analysis.ipynb) and Jupyter's .ipynb_checkpoints, so earlier results are
    never overwritten.

    Raises:
        FileExistsError: Naming the entries that are not allowed.
    """
    if path.exists():
        extra = sorted(p.name for p in path.iterdir() if p.name not in ALLOWED_EXISTING)
        if extra:
            raise FileExistsError(f"{path} already holds {extra}; an analysis folder is never overwritten")
    (path / "tables").mkdir(parents=True)
    (path / "figures").mkdir()

"""Guard: the committed notebook templates carry no outputs (design 8).

An executed template's outputs can hold code from the dataset, such as a
rendered prompt. Code-bearing data must never be committed (design 6.4).
"""

from pathlib import Path

import nbformat

REPO = Path(__file__).resolve().parents[2]


def test_committed_notebooks_have_no_outputs() -> None:
    for folder in ("evaluation/notebooks", "training/notebooks"):
        paths = sorted((REPO / folder).glob("*.ipynb"))
        assert paths, f"no notebooks found in {folder}"  # so a moved folder cannot pass vacuously
        for path in paths:
            for cell in nbformat.read(path, as_version=4).cells:
                if cell.cell_type == "code":
                    assert cell.outputs == [] and cell.execution_count is None, path.name

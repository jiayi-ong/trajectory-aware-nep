"""Runs a notebook headless with nbclient, for the end-to-end tests (design 8).

Every notebook holds all of its settings in its first code cell. A test
changes a setting by replacing an exact piece of text in that cell, for
example 'RUN_ID = "ci_cap3"' with 'RUN_ID = "ci_cap3_2w"'. The notebook file
on disk is never changed.
"""

import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def execute_notebook(
    path: Path, replacements: dict[str, str] | None = None, timeout_s: int = 900,
) -> nbformat.NotebookNode:
    """Executes a notebook headless and returns the executed copy.

    The kernel starts in the notebook's own folder, as it would when a person
    opens the notebook in Jupyter.

    Args:
        path: The notebook file.
        replacements: Exact texts to replace in the first code cell (the
            settings cell), each mapped to its new text. Each key must occur
            there exactly once, so a renamed setting fails loudly instead of
            being silently ignored.
        timeout_s: The longest time one cell may run, in seconds.

    Returns:
        The executed notebook, with its outputs.

    Raises:
        AssertionError: If a replacement key does not occur exactly once in
            the first code cell.
        nbclient.exceptions.CellExecutionError: If a cell raises.
    """
    notebook = nbformat.read(path, as_version=4)
    settings_cell = next(cell for cell in notebook.cells if cell.cell_type == "code")
    for old, new in (replacements or {}).items():
        count = settings_cell.source.count(old)
        assert count == 1, f"{old!r} occurs {count} times in the first code cell of {path.name}; expected once"
        settings_cell.source = settings_cell.source.replace(old, new)

    client = NotebookClient(notebook, timeout=timeout_s, kernel_name="python3")
    # PYTHONUTF8=1: without it, a Windows kernel writes non-ASCII text in the
    # cp1252 code page, which garbles prompts and file contents.
    client.execute(cwd=str(path.parent), env={**os.environ, "PYTHONUTF8": "1"})
    return notebook

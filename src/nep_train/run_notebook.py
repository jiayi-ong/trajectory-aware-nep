"""Runs a notebook headless with nbclient and always saves the executed copy (spec 6.1, 6.5).

`03_score` uses it to run the evaluation notebooks once per model, and the GCP job
runner calls it from the command line:

    python -m nep_train.run_notebook <notebook> <executed copy>

Every notebook holds its settings in its first code cell. A caller changes a setting
by replacing an exact piece of text in that cell; the notebook file on disk is never
changed. This has the same contract as `tests/integration/notebooks.execute_notebook`,
plus the saved copy: a failed run leaves its outputs, and the error, to read later.
"""

import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError


def execute(
    path: Path,
    out_path: Path,
    replacements: dict[str, str] | None = None,
    cwd: Path | None = None,
    timeout_s: int | None = None,
) -> None:
    """Executes a notebook and writes the executed copy to `out_path`, also when a cell raises.

    Args:
        path: The notebook file.
        out_path: Where the executed copy is written. Its folder is created.
        replacements: Exact texts to replace in the first code cell (the settings
            cell), each mapped to its new text. Each key must occur there exactly
            once, so a renamed setting fails loudly instead of being ignored.
        cwd: The kernel's working folder. None means the notebook's own folder, as
            when a person opens the notebook in Jupyter.
        timeout_s: The longest time one cell may run, in seconds. None means no limit.

    Raises:
        AssertionError: If a replacement key does not occur exactly once in the first
            code cell. Nothing is executed or written then.
        nbclient.exceptions.CellExecutionError: If a cell raises, after the copy is written.
    """
    notebook = nbformat.read(path, as_version=4)
    settings_cell = next(cell for cell in notebook.cells if cell.cell_type == "code")
    for old, new in (replacements or {}).items():
        count = settings_cell.source.count(old)
        assert count == 1, f"{old!r} occurs {count} times in the first code cell of {path.name}; expected once"
        settings_cell.source = settings_cell.source.replace(old, new)

    client = NotebookClient(notebook, timeout=timeout_s, kernel_name="python3")
    try:
        # PYTHONUTF8=1: without it, a Windows kernel writes non-ASCII text in the
        # cp1252 code page, which garbles prompts and file contents.
        client.execute(cwd=str(cwd or path.parent), env={**os.environ, "PYTHONUTF8": "1"})
    finally:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(notebook, out_path)


def main(argv: list[str]) -> int:
    """Command-line entry point: `python -m nep_train.run_notebook <notebook> <executed copy>`.

    Returns:
        0 when every cell ran, 1 when a cell raised (the error is printed to stderr).
    """
    if len(argv) != 2:
        print("usage: python -m nep_train.run_notebook <notebook> <executed copy>", file=sys.stderr)
        return 2
    try:
        execute(Path(argv[0]), Path(argv[1]))
    except CellExecutionError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

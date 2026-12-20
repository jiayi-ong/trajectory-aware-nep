"""Saving a finished data-engineering run (protocol §4).

The notebooks, findings and results of `data_engineering/` are live: the next run overwrites them. A saved run is a
copy of their finished state that nothing overwrites. It has two parts:
- the documents, copied to `data_engineering/runs/<run ID>/` and committed;
- the data files, copied read-only to a gitignored folder, with their SHA-256 recorded in the run's `run.yaml`.

`notebooks/13_save_run.ipynb` calls these functions, one step per cell.
"""
import json
import posixpath
import re
import shutil
import stat
from pathlib import Path

from nep_eval.data import file_sha256

__all__ = ["changed_files", "copy_documents", "copy_files", "folder_hashes", "relink"]

# A saved document lies two folders deeper than its live version: in runs/<run ID>/.
EXTRA_DEPTH = "../../"
# A code span is matched first, so that text such as `x[0](1)` is not taken for a link.
CODE_OR_LINK = re.compile(r"`[^`]*`|\]\(([^)\s]+)\)")


def folder_hashes(folder: Path) -> dict[str, str]:
    """SHA-256 of every file under a folder, keyed by its path inside the folder, in sorted order."""
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    return {path.relative_to(folder).as_posix(): file_sha256(path) for path in files}


def changed_files(folder: Path, recorded: dict[str, str]) -> list[str]:
    """Names the files that were edited, removed or added since the hashes were recorded; empty if none were."""
    now = folder_hashes(folder)
    return sorted(name for name in now.keys() | recorded.keys() if now.get(name) != recorded.get(name))


def copy_files(sources: dict[str, Path], destination: Path) -> None:
    """Copies files into a new folder, read-only, and checks each copy against its source.

    Args:
        sources: The path of each file inside the new folder, and the file to copy there.
        destination: The folder to create. An existing folder is never written to.

    Raises:
        FileExistsError: If the destination exists.
        FileNotFoundError: If a source file is missing. Nothing is copied then.
    """
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing: {missing}")
    destination.mkdir(parents=True, exist_ok=False)
    for name, source in sources.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        assert file_sha256(target) == file_sha256(source), f"{name}: the copy differs from its source"
        target.chmod(stat.S_IREAD)


def relink(text: str, document: str, copied: set[str]) -> str:
    """Corrects the Markdown links of a document for its place in `runs/<run ID>/`.

    A link to something that is copied with the run stays as it is. Any other relative link has to climb two
    more folders.

    Args:
        text: The Markdown text.
        document: The document's path inside `data_engineering/`, such as "notebooks/06_continuity.ipynb".
        copied: The files and folders of `data_engineering/` that are copied with the run.

    Returns:
        The text with corrected links.
    """
    def correct(match: re.Match) -> str:
        target = match.group(1)
        if target is None or "://" in target or target.startswith(("#", "mailto:")):
            return match.group(0)
        inside = posixpath.normpath(posixpath.join(posixpath.dirname(document), target.split("#")[0]))
        return match.group(0) if inside.split("/")[0] in copied else f"]({EXTRA_DEPTH}{target})"

    return CODE_OR_LINK.sub(correct, text)


def copy_documents(live: Path, run_folder: Path, names: list[str], skip: frozenset[str] | set[str] = frozenset()) -> None:
    """Copies files and folders of `data_engineering/` into a run's folder, with corrected links.

    Links are corrected in Markdown files and in the Markdown cells of notebooks. Everything else is copied as is.

    Args:
        live: The `data_engineering/` folder.
        run_folder: The run's folder. It may exist, because the run note is written there first.
        names: The files and folders to copy.
        skip: Single files inside those folders to leave out, by their path inside `data_engineering/`.

    Raises:
        FileExistsError: If the run folder already holds one of them.
    """
    existing = [name for name in names if (run_folder / name).exists()]
    if existing:
        raise FileExistsError(f"{run_folder.name} already holds {existing}; a saved run is never overwritten")
    copied = set(names)
    for name in names:
        root = live / name
        for source in [root] if root.is_file() else sorted(path for path in root.rglob("*") if path.is_file()):
            document = source.relative_to(live).as_posix()
            if document in skip:
                continue
            target = run_folder / document
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.suffix == ".md":
                target.write_text(relink(source.read_text(encoding="utf-8"), document, copied), encoding="utf-8", newline="\n")
            elif source.suffix == ".ipynb":
                notebook = json.loads(source.read_text(encoding="utf-8"))
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "markdown":
                        cell["source"] = relink("".join(cell["source"]), document, copied).splitlines(keepends=True)
                target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
            else:
                shutil.copyfile(source, target)

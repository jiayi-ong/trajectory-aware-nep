"""Preparing the analysis output folder and checking what goes into it (design 6.7.1, 6.7.10)."""

from pathlib import Path

from nep_eval.scoring.tables import TEXT_ALLOWED_COLUMNS

ALLOWED_EXISTING = {"analysis.ipynb", ".ipynb_checkpoints"}

# The text columns an analysis table may hold (design 6.4): the scored tables'
# ID, status and reason columns, plus condition labels, metric output names,
# populations, breakdown names and cells, flip classes and a fixed reason
# string. Analysis reads only code-free files, so none of them can hold code.
# The notebook passes this set to assert_code_free; the scored tables keep the
# stricter default.
ANALYSIS_ALLOWED_COLUMNS: frozenset[str] = TEXT_ALLOWED_COLUMNS | frozenset(
    {"label", "label_a", "label_b", "output", "population", "by", "cell",
     "conventional", "novel", "class", "design_effect_reason"})

# The text columns of selection.csv: the analysis list plus the string columns
# of the index table from scan_scored (design 6.7.2). They hold IDs, versions,
# run settings and hashes. "prompt" is the name of the prompt template, not a
# prompt; "decoding" is a JSON string of decoding parameters; "metric_names"
# joins metric names with ",". The absolute "path" column is not allowed:
# the notebook drops it before writing.
SELECTION_ALLOWED_COLUMNS: frozenset[str] = ANALYSIS_ALLOWED_COLUMNS | frozenset(
    {"scored_key", "scoring_version", "predictions", "model_id", "revision", "precision",
     "quantization", "prompt", "decoding", "operator", "dataset_sha", "schedule_hash",
     "parser_version", "diff_version", "match_version", "metric_names"})


def shareable_path(path: Path, repo: Path) -> str:
    """Writes a path without its absolute local part.

    Analysis outputs, and the executed notebook saved beside them, may be
    committed, so they must not hold absolute local paths.

    Args:
        path: The path to write.
        repo: The repository root.

    Returns:
        The path relative to repo when it is inside repo ("." for repo
        itself); otherwise, when it is inside the home folder, the path with
        the home folder written as "~"; otherwise only its final folder name,
        for example "scored" for a folder on another drive or on Colab's
        Drive mount. All with forward slashes. Folder names below repo or
        below the home folder are kept as they are.
    """
    path, repo, home = path.resolve(), repo.resolve(), Path.home().resolve()
    if path.is_relative_to(repo):
        return path.relative_to(repo).as_posix()
    if path.is_relative_to(home):
        return "~/" + path.relative_to(home).as_posix()
    # Outside both, nothing marks which part is local, so only the last part is kept.
    return path.name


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

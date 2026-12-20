"""The teacher's step labels (trajectory_v3), read from the labelling runs (protocol DR-07).

A labelling run writes `labels.csv`, one row per step of each labelled window. Rows marked `is_context` are steps
shown to the model before the window, for context only. They are not labels. One label per step is kept: from
the first run in the given order that labels it. Runs labelled with different prompts are refused, because
mixing prompt versions would mix two measurement instruments.
"""
from pathlib import Path

import pandas as pd

__all__ = ["LABEL_COLUMNS", "load_step_labels", "read_reference_labels"]

LABEL_COLUMNS = ["run_id", "window_id", "t", "stream_id", "pos", "source_key", "target_key", "cut", "intent_change",
                 "file_identity", "edit_kind", "confidence", "prompt_sha"]


def load_step_labels(run_dirs: list[Path]) -> pd.DataFrame:
    """Reads the labels of several runs, one label per step.

    Args:
        run_dirs: Run folders holding `labels.csv`, in order of precedence.

    Returns:
        One row per labelled step with LABEL_COLUMNS, keyed by (`source_key`, `target_key`).

    Raises:
        ValueError: If the runs used more than one prompt (`prompt_sha`).
    """
    frames = []
    for folder in run_dirs:
        labels = pd.read_csv(folder / "labels.csv", dtype={"source_key": str, "target_key": str})
        frames.append(labels[~labels["is_context"].astype(bool)][LABEL_COLUMNS])
    labels = pd.concat(frames, ignore_index=True)
    if labels["prompt_sha"].nunique() > 1:
        raise ValueError(f"the runs used {labels['prompt_sha'].nunique()} prompts; label runs must share one prompt")
    return labels.drop_duplicates(["source_key", "target_key"], keep="first").reset_index(drop=True)


def read_reference_labels(path: Path) -> pd.DataFrame:
    """Reads a reference labelling sheet (window_id, t, intent_change, file_identity, edit_kind, note).

    The sheets of the blind second reading write the free-text note unquoted, so a note may hold commas. Each
    line is therefore split at its first five commas only.

    Args:
        path: The CSV file.

    Returns:
        One row per labelled step, with `t` as an integer.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    assert header == ["window_id", "t", "intent_change", "file_identity", "edit_kind", "note"], header
    rows = [line.split(",", 5) for line in lines[1:] if line.strip()]
    table = pd.DataFrame(rows, columns=header)
    table["t"] = table["t"].astype(int)
    return table

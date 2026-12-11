"""A group's own outcome fields.

The outcome fields describe the accepted AI completion that a group follows. Notebook 04 shows that they can be
trusted only on rows whose snapshot no other group holds: on a shared snapshot, the copies carry the outcome fields
of the groups that hold it, shuffled among the copies (notebook 05). So a group's own outcome is read from its
unshared rows.
"""
import pandas as pd

OUTCOME_FIELDS = ("outcome", "outcome_snippet", "outcome_full_snippet", "outcome_full_file")


def own_outcomes(rows: pd.DataFrame) -> pd.DataFrame:
    """Reads each group's own outcome fields from the rows that no other group holds.

    A row is **unshared** when its `edit_completion_id` appears in no other group. A group's own outcome is the
    tuple of the four outcome fields on its unshared rows, when they all carry the same tuple. A missing value is
    compared as a value.

    Args:
        rows: Raw rows with `outcome_completion_id`, `edit_completion_id` and the four outcome fields.

    Returns:
        One row per group, sorted by `outcome_completion_id`: `n_unshared_rows`, `own_status` and the four outcome
        fields. `own_status` is "unique" (one tuple; the fields hold it), "multiple" (the unshared rows disagree;
        the fields are missing) or "undefined" (no unshared row; the fields are missing).
    """
    groups_per_snapshot = rows.groupby("edit_completion_id")["outcome_completion_id"].nunique()
    unshared = rows[rows["edit_completion_id"].map(groups_per_snapshot) == 1]
    n_unshared = unshared.groupby("outcome_completion_id").size()
    tuples = unshared.drop_duplicates(["outcome_completion_id", *OUTCOME_FIELDS])
    n_tuples = tuples.groupby("outcome_completion_id").size()

    own = pd.DataFrame({"outcome_completion_id": sorted(rows["outcome_completion_id"].unique())})
    own["n_unshared_rows"] = own["outcome_completion_id"].map(n_unshared).fillna(0).astype(int)
    tuple_count = own["outcome_completion_id"].map(n_tuples).fillna(0)
    own["own_status"] = "undefined"
    own.loc[tuple_count == 1, "own_status"] = "unique"
    own.loc[tuple_count > 1, "own_status"] = "multiple"
    unique_tuples = tuples[tuples["outcome_completion_id"].map(n_tuples) == 1].set_index("outcome_completion_id")
    for field in OUTCOME_FIELDS:
        own[field] = own["outcome_completion_id"].map(unique_tuples[field])
    return own


def texts_without(text: str, part: str) -> list[str]:
    """Every text obtained by removing one occurrence of `part` from `text`.

    Used to undo the insertion of a completion: if y0 is a state P with the completion o inserted, then P is one of
    `texts_without(y0, o)`. Overlapping occurrences each give one result. The list is in order of position.

    Args:
        text: The text to remove from, such as y0.
        part: The text to remove, such as the completion.

    Returns:
        One text per occurrence of `part`; empty when `part` does not occur.
    """
    results = []
    start = text.find(part)
    while start != -1:
        results.append(text[:start] + text[start + len(part):])
        start = text.find(part, start + 1)
    return results

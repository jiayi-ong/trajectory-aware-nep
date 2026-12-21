"""The construction audit: what each transformation of the data keeps and removes, by declared groupings.

docs/data-engineering.md §12 asks, at every construction step, whether the choices remove particular languages,
edit sizes, reversals or other behaviours disproportionately. The audit compares one table before and after a
step, counted by one grouping at a time. The groupings are declared in protocol.md: family, size band, target-size
bin and reversal presence.
"""
import numpy as np
import pandas as pd

__all__ = ["SIZE_BINS", "audit_table", "size_bin"]

# Target-size bins on line work (protocol rule A), declared before the data was seen.
SIZE_BINS = ["0", "1", "2-5", "6-20", "21-100", ">100"]
_EDGES = [-np.inf, 0.5, 1.5, 5.5, 20.5, 100.5, np.inf]


def size_bin(line_work: pd.Series) -> pd.Series:
    """The target-size bin of each line-work value: 0, 1, 2-5, 6-20, 21-100 or >100 lines.

    Returns:
        An ordered categorical Series aligned with `line_work`.
    """
    return pd.cut(line_work, bins=_EDGES, labels=SIZE_BINS, ordered=True)


def audit_table(before: pd.DataFrame, after: pd.DataFrame, by: str) -> pd.DataFrame:
    """Counts rows before and after one construction step, by one grouping column.

    Args:
        before: The rows before the step.
        after: The rows after it. Both hold the column `by`.
        by: The grouping column.

    Returns:
        One row per group value: `before` and `after` (row counts), `retained` (after / before) and the group's
        share of all rows before and after (`share_before`, `share_after`). A step that removes rows evenly
        keeps every share unchanged.
    """
    counts = pd.DataFrame({"before": before.groupby(by, observed=True).size(),
                           "after": after.groupby(by, observed=True).size()}).fillna(0).astype(int)
    counts["retained"] = counts["after"] / counts["before"]
    counts["share_before"] = counts["before"] / counts["before"].sum()
    counts["share_after"] = counts["after"] / counts["after"].sum()
    return counts.reset_index(names=by)

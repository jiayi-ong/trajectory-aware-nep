"""Metric 2: whole-file line Jaccard."""

import pandas as pd

from nep_eval.diffs import split_lines
from nep_eval.metrics.base import (
    NO_VALID_PREDICTION, OK, UNAVAILABLE, MetricInput, Params, evidence_row,
)
from nep_eval.metrics.common import PooledValue, ratio, require_non_null, valid_rows


def _line_set(text: str) -> set[str]:
    """Returns the unique trimmed non-blank lines of text."""
    stripped = (line.strip() for line in split_lines(text))
    return {line for line in stripped if line != ""}


def line_jaccard(predicted: str, reference: str) -> float:
    """Returns J_i = |A intersect B| / |A union B| (metric 2).

    A and B are the sets of unique, trimmed, non-blank lines of the prediction
    and the immediate target. J_i = 1 when both sets are empty.
    """
    a = _line_set(predicted)
    b = _line_set(reference)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def pooled_jaccard(examples: pd.DataFrame) -> dict[str, PooledValue]:
    """Pools metric 2, J_bar = (1/|E|) * sum_{i in E} J_i.

    E is the valid rows. The jaccard column is null for invalid rows.
    """
    metric = "metric 2 (jaccard_macro)"
    valid = valid_rows(examples, metric)
    require_non_null(valid, ["jaccard"], metric)
    return {
        "jaccard_macro": ratio(
            float(valid["jaccard"].sum()),
            float(len(valid)),
            len(valid),
            "no valid examples",
        )
    }


def jaccard_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for M2: J_i against the immediate target, for valid predictions."""
    if not item.is_valid:
        return [evidence_row(UNAVAILABLE, NO_VALID_PREDICTION, is_valid=False, jaccard=None)]
    return [evidence_row(OK, is_valid=True, jaccard=line_jaccard(item.predicted, item.futures[0]))]


def pool_jaccard(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools M2 with pooled_jaccard (macro mean)."""
    return pooled_jaccard(table)

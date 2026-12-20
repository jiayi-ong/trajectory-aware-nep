"""Metric 3: joint edit precision, recall and micro-F1."""

from collections.abc import Callable

import pandas as pd

from nep_eval.diffs import Block
from nep_eval.matching import match_blocks, match_credit
from nep_eval.metrics.base import (
    NO_VALID_PREDICTION, OK, UNAVAILABLE, MetricInput, Params, blocks_between, evidence_row,
)
from nep_eval.metrics.common import PooledValue, ratio, require_non_null, valid_rows


def pooled_edit(examples: pd.DataFrame) -> dict[str, PooledValue]:
    """Pools metric 3 over valid rows as ratios of sums, not means of ratios.

    Precision = sum M / sum |P|, Recall = sum M / sum |R|,
    F1 = 2 * sum M / (sum |P| + sum |R|). Here M is match_credit,
    |P| is n_pred_blocks and |R| is n_ref_blocks. A zero denominator is
    unavailable, so no-edit rows alone never give a perfect F1.
    """
    metric = "metric 3 (edit F1)"
    valid = valid_rows(examples, metric)
    require_non_null(valid, ["match_credit", "n_pred_blocks", "n_ref_blocks"], metric)
    n = len(valid)
    m = float(valid["match_credit"].sum())
    p = float(valid["n_pred_blocks"].sum())
    r = float(valid["n_ref_blocks"].sum())
    return {
        "edit_precision": ratio(m, p, n, "no predicted edit blocks (sum |P| = 0)"),
        "edit_recall": ratio(m, r, n, "no reference edit blocks (sum |R| = 0)"),
        "edit_f1": ratio(
            2 * m, p + r, n, "no predicted and no reference edit blocks (sum |P| + sum |R| = 0)"
        ),
    }


def edit_match_evidence(
    item: MetricInput, reference: str, credit: Callable[[Block, Block], float]
) -> list[dict]:
    """Evidence shared by M3, A1, A2 and A9: block counts and matched credit M(P, R).

    Args:
        item: The prediction opportunity.
        reference: The state whose anchor-relative edits are the reference:
            y_1 for M3, A1 and A2, and the last observed state for A9.
        credit: The pair credit q of the metric's matching rule.

    Returns:
        One row. n_ref_blocks is always filled; the prediction-side columns
        are null without a valid prediction.
    """
    ref_blocks = list(blocks_between(item.current, reference))
    if not item.is_valid:
        return [evidence_row(UNAVAILABLE, NO_VALID_PREDICTION, is_valid=False,
                             n_ref_blocks=len(ref_blocks), n_pred_blocks=None, match_credit=None)]
    pred_blocks = list(blocks_between(item.current, item.predicted))
    total, _ = match_blocks(pred_blocks, ref_blocks, credit)
    return [evidence_row(OK, is_valid=True, n_ref_blocks=len(ref_blocks),
                         n_pred_blocks=len(pred_blocks), match_credit=total)]


def renamed_edit_pool(table: pd.DataFrame, prefix: str) -> dict[str, PooledValue]:
    """Runs pooled_edit and renames its edit_* outputs to prefix_*."""
    return {name.replace("edit_", f"{prefix}_", 1): value
            for name, value in pooled_edit(table).items()}


def edit_f1_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for M3: joint credit q = L * C * O against the immediate target."""
    return edit_match_evidence(item, item.futures[0], match_credit)


def pool_edit_f1(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools M3 with pooled_edit."""
    return pooled_edit(table)

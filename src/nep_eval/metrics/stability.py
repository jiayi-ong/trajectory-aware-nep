"""M6: stable next-edit micro-F1 (docs/metric-definitions.md, section 4; nep-evaluation 7.2).

Reference stability is decided from the observed trace alone, before matching,
so it never depends on the prediction. Every predicted block stays in the
precision denominator, including transient ones.
"""

from collections.abc import Sequence

import pandas as pd

from nep_eval.diffs import Block
from nep_eval.matching import match_blocks
from nep_eval.metrics.base import (
    CENSORED, NO_VALID_PREDICTION, OK, UNAVAILABLE, MetricInput, Params, blocks_between,
    evidence_row, ok_rows,
)
from nep_eval.metrics.common import PooledValue, ratio
from nep_eval.retention import is_present


def is_stable(
    block: Block, anchor: str, futures: Sequence[str], k: int, gap_allowance: int
) -> bool:
    """True when a next-edit block counts as stable through offset k.

    The block must be present at offsets 1 and k. Between them (offsets
    2..k-1) it may be absent at most gap_allowance times. With gap_allowance 0
    this is "present at every offset 1..k", the definition of R^(k).
    """
    present = [is_present(block, anchor, futures[h - 1]) for h in range(1, k + 1)]
    absences_between = present[1:k - 1].count(False)
    return present[0] and present[k - 1] and absences_between <= gap_allowance


def stable_f1_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for M6: M(P, R^(k)), |P|, |R^(k)| and |R| for one example."""
    k, gap_allowance = int(params["k"]), int(params["gap_allowance"])
    if not item.is_valid:
        return [evidence_row(UNAVAILABLE, NO_VALID_PREDICTION)]
    if item.follow_up < k:
        return [evidence_row(CENSORED, f"follow-up {item.follow_up} is shorter than k = {k}")]
    reference = blocks_between(item.current, item.futures[0])
    stable = [r for r in reference
              if is_stable(r, item.current, item.futures, k, gap_allowance)]
    predicted = list(blocks_between(item.current, item.predicted))
    credit, _ = match_blocks(predicted, stable)
    return [evidence_row(OK, n_pred_blocks=len(predicted), n_ref_blocks=len(reference),
                         n_stable_ref=len(stable), match_credit=credit)]


def pool_stable_f1(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools M6 as ratios of sums over complete-follow-up rows.

    stable_f1 = 2 sum M / (sum |P| + sum |R^(k)|), with stable precision and
    recall, and stable-reference prevalence sum |R^(k)| / sum |R|.
    """
    rows = ok_rows(table)
    n = len(rows)
    m = float(rows["match_credit"].sum()) if n else 0.0
    p = float(rows["n_pred_blocks"].sum()) if n else 0.0
    s = float(rows["n_stable_ref"].sum()) if n else 0.0
    r = float(rows["n_ref_blocks"].sum()) if n else 0.0
    return {
        "stable_f1": ratio(2 * m, p + s, n, "no predicted and no stable reference blocks"),
        "stable_precision": ratio(m, p, n, "no predicted blocks"),
        "stable_recall": ratio(m, s, n, "no stable reference blocks"),
        "stable_reference_prevalence": ratio(s, r, n, "no reference blocks"),
    }

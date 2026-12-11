"""M7 Future@W, A5 exact match within H and A9 terminal edit alignment.

Definitions: docs/metric-definitions.md, section 4; nep-evaluation 7.4 and 7.8.
Window metrics use the complete-window population: a trace too short to show a
miss is censored, so that short traces never keep their hits and drop their misses.
"""

import pandas as pd

from nep_eval.matching import match_blocks, match_credit
from nep_eval.metrics.base import (
    CENSORED, NO_VALID_PREDICTION, OK, UNAVAILABLE, MetricInput, Params, blocks_between,
    evidence_row, ok_rows,
)
from nep_eval.metrics.common import PooledValue, ratio
from nep_eval.metrics.edit_f1 import edit_match_evidence, renamed_edit_pool
from nep_eval.retention import is_present


def future_at_w_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for M7: the best f(j) over j = 1..W, and the offset that gives it.

    f(j) = 2 M(P, R_j^(k)) / (|P| + |R_j^(k)|), where R_j^(k) holds the
    anchor-to-y_j blocks still present at offsets j..j+k-1. An f(j) with an
    empty denominator is undefined and skipped. On ties the earliest offset is kept.
    """
    window, k = int(params["W"]), int(params["k"])
    if not item.is_valid:
        return [evidence_row(UNAVAILABLE, NO_VALID_PREDICTION, future_best=None, best_offset=None)]
    needed = window + k - 1
    if item.follow_up < needed:
        return [evidence_row(CENSORED, f"follow-up {item.follow_up} is shorter than W + k - 1 = {needed}",
                             future_best=None, best_offset=None)]
    predicted = list(blocks_between(item.current, item.predicted))
    best: tuple[float, int] | None = None
    for j in range(1, window + 1):
        durable = [r for r in blocks_between(item.current, item.futures[j - 1])
                   if all(is_present(r, item.current, item.futures[j - 1 + step])
                          for step in range(k))]
        denominator = len(predicted) + len(durable)
        if denominator == 0:
            continue
        credit, _ = match_blocks(predicted, durable)
        f_j = 2 * credit / denominator
        if best is None or f_j > best[0]:
            best = (f_j, j)
    if best is None:
        return [evidence_row(UNAVAILABLE, "no predicted and no durable reference blocks at any offset",
                             future_best=None, best_offset=None)]
    return [evidence_row(OK, future_best=best[0], best_offset=best[1])]


def pool_future_at_w(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools M7 as the macro mean of per-example best scores (not pooled micro-F1)."""
    rows = ok_rows(table)
    total = float(rows["future_best"].sum()) if len(rows) else 0.0
    return {"future_at_w": ratio(total, float(len(rows)), len(rows), "no complete-window examples")}


def exact_within_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for A5: a hit if the whole predicted file equals some y_j with j <= H.

    early_hit is recorded for every row, so the effect of censoring short
    traces can be measured. An invalid output never hits.
    """
    horizon = int(params["H"])
    observed = min(horizon, item.follow_up)
    early_hit = item.is_valid and any(item.predicted == item.futures[j] for j in range(observed))
    if item.follow_up < horizon:
        return [evidence_row(CENSORED, f"follow-up {item.follow_up} is shorter than H = {horizon}",
                             is_valid=item.is_valid, hit=None, early_hit=early_hit)]
    return [evidence_row(OK, is_valid=item.is_valid, hit=int(early_hit), early_hit=early_hit)]


def pool_exact_within(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools A5 as the share of complete-window scheduled rows with a hit."""
    rows = ok_rows(table)
    hits = float(rows["hit"].sum()) if len(rows) else 0.0
    return {"exact_within": ratio(hits, float(len(rows)), len(rows), "no complete-window examples")}


def terminal_f1_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for A9: joint credit (match_v1) against E(x, y_F), the last observed state."""
    return edit_match_evidence(item, item.futures[-1], match_credit)


def pool_terminal_f1(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools A9 into terminal_precision, terminal_recall and terminal_f1."""
    return renamed_edit_pool(table, "terminal")

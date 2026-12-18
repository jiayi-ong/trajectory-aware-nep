"""M8 durable anticipation lead and A8 LeadLines (docs/metric-definitions.md, section 4).

Both are block-level and share one evidence function: each predicted block
gets the start j of its first run of k consecutive present offsets within
1..W (its lead), and the editing work c_j done up to that start (its
LeadLines). The hit rate is always reported with the lead values, because the
lead is conditional on a hit (nep-evaluation 7.5).
"""

import statistics

import pandas as pd

from nep_eval.metrics.base import (
    CENSORED, NO_PREDICTED_BLOCKS, NO_VALID_PREDICTION, OK, UNAVAILABLE, MetricInput, Params,
    blocks_between, evidence_row, ok_rows,
)
from nep_eval.metrics.common import PooledValue, ratio
from nep_eval.retention import cumulative_work, is_present


def first_run_start(present: list[bool], window: int, k: int) -> int | None:
    """Returns the smallest j in 1..window with present at offsets j..j+k-1, or None.

    present[h - 1] says whether the block is present at offset h. A run that
    would reach past the observed offsets is not confirmed.
    """
    for j in range(1, window + 1):
        if j + k - 1 > len(present):
            return None
        if all(present[j - 1:j - 1 + k]):
            return j
    return None


def lead_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for M8 and A8: one row per predicted block.

    A block of a complete window (F >= W + k - 1) is ok, with hit True or
    False. A block of a shorter trace is censored; its lead is still recorded
    when a run was confirmed, for the available-follow-up variant.
    """
    window, k = int(params["W"]), int(params["k"])
    if not item.is_valid:
        return [evidence_row(UNAVAILABLE, NO_VALID_PREDICTION, block_index=None)]
    predicted = blocks_between(item.current, item.predicted)
    if not predicted:
        return [evidence_row(UNAVAILABLE, NO_PREDICTED_BLOCKS, block_index=None)]
    needed = window + k - 1
    complete = item.follow_up >= needed
    observed = min(item.follow_up, needed)
    work = cumulative_work(item.current, item.futures[:observed])
    rows: list[dict] = []
    for index, block in enumerate(predicted):
        present = [is_present(block, item.current, item.futures[h - 1])
                   for h in range(1, observed + 1)]
        lead = first_run_start(present, window, k)
        lead_lines = work[lead] if lead is not None else None
        if complete:
            rows.append(evidence_row(OK, block_index=index, hit=lead is not None,
                                     lead=lead, lead_lines=lead_lines))
        else:
            reason = f"follow-up {item.follow_up} is shorter than W + k - 1 = {needed}"
            rows.append(evidence_row(CENSORED, reason, block_index=index,
                                     hit=True if lead is not None else None,
                                     lead=lead, lead_lines=lead_lines))
    return rows


def _median(values: list[float], n_eligible: int, reason: str) -> PooledValue:
    """A median as a PooledValue. It is not a ratio, so it is stored as median / 1."""
    if not values:
        return PooledValue(None, 0.0, 0.0, n_eligible, reason)
    median = float(statistics.median(values))
    return PooledValue(median, median, 1.0, n_eligible, None)


def _pool_lead_column(table: pd.DataFrame, column: str) -> dict[str, PooledValue]:
    """Pools the hit rate plus the mean and median of one lead column among hits."""
    rows = ok_rows(table)
    hits = rows[rows["hit"].astype(bool)] if len(rows) else rows
    values = [float(v) for v in hits[column]] if len(hits) else []
    no_hits = "no predicted block reached a confirmed run"
    return {
        "lead_hit_rate": ratio(float(len(hits)), float(len(rows)), len(rows),
                               "no predicted blocks with a complete window"),
        f"{column}_mean": ratio(sum(values), float(len(values)), len(values), no_hits),
        f"{column}_median": _median(values, len(values), no_hits),
    }


def pool_lead(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools M8: lead_hit_rate, and lead_mean and lead_median (in snapshots) among hits."""
    return _pool_lead_column(table, "lead")


def pool_lead_lines(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools A8: lead_hit_rate, and lead_lines_mean and lead_lines_median among hits."""
    return _pool_lead_column(table, "lead_lines")

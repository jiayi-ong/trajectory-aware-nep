"""M5 pooled remaining-work reduction and A4 worsening rate."""

import pandas as pd

from nep_eval.metrics.base import (
    NO_VALID_PREDICTION, OK, UNAVAILABLE, MetricInput, Params, evidence_row, work_between,
)
from nep_eval.metrics.common import PooledValue, ratio, require_non_null, valid_rows


def pooled_work(examples: pd.DataFrame) -> dict[str, PooledValue]:
    """Pools metric 5, 1 - sum_{E+} D_i / sum_{E+} W_i.

    E+ is the valid rows with W_i > 0 (work_needed). D_i is work_remaining.
    The numerator stored is sum W - sum D, so value = numerator / denominator
    equals 1 - sum D / sum W. It is a ratio of totals, not a mean of
    per-example reductions.
    """
    metric = "metric 5 (work_reduction)"
    valid = valid_rows(examples, metric)
    require_non_null(valid, ["work_needed", "work_remaining"], metric)
    e_plus = valid[valid["work_needed"] > 0]
    w = float(e_plus["work_needed"].sum())
    d = float(e_plus["work_remaining"].sum())
    return {
        "work_reduction": ratio(
            w - d,
            w,
            len(e_plus),
            "no valid examples with a non-empty target change (E+ empty)",
        )
    }


def work_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for M5 and A4: W = d(x, y_1) always, D = d(prediction, y_1) when valid."""
    needed = work_between(item.current, item.futures[0])
    if not item.is_valid:
        return [evidence_row(UNAVAILABLE, NO_VALID_PREDICTION, is_valid=False,
                             work_needed=needed, work_remaining=None)]
    return [evidence_row(OK, is_valid=True, work_needed=needed,
                         work_remaining=work_between(item.predicted, item.futures[0]))]


def pool_work_reduction(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools M5 with pooled_work."""
    return pooled_work(table)


def pool_worsening_rate(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools A4: the share of E+ rows where D > W. A tie counts as not worse."""
    metric = "A4 (worsening_rate)"
    valid = valid_rows(table, metric)
    require_non_null(valid, ["work_needed", "work_remaining"], metric)
    e_plus = valid[valid["work_needed"] > 0]
    worse = float((e_plus["work_remaining"] > e_plus["work_needed"]).sum())
    return {
        "worsening_rate": ratio(
            worse, float(len(e_plus)), len(e_plus),
            "no valid examples with a non-empty target change (E+ empty)",
        )
    }

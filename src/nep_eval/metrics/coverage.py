"""A10: prediction coverage (docs/metric-definitions.md, section 4)."""

import pandas as pd

from nep_eval.metrics.base import OK, MetricInput, Params, evidence_row
from nep_eval.metrics.common import PooledValue, ratio


def coverage_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for A10: every scheduled example is a row, valid or not."""
    return [evidence_row(OK, is_valid=item.is_valid)]


def pool_coverage(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Coverage = valid / scheduled. A valid unchanged file counts as covered."""
    n_valid = float(table["is_valid"].astype(bool).sum())
    return {"coverage": ratio(n_valid, float(len(table)), len(table), "no scheduled examples")}

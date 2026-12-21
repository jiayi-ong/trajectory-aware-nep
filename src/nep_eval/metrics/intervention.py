"""M4 false-intervention rate and A3 unnecessary lines on no-edit targets."""

import pandas as pd

from nep_eval.metrics.base import (
    NO_VALID_PREDICTION, OK, UNAVAILABLE, MetricInput, Params, blocks_between, evidence_row,
    work_between,
)
from nep_eval.metrics.common import PooledValue, ratio, require_non_null, valid_rows


def pooled_fir(examples: pd.DataFrame) -> dict[str, PooledValue]:
    """Pools metric 4, FIR = sum_{E0} 1[|P_i| > 0] / |E0|.

    E0 is the valid rows with no reference blocks (|R_i| = 0). Also returns
    the no-edit prevalence |E0| / (number of valid rows), which the
    definition asks to be reported next to FIR.
    """
    metric = "metric 4 (FIR)"
    valid = valid_rows(examples, metric)
    require_non_null(valid, ["n_ref_blocks", "n_pred_blocks"], metric)
    e0 = valid[valid["n_ref_blocks"] == 0]
    n_false = float((e0["n_pred_blocks"] > 0).sum())
    return {
        "fir": ratio(
            n_false,
            float(len(e0)),
            len(e0),
            "no valid examples with a no-edit target (E0 empty)",
        ),
        "no_edit_prevalence": ratio(
            float(len(e0)), float(len(valid)), len(valid), "no valid examples"
        ),
    }


def intervention_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for M4 and A3: reference and predicted block counts, and the line work to undo.

    work_remaining is d(prediction, y_1). On a no-edit target y_1 equals the
    anchor line for line, so it counts the lines the prediction changed for nothing.
    """
    n_ref = len(blocks_between(item.current, item.futures[0]))
    if not item.is_valid:
        return [evidence_row(UNAVAILABLE, NO_VALID_PREDICTION, is_valid=False,
                             n_ref_blocks=n_ref, n_pred_blocks=None, work_remaining=None)]
    return [evidence_row(OK, is_valid=True, n_ref_blocks=n_ref,
                         n_pred_blocks=len(blocks_between(item.current, item.predicted)),
                         work_remaining=work_between(item.predicted, item.futures[0]))]


def pool_fir(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools M4 with pooled_fir (FIR and no-edit prevalence)."""
    return pooled_fir(table)


def pool_unnecessary_lines(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools A3: (1/|E0|) * sum over E0 of d(prediction, y_1).

    E0 is the valid rows with no reference blocks, the same population as FIR.
    """
    metric = "A3 (unnecessary_lines)"
    valid = valid_rows(table, metric)
    require_non_null(valid, ["n_ref_blocks", "work_remaining"], metric)
    e0 = valid[valid["n_ref_blocks"] == 0]
    return {
        "unnecessary_lines": ratio(
            float(e0["work_remaining"].sum()), float(len(e0)), len(e0),
            "no valid examples with a no-edit target (E0 empty)",
        )
    }

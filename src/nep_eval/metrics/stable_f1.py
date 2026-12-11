"""Metric 6: stable next-edit F1 under an explicit block retention rule."""

import pandas as pd

from nep_eval.diffs import Block, extract_blocks
from nep_eval.matching import match_blocks
from nep_eval.metrics.common import PooledValue, ratio, require_non_null, valid_rows

RETENTION_VERSION = "retention_v1"
STABLE_K = 2


def retained_blocks(current: str, target: str, later_states: list[str]) -> list[Block]:
    """Keeps immediate blocks that appear unchanged in every current-anchored later diff.

    This is the conservative block persistence proxy described in
    docs/superpowers/plans/2026-12-02-stable-f1.md (metric 6). The immediate
    target is already represented by the reference blocks. `later_states`
    holds the following checkpoints, so one state is required for k=2.
    """
    references = extract_blocks(current, target)
    for state in later_states:
        observed = set(extract_blocks(current, state))
        references = [block for block in references if block in observed]
    return references


def stable_evidence(
    current: str, target: str, predicted: str, later_states: list[str]
) -> tuple[int, float]:
    """Returns stable reference count and match credit after temporal filtering."""
    stable = retained_blocks(current, target, later_states)
    predicted_blocks = extract_blocks(current, predicted)
    credit, _ = match_blocks(predicted_blocks, stable)
    return len(stable), credit


def pooled_stable(examples: pd.DataFrame) -> dict[str, PooledValue]:
    """Pools k=2 precision, recall and F1 from retained counts (metric 6)."""
    valid = valid_rows(examples, "stable_f1")
    eligible = valid[valid["stable_h2_status"] == "ok"]
    require_non_null(eligible, ["n_pred_blocks", "n_ref_stable_h2", "match_credit_stable_h2"],
                     "stable_f1")
    n = len(eligible)
    m = float(eligible["match_credit_stable_h2"].sum())
    p = float(eligible["n_pred_blocks"].sum())
    r = float(eligible["n_ref_stable_h2"].sum())
    return {
        "stable_precision_h2": ratio(m, p, n, "no predicted edit blocks (sum |P| = 0)"),
        "stable_recall_h2": ratio(m, r, n, "no stable reference edit blocks (sum |R2| = 0)"),
        "stable_f1_h2": ratio(2 * m, p + r, n,
                              "no predicted and no stable reference edit blocks (sum |P| + sum |R2| = 0)"),
    }

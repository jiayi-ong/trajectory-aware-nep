"""M9 durability, M10 survival, A6 rollback at H and A7 line burden.

Definitions: docs/metric-definitions.md, section 4; nep-evaluation 7.6. All
four read retention_v1 (nep_eval.retention), so a block's effect is tracked at
its own site in anchor coordinates.
"""

import math

import pandas as pd

from nep_eval.metrics.base import (
    CENSORED, NO_PREDICTED_BLOCKS, NO_VALID_PREDICTION, OK, UNAVAILABLE, MetricInput, Params,
    blocks_between, evidence_row, ok_rows,
)
from nep_eval.metrics.common import PooledValue, ratio
from nep_eval.retention import cumulative_work, is_present, retained_counts, retained_flags

NOT_PRESENT_AT_TARGET = "not present at the immediate target"


def durability_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for M9: the alpha-weighted mean over h = 1..m of r_h.

    r_h is the mean retained fraction rho(p, h) over predicted blocks, and
    m = min(H, F). Rows with F < H are censored but keep their value and m,
    for the available-follow-up variant.
    """
    horizon, alpha = int(params["H"]), float(params["alpha"])
    if not item.is_valid:
        return [evidence_row(UNAVAILABLE, NO_VALID_PREDICTION, durability=None, m=None)]
    predicted = blocks_between(item.current, item.predicted)
    if not predicted:
        return [evidence_row(UNAVAILABLE, NO_PREDICTED_BLOCKS, durability=None, m=None)]
    m = min(horizon, item.follow_up)
    weighted, weights = 0.0, 0.0
    for h in range(1, m + 1):
        fractions = []
        for block in predicted:
            retained, total = retained_counts(block, item.current, item.futures[h - 1])
            fractions.append(retained / total)
        weight = alpha ** (h - 1)
        weighted += weight * sum(fractions) / len(fractions)
        weights += weight
    value = weighted / weights
    if item.follow_up < horizon:
        return [evidence_row(CENSORED, f"follow-up {item.follow_up} is shorter than H = {horizon}",
                             durability=value, m=m)]
    return [evidence_row(OK, durability=value, m=m)]


def pool_durability(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools M9 as the macro mean over complete-window rows."""
    rows = ok_rows(table)
    total = float(rows["durability"].sum()) if len(rows) else 0.0
    return {"durability": ratio(total, float(len(rows)), len(rows),
                                "no predictions with edits and complete follow-up")}


def survival_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for M10: one row per predicted block present at t+1.

    Progress is u_j = c_j - c_1, the line work after the immediate target.
    The event is the first j >= 2 with the block not fully present; a later
    restoration does not undo it. A block still intact at y_F is
    right-censored at u_F (event False).
    """
    if not item.is_valid:
        return [evidence_row(UNAVAILABLE, NO_VALID_PREDICTION, block_index=None)]
    predicted = blocks_between(item.current, item.predicted)
    if not predicted:
        return [evidence_row(UNAVAILABLE, NO_PREDICTED_BLOCKS, block_index=None)]
    work = cumulative_work(item.current, item.futures)
    rows: list[dict] = []
    for index, block in enumerate(predicted):
        if not is_present(block, item.current, item.futures[0]):
            rows.append(evidence_row(UNAVAILABLE, NOT_PRESENT_AT_TARGET, block_index=index))
            continue
        event, duration = False, work[item.follow_up] - work[1]
        for j in range(2, item.follow_up + 1):
            if not is_present(block, item.current, item.futures[j - 1]):
                event, duration = True, work[j] - work[1]
                break
        rows.append(evidence_row(OK, block_index=index, event=event, duration=duration))
    return rows


def kaplan_meier(table: pd.DataFrame) -> pd.DataFrame:
    """Kaplan-Meier curve of M10 over editing progress, with Greenwood standard errors.

    S(b) = product over event times t <= b of (1 - f_t / n_t). n_t counts the
    blocks with duration >= t, so a block censored at t is still at risk there
    (failures come before censorings at a tie).
    se = S * sqrt(sum f_t / (n_t (n_t - f_t))); it is undefined (NaN) once S = 0.

    Returns:
        One row per distinct event time: b, n_at_risk, events, survival, se.
    """
    rows = ok_rows(table)
    durations = [float(d) for d in rows["duration"]] if len(rows) else []
    events = [bool(e) for e in rows["event"]] if len(rows) else []
    event_times = sorted({d for d, e in zip(durations, events) if e})
    curve: list[dict] = []
    survival, greenwood = 1.0, 0.0
    for t in event_times:
        n_at_risk = sum(1 for d in durations if d >= t)
        failures = sum(1 for d, e in zip(durations, events) if e and d == t)
        survival *= 1 - failures / n_at_risk
        if n_at_risk > failures:
            greenwood += failures / (n_at_risk * (n_at_risk - failures))
            se = survival * math.sqrt(greenwood)
        else:
            se = float("nan")
        curve.append({"b": t, "n_at_risk": n_at_risk, "events": failures,
                      "survival": survival, "se": se})
    return pd.DataFrame(curve, columns=["b", "n_at_risk", "events", "survival", "se"])


def pool_survival(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools M10: survival_b{B} for each budget B, and survival = S(primary budget).

    S(B) is a product, not a ratio, so it is stored as S / 1. It is
    unavailable when B lies beyond the largest observed progress, unless the
    curve has already reached 0. survival_events and survival_censored are
    counts of entered blocks, stored as count / 1.
    """
    budgets = [int(b) for b in params["budgets"]]  # type: ignore[union-attr]
    primary_budget = int(params["primary_budget"])  # type: ignore[arg-type]
    assert primary_budget in budgets, "primary_budget must be one of budgets"
    rows = ok_rows(table)
    n_entered = len(rows)
    curve = kaplan_meier(table)
    largest = max(float(d) for d in rows["duration"]) if n_entered else 0.0
    pooled: dict[str, PooledValue] = {}
    for budget in budgets:
        name = f"survival_b{budget}"
        if n_entered == 0:
            pooled[name] = PooledValue(None, 0.0, 0.0, 0, "no block present at the immediate target")
            continue
        steps = curve[curve["b"] <= budget]
        value = float(steps["survival"].iloc[-1]) if len(steps) else 1.0
        if value > 0 and budget > largest:
            pooled[name] = PooledValue(None, 0.0, 0.0, n_entered,
                                       f"B = {budget} is beyond the largest observed progress {largest:g}")
        else:
            pooled[name] = PooledValue(value, value, 1.0, n_entered, None)
    pooled["survival"] = pooled[f"survival_b{primary_budget}"]
    n_events = float(rows["event"].astype(bool).sum()) if n_entered else 0.0
    pooled["survival_events"] = PooledValue(n_events, n_events, 1.0, n_entered, None)
    pooled["survival_censored"] = PooledValue(n_entered - n_events, n_entered - n_events, 1.0,
                                              n_entered, None)
    return pooled


def rollback_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for A6: per predicted block present at t+1, whether it is absent at y_H."""
    horizon = int(params["H"])
    if not item.is_valid:
        return [evidence_row(UNAVAILABLE, NO_VALID_PREDICTION, block_index=None)]
    predicted = blocks_between(item.current, item.predicted)
    if not predicted:
        return [evidence_row(UNAVAILABLE, NO_PREDICTED_BLOCKS, block_index=None)]
    rows: list[dict] = []
    for index, block in enumerate(predicted):
        if not is_present(block, item.current, item.futures[0]):
            rows.append(evidence_row(UNAVAILABLE, NOT_PRESENT_AT_TARGET, block_index=index))
        elif item.follow_up < horizon:
            rows.append(evidence_row(CENSORED, f"follow-up {item.follow_up} is shorter than H = {horizon}",
                                     block_index=index, lost=None))
        else:
            lost = not is_present(block, item.current, item.futures[horizon - 1])
            rows.append(evidence_row(OK, block_index=index, lost=lost))
    return rows


def pool_rollback(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools A6 as sum |L| / sum |I| over blocks present at t+1 with complete follow-up."""
    rows = ok_rows(table)
    lost = float(rows["lost"].astype(bool).sum()) if len(rows) else 0.0
    return {"rollback_at_h": ratio(lost, float(len(rows)), len(rows),
                                   "no block present at the immediate target with complete follow-up")}


def burden_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for A7: predicted added lines never seen, or seen and later lost, by H.

    Each added line of an insert or replace block gets its retained flag at
    h = 1..min(H, F). Deletions add no lines and are not counted.
    """
    horizon = int(params["H"])
    if not item.is_valid:
        return [evidence_row(UNAVAILABLE, NO_VALID_PREDICTION)]
    added_blocks = [b for b in blocks_between(item.current, item.predicted)
                    if b.op in ("insert", "replace")]
    observed = min(horizon, item.follow_up)
    never_seen = later_lost = n_added = 0
    for block in added_blocks:
        # history[h - 1][line] is the retained flag of each added line at offset h.
        history = [retained_flags(block, item.current, item.futures[h - 1])[0]
                   for h in range(1, observed + 1)]
        for line in range(len(history[0])):
            flags = [at_h[line] for at_h in history]
            n_added += 1
            if not any(flags):
                never_seen += 1
            elif not all(flags[flags.index(True):]):
                later_lost += 1
    if n_added == 0:
        return [evidence_row(UNAVAILABLE, "no predicted added lines")]
    values = {"never_seen": never_seen, "later_lost": later_lost, "n_added_lines": n_added}
    if item.follow_up < horizon:
        return [evidence_row(CENSORED, f"follow-up {item.follow_up} is shorter than H = {horizon}",
                             **values)]
    return [evidence_row(OK, **values)]


def pool_line_burden(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools A7 as sum (never seen + later lost) / sum predicted added lines."""
    rows = ok_rows(table)
    burden = float((rows["never_seen"] + rows["later_lost"]).sum()) if len(rows) else 0.0
    lines = float(rows["n_added_lines"].sum()) if len(rows) else 0.0
    return {"line_burden": ratio(burden, lines, len(rows),
                                 "no predicted added lines with complete follow-up")}

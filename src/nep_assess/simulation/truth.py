"""Latent ground truth: what each predicted change really did, read from latent states.

The metrics estimate retention from text (retention_v1 aligns lines). Here the
same quantity is read off the latent states, where every unit's lines are
known. The two agree when the alignment is right; P8 measures where they differ.

Latent retention of a change c of unit u, from status `before` (anchor) to
`after` (prediction), at offset h with u's status s_h:

    removed = lines of u at `before` that are not lines of u at `after`
    added   = lines of u at `after` that are not lines of u at `before`
    rho(c, h) = (#removed lines not at u's place in y_h
                 + #added lines at u's place in y_h) / (#removed + #added)

This mirrors retention_v1's rule (docs/metric-definitions.md, 3.2), but it
compares lines only within the unit's own place, so it cannot be fooled by
the same text elsewhere in the file.
"""

from collections.abc import Sequence

import pandas as pd

from nep_assess.simulation.developer import SimTrajectory
from nep_assess.simulation.policies import Change, Prediction, unit_changes
from nep_assess.simulation.units import LatentState, render, status
from nep_eval.diffs import Block


def change_rho(change: Change, state: LatentState) -> float:
    """Latent retention of one change in one state (formula in the module docstring)."""
    unit = change.unit
    before, after = unit.lines(change.before), unit.lines(change.after)
    removed = [line for line in before if line not in after]
    added = [line for line in after if line not in before]
    total = len(removed) + len(added)
    assert total > 0, "a change must remove or add at least one line"
    # A unit that only a prediction contains is never in a trajectory state,
    # so status() returns None for it: it is inactive in every y_h.
    now = unit.lines(status(state, unit.unit_id))
    retained = sum(line not in now for line in removed) + sum(line in now for line in added)
    return retained / total


def rho_path(change: Change, traj: SimTrajectory, a: int) -> list[float]:
    """Latent retention of a change at offsets h = 1 .. F after anchor a."""
    return [change_rho(change, state) for state in traj.states[a + 1:]]


def prediction_truth(example_id: str, traj: SimTrajectory, a: int,
                     prediction: Prediction) -> list[dict]:
    """One row per latent change of a prediction, with its latent retention path."""
    rows = []
    for index, change in enumerate(prediction.changes):
        rows.append({
            "example_id": example_id, "developer_id": traj.developer_id, "change_index": index,
            "unit_id": change.unit.unit_id, "origin": change.unit.origin, "kind": change.kind,
            "op": change.unit.op if change.before is None or change.after is None else "modify",
            "corrupted": change.corrupted, "matches_next": change.matches_next,
            "rho": rho_path(change, traj, a),
        })
    return rows


def reference_truth(example_id: str, traj: SimTrajectory, a: int) -> list[dict]:
    """One row per next-step change (anchor to y_1), with its latent retention path."""
    rows = []
    for unit_id, before, after in unit_changes(traj, a, a + 1):
        change = Change(traj.units[unit_id], before, after, "reference", False, True)
        rows.append({"example_id": example_id, "developer_id": traj.developer_id,
                     "unit_id": unit_id, "origin": traj.units[unit_id].origin,
                     "rho": rho_path(change, traj, a)})
    return rows


def durable_start(rho: Sequence[float], window: int, k: int) -> int | None:
    """First j in 1..window with rho = 1 at offsets j..j+k-1, or None (the latent Lead)."""
    for j in range(1, window + 1):
        if j + k - 1 > len(rho):
            return None
        if all(r == 1.0 for r in rho[j - 1:j + k - 1]):
            return j
    return None


def latent_next_f1(pred_truth: pd.DataFrame, ref_truth: pd.DataFrame) -> float | None:
    """Latent next-change F1: 2 * exact matches / (predicted changes + next changes), pooled."""
    matches = float(pred_truth["matches_next"].sum()) if len(pred_truth) else 0.0
    denominator = len(pred_truth) + len(ref_truth)
    return 2 * matches / denominator if denominator else None


def latent_durability(pred_truth: pd.DataFrame, horizon: int, alpha: float) -> float | None:
    """Latent analog of M9: macro mean over examples with F >= H of the
    alpha-weighted mean latent retention of their changes."""
    values = []
    for _, group in pred_truth.groupby("example_id"):
        paths = list(group["rho"])
        if len(paths[0]) < horizon:
            continue
        weights = [alpha ** (h - 1) for h in range(1, horizon + 1)]
        r = [sum(p[h - 1] for p in paths) / len(paths) for h in range(1, horizon + 1)]
        values.append(sum(w * x for w, x in zip(weights, r)) / sum(weights))
    return sum(values) / len(values) if values else None


def latent_durable_hit_rate(pred_truth: pd.DataFrame, window: int, k: int) -> float | None:
    """Latent analog of M8's hit rate: share of changes (with a complete window)
    whose lines are all in place for k consecutive offsets starting within W."""
    complete = [rho for rho in pred_truth["rho"] if len(rho) >= window + k - 1]
    hits = sum(durable_start(rho, window, k) is not None for rho in complete)
    return hits / len(complete) if complete else None


def change_spans(traj: SimTrajectory, a: int, changes: Sequence[Change]
                 ) -> list[tuple[int, int]]:
    """Each change's line span in the anchor text (start == end for an insert's gap)."""
    units = dict(traj.units)
    units.update({c.unit.unit_id: c.unit for c in changes})
    _, positions = render(traj.base.lines, units, traj.states[a])
    return [positions[c.unit.unit_id] for c in changes]


def map_blocks_to_changes(blocks: Sequence[Block], spans: Sequence[tuple[int, int]]
                          ) -> list[int | None]:
    """For each text block, the one change whose anchor span it touches, else None.

    A block touches a span when they overlap or meet (block.start <= span end
    and block.end >= span start). None marks a block that touches no change or
    several, which is an alignment failure P8 counts.
    """
    out: list[int | None] = []
    for block in blocks:
        touching = [i for i, (s, e) in enumerate(spans) if block.start <= e and block.end >= s]
        out.append(touching[0] if len(touching) == 1 else None)
    return out

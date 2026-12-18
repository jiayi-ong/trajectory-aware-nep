"""Label check helpers for notebook 01 (spec section 5.12).

The check runs on CPU before any GPU time is spent. It reads the arm B rows of
the training population and decides go or no-go with a fixed stop rule.
"""

import pandas as pd

from nep_eval.anchors import ScheduledItem
from nep_eval.data import Trajectory
from nep_eval.diffs import Block
from nep_eval.metrics.registry import METRICS, evidence_table, resolve_params
from nep_eval.retention import align_to_anchor, retained_counts
from nep_eval.scoring.inputs import build_metric_inputs

# (row name, metric key, parameter overrides). Other parameters keep the registry defaults.
ORACLE_METRICS: list[tuple[str, str, dict[str, object]]] = [
    ("edit F1 (h=1)", "edit_f1", {}),
    ("stable F1 (k=2)", "stable_f1", {"k": 2}),
    ("stable F1 (k=3)", "stable_f1", {"k": 3}),
    ("stable F1 (k=4)", "stable_f1", {"k": 4}),
    ("Future@W", "future_at_w", {}),
]


def _site_restored(block: Block, anchor: str, state: str) -> bool:
    """Returns True when the block's site in the state looks as it did in the anchor."""
    alignment = align_to_anchor(anchor, state)
    lines_at_site = [
        line for line, above, below in alignment.unaligned
        if above + 1 <= block.end and below >= block.start
    ]
    anchor_lines_back = all(i in alignment.aligned_anchor for i in range(block.start, block.end))
    return not lines_at_site and anchor_lines_back


def block_outcome(block: Block, anchor: str, state: str) -> str:
    """Says what happened to a next-step block in a later state.

    This ports the pilot label check of spec section 5.12.

    Args:
        block: An edit block of anchor -> y_1, from extract_blocks.
        anchor: The anchor state x.
        state: The later state, for example y_2.

    Returns:
        "unchanged" if every line effect of the block is still present,
        "undone" if the block's site is back to the anchor,
        "partly_kept" if some but not all line effects are kept,
        "replaced" if none is kept and the site is not back to the anchor.
    """
    kept, total = retained_counts(block, anchor, state)
    if kept == total:
        return "unchanged"
    if _site_restored(block, anchor, state):
        return "undone"
    return "partly_kept" if kept > 0 else "replaced"


def label_shares(table: pd.DataFrame) -> dict[str, float]:
    """Computes the shares that the stop rule and the report read, from arm B rows.

    Args:
        table: Example rows with columns arm, label_equals_next,
            label_equals_current, n_blocks and n_kept.

    Returns:
        differs: share of B rows whose label differs from y_1.
        unchanged_file: share of B rows whose label is the unchanged file x.
        blocks_dropped: share of next-step blocks that B drops, over all B
            rows. It is NaN when the B rows hold no blocks at all.
    """
    rows = table[table["arm"] == "B"]
    assert len(rows) > 0, "no arm B rows"
    total_blocks = int(rows["n_blocks"].sum())
    dropped = float("nan") if total_blocks == 0 else 1 - rows["n_kept"].sum() / total_blocks
    return {
        "differs": float((~rows["label_equals_next"]).mean()),
        "unchanged_file": float(rows["label_equals_current"].mean()),
        "blocks_dropped": float(dropped),
    }


def stop_rule(
    shares: dict[str, float], min_differs: float = 0.10, max_unchanged: float = 0.25,
) -> list[str]:
    """Applies the stop rule of spec section 5.12.

    Args:
        shares: Output of label_shares.
        min_differs: B must differ from y_1 on at least this share.
        max_unchanged: B may be the unchanged file on at most this share.

    Returns:
        The violated conditions: "no_contrast" and/or "mostly_abstention".
        An empty list means go.
    """
    violated: list[str] = []
    if shares["differs"] < min_differs:
        violated.append("no_contrast")
    if shares["unchanged_file"] > max_unchanged:
        violated.append("mostly_abstention")
    return violated


def oracle_scores(
    trajectories: dict[str, Trajectory], rows: pd.DataFrame, observed_h4_ids: set[str], context_cap: int,
) -> pd.DataFrame:
    """Scores y_1 and the arm B label as if they were predictions (spec 5.12).

    Only arm B rows whose example ID is in observed_h4_ids are used. The B label
    is the target text without its closing newline and fence.

    Args:
        trajectories: Trajectories by trajectory_id.
        rows: Example rows with example_id, trajectory_id, developer_id, arm,
            target_text and fence.
        observed_h4_ids: Example IDs of anchors observed at h = 4.
        context_cap: Context cap of the scoring config (only fills the schedule).

    Returns:
        One row per metric and one column per label ("y_1 (arm A)", "B label").
        The table is empty when no anchor is observed at h = 4.
    """
    chosen = rows[(rows["arm"] == "B") & rows["example_id"].isin(observed_h4_ids)].sort_values("example_id")
    if chosen.empty:
        return pd.DataFrame()
    schedule: list[ScheduledItem] = []
    label_a: dict[str, str | None] = {}
    label_b: dict[str, str | None] = {}
    for row in chosen.itertuples():
        t = trajectories[row.trajectory_id]
        a = int(row.example_id.rsplit(":", 1)[1])
        schedule.append(ScheduledItem(
            example_id=row.example_id, candidate_index=0, trajectory_id=row.trajectory_id,
            developer_id=row.developer_id, language=t.language, anchor_index=a,
            requested_context_cap=context_cap, context_length=min(a + 1, context_cap),
            horizon=1, available_follow_up=len(t.steps) - 1 - a))
        label_a[row.example_id] = t.content(a + 1)  # y_1
        label_b[row.example_id] = row.target_text.removesuffix("\n" + row.fence)  # target = label + newline + fence
    scores: dict[str, dict[str, float | None]] = {}
    for column, labels in (("y_1 (arm A)", label_a), ("B label", label_b)):
        inputs = build_metric_inputs(schedule, labels, trajectories)
        values: dict[str, float | None] = {}
        for name, key, overrides in ORACLE_METRICS:
            definition = METRICS[key]
            params = resolve_params(definition, overrides)
            values[name] = definition.pool(evidence_table(definition, inputs, params), params)[definition.primary].value
        scores[column] = values
    return pd.DataFrame(scores)

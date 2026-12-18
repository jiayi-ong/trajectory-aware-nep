"""Label check helpers for notebook 01 (spec section 5.12).

The check runs on CPU before any GPU time is spent. It reads the arm B rows of
the training population and decides go or no-go with a fixed stop rule.
"""

import pandas as pd

from nep_eval.diffs import Block
from nep_eval.retention import align_to_anchor, retained_counts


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

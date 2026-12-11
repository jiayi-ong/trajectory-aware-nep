"""Streams: groups that share snapshots, joined into one ordered sequence of snapshots.

Two groups that hold the same snapshot (`edit_completion_id`) are selections from one developer's recorded history.
Joining every such pair, and every pair joined through a chain of shared snapshots, gives the connected components
of a graph whose nodes are groups and snapshots and whose edges are raw rows. Each component is a **stream**.
This is the construction of data-engineering notebook 01, written again here so that EDA notebooks need no
intermediate files.
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def build_streams(rows: pd.DataFrame) -> pd.DataFrame:
    """Places every snapshot in its stream.

    Streams are numbered 0, 1, ... in the order of their first snapshot, by (timestamp, edit ID). Inside a stream,
    snapshots are ordered by (`edit_timestamp`, `edit_completion_id`), so ties are broken by ID and the result does
    not depend on row order.

    Args:
        rows: Raw rows with `outcome_completion_id`, `edit_completion_id`, `edit_timestamp` and `user_id`.

    Returns:
        One row per snapshot: `edit_completion_id`, `user_id`, `edit_timestamp`, `stream_id`, `stream_pos`,
        sorted by (`stream_id`, `stream_pos`).

    Raises:
        ValueError: If the copies of one snapshot disagree in timestamp or developer, or if a stream joins two
            developers. Either would mean that a shared ID is not one observation.
    """
    copies = rows.groupby("edit_completion_id", sort=True)
    if (copies["edit_timestamp"].nunique() > 1).any() or (copies["user_id"].nunique() > 1).any():
        raise ValueError("the copies of a snapshot disagree in timestamp or developer")
    snapshots = copies.agg(user_id=("user_id", "first"), edit_timestamp=("edit_timestamp", "first")).reset_index()

    # Bipartite graph: nodes 0..G-1 are groups, nodes G..G+S-1 are snapshots; each raw row is an edge.
    group_codes, groups = pd.factorize(rows["outcome_completion_id"], sort=True)
    snapshot_codes = pd.Index(snapshots["edit_completion_id"]).get_indexer(rows["edit_completion_id"])
    n_groups, n_snapshots = len(groups), len(snapshots)
    edges = csr_matrix((np.ones(len(rows)), (group_codes, n_groups + snapshot_codes)),
                       shape=(n_groups + n_snapshots, n_groups + n_snapshots))
    _, component = connected_components(edges, directed=False)
    snapshots["component"] = component[n_groups:]

    snapshots = snapshots.sort_values(["edit_timestamp", "edit_completion_id"]).reset_index(drop=True)
    first_seen = snapshots.drop_duplicates("component")["component"]  # components in order of their first snapshot
    snapshots["stream_id"] = snapshots["component"].map(pd.Series(range(len(first_seen)), index=first_seen.to_numpy()))
    snapshots = snapshots.sort_values(["stream_id", "edit_timestamp", "edit_completion_id"]).reset_index(drop=True)
    snapshots["stream_pos"] = snapshots.groupby("stream_id").cumcount()

    if (snapshots.groupby("stream_id")["user_id"].nunique() > 1).any():
        raise ValueError("a stream joins snapshots of more than one developer")
    return snapshots[["edit_completion_id", "user_id", "edit_timestamp", "stream_id", "stream_pos"]]

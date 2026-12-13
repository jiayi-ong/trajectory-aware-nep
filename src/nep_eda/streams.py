"""Streams: the recorded history of one file, joined from the groups and snapshots that provably belong together.

Two links are proven by the data:
- **A shared snapshot.** The copies of one `edit_completion_id` are one observation (notebook 02), so two groups
  that hold it are selections from one developer's history of one file. Joining every such pair, and every pair
  joined through a chain of shared snapshots, gives the connected components of a graph whose nodes are groups and
  snapshots and whose edges are raw rows (`build_streams`). Notebooks 03-09 and 11 study these components.
- **A request.** The snapshot whose ID equals a group's ID is the file at the request of that group's completion
  (notebooks 02, 04 and 05), so it belongs to the same file as the group's rows. When the two lie in different
  components that follow each other in time, they are one history cut in two, and `stitch_streams` joins them.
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


def stitch_streams(pieces: pd.DataFrame, rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Joins the components of `build_streams` that a request links and that follow each other in time.

    A request link joins the component (piece) that holds the snapshot with ID g to the piece that holds group g's
    rows. The links make a graph over pieces. A connected set of pieces is joined into one stream only when their
    time spans do not overlap (each piece's last timestamp <= the next piece's first): then one piece simply carries
    on from the other. Pieces whose spans overlap stay apart: they hold snapshots of the same moments, and the data
    cannot tell whether they are one file or two copies of it.

    Args:
        pieces: The output of `build_streams`.
        rows: Raw rows with `outcome_completion_id` and `edit_completion_id`.

    Returns:
        (snapshots, links). `snapshots` has one row per snapshot: `edit_completion_id`, `user_id`,
        `edit_timestamp`, `piece_id` (the component of `build_streams`), `stream_id` and `stream_pos`, sorted by
        (`stream_id`, `stream_pos`); streams are numbered in the order of their first snapshot. `links` has one row
        per snapshot whose ID is a group ID: `edit_completion_id`, `request_piece`, `group_piece` and
        `link_status` ("same piece", "stitched" or "overlapping").

    Raises:
        ValueError: If a link joins two developers.
    """
    piece_of = pieces.set_index("edit_completion_id")["stream_id"]
    group_piece = rows.drop_duplicates("outcome_completion_id").set_index("outcome_completion_id")[
        "edit_completion_id"].map(piece_of)
    links = pieces.loc[pieces["edit_completion_id"].isin(group_piece.index), ["edit_completion_id", "stream_id"]]
    links = links.rename(columns={"stream_id": "request_piece"}).reset_index(drop=True)
    links["group_piece"] = links["edit_completion_id"].map(group_piece)
    piece_user = pieces.groupby("stream_id")["user_id"].first()
    if (links["request_piece"].map(piece_user) != links["group_piece"].map(piece_user)).any():
        raise ValueError("a request link joins two developers")

    # Connected sets of pieces over the links that cross pieces.
    parent = {piece: piece for piece in pieces["stream_id"].unique()}

    def find(piece: int) -> int:
        while parent[piece] != piece:
            parent[piece] = parent[parent[piece]]
            piece = parent[piece]
        return piece

    cross = links[links["request_piece"] != links["group_piece"]]
    for a, b in zip(cross["request_piece"], cross["group_piece"]):
        parent[find(a)] = find(b)
    span = pieces.groupby("stream_id")["edit_timestamp"].agg(["min", "max"])
    span["root"] = [find(piece) for piece in span.index]
    span = span.reset_index().sort_values(["root", "min", "max", "stream_id"])
    disjoint = span.groupby("root").apply(
        lambda part: bool((part["max"].to_numpy()[:-1] <= part["min"].to_numpy()[1:]).all()), include_groups=False)
    span["unit"] = [root if disjoint[root] else piece for root, piece in zip(span["root"], span["stream_id"])]
    span["piece_rank"] = span.groupby("unit").cumcount()

    links["link_status"] = ["same piece" if a == b else ("stitched" if disjoint[find(a)] else "overlapping")
                            for a, b in zip(links["request_piece"], links["group_piece"])]

    # A stream is its pieces one after another, each in its own order; pieces never overlap in time.
    snapshots = pieces.rename(columns={"stream_id": "piece_id", "stream_pos": "piece_pos"}).merge(
        span[["stream_id", "unit", "piece_rank"]].rename(columns={"stream_id": "piece_id"}), on="piece_id")
    snapshots = snapshots.sort_values(["unit", "piece_rank", "piece_pos"]).reset_index(drop=True)
    first = snapshots.drop_duplicates("unit").sort_values(["edit_timestamp", "edit_completion_id"])["unit"]
    snapshots["stream_id"] = snapshots["unit"].map(pd.Series(range(len(first)), index=first.to_numpy()))
    snapshots = snapshots.sort_values(["stream_id", "piece_rank", "piece_pos"]).reset_index(drop=True)
    snapshots["stream_pos"] = snapshots.groupby("stream_id").cumcount()
    columns = ["edit_completion_id", "user_id", "edit_timestamp", "piece_id", "stream_id", "stream_pos"]
    return snapshots[columns], links[["edit_completion_id", "request_piece", "group_piece", "link_status"]]

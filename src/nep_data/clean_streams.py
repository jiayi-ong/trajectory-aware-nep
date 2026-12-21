"""Clean file streams from the raw DECODE rows: the EDA's cleaning decisions D1-D10, as composable steps.

This module turns notebook 12 of the EDA (`eda/notebooks/12_cleaning_funnel.ipynb`) into small steps that can be
tested on their own. Every rule and every setting comes from that notebook. The notebook
`data_engineering/notebooks/01_clean_streams.ipynb` runs the steps in order, shows each step's counts, checks them
against the EDA's results, and writes the tables.

The steps, in order:
1. `one_text_per_snapshot` (D1, D2): one row and one text per snapshot.
2. `mark_capture_defects` (D5): snapshots that start mid-line or are truncated are marked to be dropped.
3. `stitch` (D4): pieces that a request links and that follow each other in time become one stream.
4. `stream_table` (D10): each stream's developer, language family and size band.
5. `place_y0` (D6, D7): each group's y0 is resolved and placed in its stream as a state, when it can be.
6. `build_items` and `chain_steps` (D8): the states of each stream in order, and the step between each two.
7. `step_flags` (D9 and the flags of the consolidated findings, section 8): what each step may hide.
8. `states_table` and `steps_table`: the output tables, keyed by state.

`developer_clusters` (notebook 03, section 9) groups developers whose files share content, so that a
developer-disjoint split can keep each cluster on one side.

The tested helpers of `nep_eda` do the work; this module only puts them in order.
"""
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from nep_eda.capture import distinct_neighbours, ends_mid_line, starts_mid_line, truncation_runs
from nep_eda.events import label_steps, place_events, resolve_outcomes
from nep_eda.language import even_sample, snapshot_family, vote_family
from nep_eda.raw import snapshot_table
from nep_eda.redaction import choose_copy, classify_change
from nep_eda.streams import build_streams, stitch_streams
from nep_eda.transitions import change_shape, kept_pairs, return_steps, similarity

# The y0 sources that give a usable text (nep_eda.events.resolve_outcomes).
RESOLVED_SOURCES = ("own", "recovered", "representative")
BYTE_ORDER_MARK = "﻿"
# The four step labels of D8.
STEP_LABELS = ("AI insertion seen", "AI insertion unseen", "possible AI insertion", "developer step")
# The kinds of redaction flip that nep_eda.redaction.flip_kind returns, and the column that counts each.
FLIP_COLUMNS = {"tag to literal": "flips_tag_to_literal", "literal to tag": "flips_literal_to_tag",
                "tag kind change": "flips_tag_kind_change"}


@dataclass(frozen=True)
class CleaningSettings:
    """The settings of the cleaning, with the values of notebooks 03, 07, 08, 10, 11 and 12.

    Attributes:
        raw_dir: Folder of the raw DECODE Parquet files, relative to the repository.
        output_dir: Folder the tables are written to, relative to the repository.
        expected_dataset_version: Prefix of the dataset version the settings were chosen on.
        trunc_min_lines: Notebook 07's truncation rule: the fewest lines a cut must lose.
        trunc_restore_share: Notebook 07: the share of lost lines a later snapshot must restore.
        trunc_max_k: Notebook 07: the most snapshots a truncation may last.
        window_stream_share: Notebook 07: a piece is a window piece when at least this share of its snapshots
            start mid-line. A stratum, not a drop.
        family_per_stream: Notebook 03: snapshots per stream that vote on its language family.
        large_file_chars: Notebook 07: a stream is large when its median snapshot has at least this many characters.
        placeholders: Notebook 11: the redaction tags.
        min_fixed_chars: Notebook 11: the fewest non-blank characters a tagged line must keep outside its tags.
        low_sim: Notebook 08: a step below this similarity is dissimilar.
        return_sim: Notebook 08: a later state at least this similar to an earlier one is a return to it.
        shape_containment: Notebook 08: the containment that makes an A-B-A out step a deletion or an insertion.
        near_sim: Notebook 10: neighbours this similar make a dissimilar y0 an excursion.
        gap_valley_s: Notebook 03: the valley of the gap distribution, in seconds (7.15 h).
        distinct_line_min_chars: Notebook 03: a stripped line this long or longer can link developers.
        distinct_line_max_streams: Notebook 03: ... unless it is in more pieces than this (boilerplate).
        dev_link_min_lines: Notebook 03: shared distinctive lines that link two developers.
    """

    raw_dir: str
    output_dir: str
    expected_dataset_version: str
    trunc_min_lines: int
    trunc_restore_share: float
    trunc_max_k: int
    window_stream_share: float
    family_per_stream: int
    large_file_chars: int
    placeholders: list[str]
    min_fixed_chars: int
    low_sim: float
    return_sim: float
    shape_containment: float
    near_sim: float
    gap_valley_s: int
    distinct_line_min_chars: int
    distinct_line_max_streams: int
    dev_link_min_lines: int


def _neighbour_state(texts: list[str], position: int, copies: list[str], step: int) -> str | None:
    """The nearest text of the piece before (step -1) or after (step 1) a position that is none of the copies."""
    i = position + step
    while 0 <= i < len(texts):
        if texts[i] not in copies:
            return texts[i]
        i += step
    return None


def one_text_per_snapshot(rows: pd.DataFrame, placeholders: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """D1 and D2: one row per snapshot, with one text.

    A snapshot held by several groups has one raw row per group (D1 keeps one). For 83 snapshots the copies differ
    only by redaction; `nep_eda.redaction.choose_copy` picks one by its neighbours in the piece (D2).

    Args:
        rows: Raw rows, as returned by `nep_eda.raw.load_raw`.
        placeholders: The redaction tags.

    Returns:
        (snapshots, pieces). `snapshots` has the columns of `nep_eda.raw.snapshot_table` plus `piece_id`,
        `piece_pos` and `copy_criterion` (how the text was chosen; None when the copies agree), sorted by
        (`piece_id`, `piece_pos`). `pieces` is the output of `nep_eda.streams.build_streams`.
    """
    pieces = build_streams(rows)
    snapshots = (snapshot_table(rows)
                 .merge(pieces[["edit_completion_id", "stream_id", "stream_pos"]]
                        .rename(columns={"stream_id": "piece_id", "stream_pos": "piece_pos"}),
                        on="edit_completion_id", validate="one_to_one")
                 .sort_values(["piece_id", "piece_pos"]).reset_index(drop=True))
    snapshots["copy_criterion"] = None

    copy_texts = rows.groupby("edit_completion_id", sort=False)["edit_full_file"].agg(
        lambda s: list(dict.fromkeys(s)))
    copy_texts = copy_texts[copy_texts.map(len) > 1]
    piece_texts = {p: part["edit_full_file"].tolist() for p, part in snapshots.groupby("piece_id")}
    row_of = pd.Series(snapshots.index, index=snapshots["edit_completion_id"])
    for snapshot_id, copies in copy_texts.items():
        r = row_of[snapshot_id]
        texts, position = piece_texts[snapshots.at[r, "piece_id"]], int(snapshots.at[r, "piece_pos"])
        chosen, criterion = choose_copy(copies, _neighbour_state(texts, position, copies, -1),
                                        _neighbour_state(texts, position, copies, 1), placeholders)
        snapshots.at[r, "edit_full_file"] = copies[chosen]
        snapshots.at[r, "copy_criterion"] = criterion
    return snapshots, pieces


def mark_capture_defects(snapshots: pd.DataFrame, settings: CleaningSettings) -> tuple[pd.DataFrame, set[int]]:
    """D5: marks the snapshots that are capture defects, which the cleaning drops.

    A snapshot is dropped when it starts mid-line against a distinct neighbour (notebook 07's windows), or when it
    is cut at its end or its start and a later snapshot restores the lost lines (notebook 07's truncations).
    Nothing is imputed. A snapshot with no distinct neighbour on one side cannot be tested and is kept.

    Args:
        snapshots: The output of `one_text_per_snapshot`, sorted by (`piece_id`, `piece_pos`).
        settings: The cleaning settings.

    Returns:
        (snapshots, window pieces). The snapshots gain `start_mid_line`, `truncated_end`, `truncated_start`,
        `untestable` and `dropped`. The window pieces are the pieces whose snapshots mostly start mid-line.
    """
    assert snapshots["piece_id"].is_monotonic_increasing, "snapshots must be sorted by piece"
    snapshots = snapshots.copy()
    start_mid, untestable, tail_k, head_k = [], [], [], []
    for _, part in snapshots.groupby("piece_id"):  # sorted by piece, so the lists follow the table order
        texts = part["edit_full_file"].tolist()
        previous, following = distinct_neighbours(texts)
        start_mid += [starts_mid_line(t, texts[p] if p is not None else None)
                      or starts_mid_line(t, texts[n] if n is not None else None)
                      for t, p, n in zip(texts, previous, following)]
        untestable += [p is None or n is None for p, n in zip(previous, following)]
        tail_k += truncation_runs(texts, "tail", settings.trunc_min_lines, settings.trunc_restore_share,
                                  settings.trunc_max_k, require_signature=True)
        head_k += truncation_runs(texts, "head", settings.trunc_min_lines, settings.trunc_restore_share,
                                  settings.trunc_max_k, require_signature=True)
    snapshots["start_mid_line"] = start_mid
    snapshots["truncated_end"] = [k is not None for k in tail_k]
    snapshots["truncated_start"] = [k is not None for k in head_k]
    snapshots["untestable"] = untestable
    snapshots["dropped"] = snapshots["start_mid_line"] | snapshots["truncated_end"] | snapshots["truncated_start"]
    per_piece = snapshots.groupby("piece_id")["start_mid_line"].agg(["size", "sum"])
    window_pieces = set(per_piece.index[(per_piece["size"] >= 2)
                                        & (per_piece["sum"] >= settings.window_stream_share * per_piece["size"])])
    return snapshots, window_pieces


def stitch(snapshots: pd.DataFrame, pieces: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """D4: joins the pieces that a request links into streams, where one simply carries on from the other.

    Args:
        snapshots: Snapshots with `edit_completion_id`.
        pieces: The output of `nep_eda.streams.build_streams`.
        rows: The raw rows.

    Returns:
        The snapshots with `stream_id` and `stream_pos`, sorted by (`stream_id`, `stream_pos`).
    """
    stitched, _ = stitch_streams(pieces, rows)
    return (snapshots.merge(stitched[["edit_completion_id", "stream_id", "stream_pos"]], on="edit_completion_id",
                            validate="one_to_one")
            .sort_values(["stream_id", "stream_pos"]).reset_index(drop=True))


def stream_table(snapshots: pd.DataFrame, window_pieces: set[int], settings: CleaningSettings) -> pd.DataFrame:
    """D10: the developer, language family, size band and window stratum of each stream.

    The family is the vote of up to `family_per_stream` evenly spaced snapshots (notebook 03); "unknown" is its own
    stratum. Like notebook 12, the vote, the median size and the window stratum use every snapshot of the stream,
    dropped ones included.

    Args:
        snapshots: The output of `stitch`, with the columns of `mark_capture_defects`.
        window_pieces: The window pieces of `mark_capture_defects`.
        settings: The cleaning settings.

    Returns:
        One row per stream, indexed by `stream_id`: `developer`, `family`, `median_chars`, `size_band`
        ("< 10k chars" or ">= 10k chars" at the default setting), `window_stream` and `n_snapshots` (kept ones).
    """
    votes = even_sample(snapshots, settings.family_per_stream)
    votes["family"] = [snapshot_family(text) for text in votes["edit_full_file"]]
    by_stream = snapshots.groupby("stream_id")
    streams = pd.DataFrame({
        "developer": by_stream["user_id"].first(),
        "family": vote_family(votes[["stream_id", "family"]]).set_index("stream_id")["family"],
        "median_chars": by_stream["edit_full_file"].agg(lambda t: t.str.len().median()),
        "window_stream": by_stream["piece_id"].agg(lambda p: bool(set(p) & window_pieces)),
        "n_snapshots": (~snapshots["dropped"]).groupby(snapshots["stream_id"]).sum(),
    })
    large = f"{settings.large_file_chars // 1000}k chars"
    streams["size_band"] = np.where(streams["median_chars"] >= settings.large_file_chars, f">= {large}", f"< {large}")
    return streams.rename_axis("stream_id")


def _kept_text(kept_texts: dict[int, list[str]], stream: int, position: float) -> str | None:
    """The kept snapshot at a position of its stream's kept snapshots, or None outside the stream."""
    texts = kept_texts.get(stream, [])
    return texts[int(position)] if 0 <= position < len(texts) else None


def _y0_defect(y: str, p: str | None, n: str | None, settings: CleaningSettings) -> bool:
    """Notebook 10's capture checks of a y0 against its kept neighbours P and N (None when there is none)."""
    moved = any(other is not None and (starts_mid_line(y, other) or starts_mid_line(other, y)) for other in (p, n))
    if p is None or n is None:
        return moved
    truncated = any(truncation_runs([p, y, n], side, settings.trunc_min_lines, settings.trunc_restore_share, 1,
                                    require_signature=True)[1] is not None for side in ("tail", "head"))
    excursion = (similarity(p, n) >= settings.near_sim and similarity(p, y) < settings.low_sim
                 and similarity(y, n) < settings.low_sim)
    return moved or truncated or (ends_mid_line(y, p) and ends_mid_line(y, n)) or excursion


def place_y0(rows: pd.DataFrame, snapshots: pd.DataFrame, settings: CleaningSettings) -> pd.DataFrame:
    """D6 and D7: resolves each group's y0 and decides whether it becomes a state of its stream.

    The y0 sits between P (the last snapshot at or before the acceptance time) and N (the first after). Its slot
    is placed among all snapshots, so a dropped snapshot keeps its place; P, N, the stale check and the capture
    checks use the kept snapshots only, because a dropped snapshot is not a state of the file. The byte-order mark
    that one y0 carries is removed (D2).

    Args:
        rows: The raw rows.
        snapshots: The output of `stitch`, with `dropped`.
        settings: The cleaning settings.

    Returns:
        One row per group: `outcome_completion_id`, `outcome_timestamp`, `y0`, `y0_source`, `stream_id`,
        `next_pos` (the slot: the event goes before this snapshot position of its stream) and `status`: "inserted"
        (a state), "stale" (the developer edited while waiting, so y0 is no state of the file), "capture defect"
        (y0 fails a capture check) or "unresolved" (no usable y0).
    """
    events = resolve_outcomes(rows)
    events["y0"] = events["y0"].str.replace(BYTE_ORDER_MARK, "", regex=False)
    first_snapshot = (rows.sort_values(["edit_timestamp", "edit_completion_id"])
                      .drop_duplicates("outcome_completion_id")
                      .set_index("outcome_completion_id")["edit_completion_id"])
    stream_of = snapshots.set_index("edit_completion_id")["stream_id"]
    events["stream_id"] = events["outcome_completion_id"].map(first_snapshot).map(stream_of)
    resolved = events["y0_source"].isin(RESOLVED_SOURCES)
    assert events.loc[resolved, "y0"].notna().all(), "every resolved y0 is a text"

    events = place_events(snapshots, events).drop(columns=["prev_pos", "tie", "request_pos", "stale"])
    kept = snapshots[~snapshots["dropped"]].copy()
    kept["stream_pos"] = kept.groupby("stream_id").cumcount()
    kept_texts = {stream: part["edit_full_file"].tolist() for stream, part in kept.groupby("stream_id")}
    on_kept = place_events(kept, events.loc[events["stream_id"].isin(set(kept_texts)),
                                            ["outcome_completion_id", "stream_id", "outcome_timestamp"]])
    on_kept = on_kept.set_index("outcome_completion_id")
    stale = events["outcome_completion_id"].map(on_kept["stale"]).fillna(False).astype(bool)

    defect = pd.Series(False, index=events.index)
    check = resolved & ~stale
    for i in events.index[check]:
        group, stream = events.at[i, "outcome_completion_id"], events.at[i, "stream_id"]
        p = _kept_text(kept_texts, stream, on_kept["prev_pos"].get(group, -1))
        n = _kept_text(kept_texts, stream, on_kept["next_pos"].get(group, -1))
        defect[i] = _y0_defect(events.at[i, "y0"], p, n, settings)
    events["status"] = np.select([~resolved, stale, defect], ["unresolved", "stale", "capture defect"], "inserted")
    return events[["outcome_completion_id", "outcome_timestamp", "y0", "y0_source", "stream_id", "next_pos",
                   "status"]]


def build_items(snapshots: pd.DataFrame, events: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """D7 and D8: the snapshots and acceptance events of each stream, in order.

    A snapshot marked as a request (`is_outcome`, renamed `is_accepted_request_state`) whose acceptance is not
    placed in the same stream may be followed by an insertion that cannot be placed (`possible_ai_after`).

    Args:
        snapshots: The output of `stitch`, with the capture columns.
        events: The output of `place_y0`.
        rows: The raw rows.

    Returns:
        One row per item, in stream order: `stream_id`, `slot`, `kind` ("snapshot" or "event"), `group` (the
        event's group, "" for a snapshot), `event_status` ("resolved" for an inserted y0), `possible_ai_after`,
        `is_accepted_request_state`, `text` (None for an event without a state), `time`, `edit_completion_id`,
        `piece_id`, `dropped` and `untestable`.
    """
    group_ids = set(rows["outcome_completion_id"])
    event_stream = events.set_index("outcome_completion_id")["stream_id"]
    request_state = snapshots["is_outcome"].astype(bool)
    acceptance_here = (snapshots["edit_completion_id"].isin(group_ids)
                       & (snapshots["edit_completion_id"].map(event_stream) == snapshots["stream_id"]))
    inserted = events["status"] == "inserted"
    snapshot_items = pd.DataFrame({
        "stream_id": snapshots["stream_id"], "slot": snapshots["stream_pos"].astype(float), "order_t": 0,
        "group": "", "kind": "snapshot", "event_status": None, "possible_ai_after": request_state & ~acceptance_here,
        "is_accepted_request_state": request_state, "text": snapshots["edit_full_file"],
        "time": snapshots["edit_timestamp"], "edit_completion_id": snapshots["edit_completion_id"],
        "piece_id": snapshots["piece_id"].astype(float), "dropped": snapshots["dropped"],
        "untestable": snapshots["untestable"]})
    event_items = pd.DataFrame({
        "stream_id": events["stream_id"], "slot": events["next_pos"] - 0.5, "order_t": events["outcome_timestamp"],
        "group": events["outcome_completion_id"], "kind": "event",
        "event_status": np.where(inserted, "resolved", events["status"]), "possible_ai_after": False,
        "is_accepted_request_state": False, "text": np.where(inserted, events["y0"], None),
        "time": events["outcome_timestamp"], "edit_completion_id": None, "piece_id": np.nan, "dropped": False,
        "untestable": False})
    return (pd.concat([snapshot_items, event_items], ignore_index=True)
            .sort_values(["stream_id", "slot", "order_t", "group"]).reset_index(drop=True))


def _count_between(flag: pd.Series, steps: pd.DataFrame) -> np.ndarray:
    """For each step, the number of flagged items strictly between its source and its target."""
    cumulative = np.concatenate([[0], np.cumsum(flag.to_numpy().astype(int))])
    return cumulative[steps["target"].to_numpy()] - cumulative[steps["source"].to_numpy() + 1]


def chain_steps(items: pd.DataFrame) -> pd.DataFrame:
    """D8: the steps between consecutive states of each stream, labelled by whether they hold an AI insertion.

    The chain is the items that are not dropped. A developer step that jumps over a dropped snapshot marked as a
    request inherits its mark and becomes a possible AI insertion (notebook 12).

    Args:
        items: The output of `build_items`.

    Returns:
        One row per step: `source` and `target` (index labels of `items`), `label`, `stream_id`, `pos` (the
        target's position among the stream's states; the source is at `pos - 1`), `changed` and
        `bridges_dropped`.
    """
    assert items.index.equals(pd.RangeIndex(len(items))), "items must have a range index"
    steps = label_steps(items[~items["dropped"]])
    steps["bridges_dropped"] = _count_between(items["dropped"], steps) > 0
    inherits = (steps["label"] == "developer step") & (
        _count_between(items["dropped"] & items["possible_ai_after"], steps) > 0)
    steps.loc[inherits, "label"] = "possible AI insertion"
    steps["stream_id"] = items.loc[steps["target"], "stream_id"].to_numpy()
    is_state = ~items["dropped"] & items["text"].notna()
    state_pos = items[is_state].groupby("stream_id").cumcount()
    steps["pos"] = state_pos.loc[steps["target"]].to_numpy()
    assert (state_pos.loc[steps["source"]].to_numpy() == steps["pos"].to_numpy() - 1).all(), \
        "a step joins consecutive states"
    text = items["text"].to_numpy()
    steps["changed"] = text[steps["source"]] != text[steps["target"]]
    return steps


def step_flags(steps: pd.DataFrame, items: pd.DataFrame, rows: pd.DataFrame, settings: CleaningSettings
               ) -> pd.DataFrame:
    """D9 and the flags of the consolidated findings, section 8: what each step may hide.

    The flags are for analysis: they say where a step's diff may not be a plain record of the developer's work.
    They do not change any step.

    Args:
        steps: The output of `chain_steps`.
        items: The output of `build_items`.
        rows: The raw rows.
        settings: The cleaning settings.

    Returns:
        A copy of `steps` with: `sim` (1.0 for an unchanged step), `redaction_class` (nep_eda.redaction's classes),
        one count column per flip kind, `whitespace_only`, `order_unknown_tie`, `crosses_stitch`, `merge_created`,
        `dissimilar`, `aba_out_shape` ("deletion", "insertion", "other" or ""), `aba_return_or_inside`, `gap_s`,
        `pause_at_gap_valley`, `from_y0`, `untestable_for_capture` and `any_flag`.
    """
    steps = steps.copy()
    source, target = steps["source"].to_numpy(), steps["target"].to_numpy()
    item_text = items["text"].to_numpy()
    source_text, target_text = item_text[source], item_text[target]
    changed_rows = np.flatnonzero(steps["changed"].to_numpy())

    sim = np.ones(len(steps))
    sim[changed_rows] = [similarity(source_text[k], target_text[k]) for k in changed_rows]
    steps["sim"] = sim
    redaction = np.array(["no change"] * len(steps), dtype=object)
    flips = {column: np.zeros(len(steps), dtype=int) for column in FLIP_COLUMNS.values()}
    for k in changed_rows:
        redaction[k], counts = classify_change(source_text[k], target_text[k], settings.placeholders,
                                               settings.min_fixed_chars)
        for kind, n in counts.items():
            flips[FLIP_COLUMNS[kind]][k] = n
    steps["redaction_class"] = redaction
    for column, values in flips.items():
        steps[column] = values
    squeeze = re.compile(r"\s+")
    whitespace = np.zeros(len(steps), dtype=bool)
    whitespace[changed_rows] = [squeeze.sub("", source_text[k]) == squeeze.sub("", target_text[k])
                                for k in changed_rows]
    steps["whitespace_only"] = whitespace

    # Two kept snapshots with the same second and different texts: their order is a guess (by ID).
    chain = items[~items["dropped"]]
    chain_snapshots = chain[chain["kind"] == "snapshot"]
    tie_pair = (chain_snapshots["stream_id"].eq(chain_snapshots["stream_id"].shift(1))
                & chain_snapshots["time"].eq(chain_snapshots["time"].shift(1))
                & chain_snapshots["text"].ne(chain_snapshots["text"].shift(1)))
    in_tie = set(chain_snapshots.index[tie_pair]) | set(chain_snapshots.index[tie_pair.shift(-1, fill_value=False)])
    steps["order_unknown_tie"] = [s in in_tie or t in in_tie for s, t in zip(source, target)]

    piece_before = items.groupby("stream_id")["piece_id"].ffill().to_numpy()
    piece_after = items.groupby("stream_id")["piece_id"].bfill().to_numpy()
    steps["crosses_stitch"] = ((piece_before[source] != piece_after[target]) & ~np.isnan(piece_before[source])
                               & ~np.isnan(piece_after[target]))

    # A step into a snapshot that no group holds right after its source: the pair exists only because pieces or
    # groups were merged (notebook 08). A y0 is held with its own group's snapshots.
    remaining_ids = set(items.loc[(items["kind"] == "snapshot") & ~items["dropped"], "edit_completion_id"])
    pairs = kept_pairs(rows[rows["edit_completion_id"].isin(remaining_ids)])
    groups_of = rows.groupby("edit_completion_id")["outcome_completion_id"].agg(set)
    kinds, ids, groups = items["kind"].to_numpy(), items["edit_completion_id"].to_numpy(), items["group"].to_numpy()

    def merge_created(s: int, t: int) -> bool:
        if kinds[t] != "snapshot":
            return False
        if kinds[s] == "snapshot":
            return (ids[s], ids[t]) not in pairs
        return groups[s] not in groups_of[ids[t]]

    steps["merge_created"] = [merge_created(s, t) for s, t in zip(source, target)]
    steps["dissimilar"] = sim < settings.low_sim

    # A-B-A: a dissimilar step whose later state returns to its source (notebook 08).
    states = chain[chain["text"].notna()]
    stream_state_texts = {s: part["text"].tolist() for s, part in states.groupby("stream_id")}
    step_at = {(s, p): k for k, (s, p) in enumerate(zip(steps["stream_id"], steps["pos"]))}
    aba_out = np.full(len(steps), "", dtype=object)
    aba_back = np.zeros(len(steps), dtype=bool)
    inside = np.zeros(len(steps), dtype=bool)
    for k in np.flatnonzero(sim < settings.low_sim):
        stream_id, position = steps["stream_id"].iat[k], int(steps["pos"].iat[k])
        back = return_steps(stream_state_texts[stream_id], position, settings.return_sim)
        if back is None:
            continue
        aba_out[k] = change_shape(source_text[k], target_text[k], settings.shape_containment)
        aba_back[step_at[(stream_id, position + back)]] = True
        for q in range(position + 1, position + back):
            inside[step_at[(stream_id, q)]] = True
    steps["aba_out_shape"] = aba_out
    steps["aba_return_or_inside"] = aba_back | inside

    times = items["time"].to_numpy()
    steps["gap_s"] = times[target] - times[source]
    steps["pause_at_gap_valley"] = steps["gap_s"] >= settings.gap_valley_s
    steps["from_y0"] = kinds[source] == "event"
    untestable = items["untestable"].to_numpy()
    steps["untestable_for_capture"] = untestable[source] | untestable[target]
    flag_columns = ["whitespace_only", "order_unknown_tie", "bridges_dropped", "crosses_stitch", "merge_created",
                    "dissimilar", "aba_return_or_inside", "pause_at_gap_valley", "from_y0", "untestable_for_capture"]
    steps["any_flag"] = (steps[flag_columns].any(axis=1)
                         | steps["redaction_class"].isin(["flip only", "flip and real change"])
                         | (steps["aba_out_shape"] != ""))
    return steps


def developer_clusters(snapshots: pd.DataFrame, settings: CleaningSettings) -> pd.DataFrame:
    """Notebook 03, section 9: developers whose files share distinctive lines.

    A line is distinctive when, stripped, it has at least `distinct_line_min_chars` characters and appears in at
    most `distinct_line_max_streams` pieces. Two developers are linked when they share at least
    `dev_link_min_lines` distinctive lines; a cluster is a connected set of linked developers. Whether they are a
    team, users of one source or one person under two IDs cannot be told from the data.

    Args:
        snapshots: One row per snapshot with `piece_id`, `user_id` and `edit_full_file`. Notebook 03 used the
            earliest copy of each snapshot's text (`nep_eda.raw.snapshot_table`), before D2.
        settings: The cleaning settings.

    Returns:
        One row per developer in a cluster of two or more: `developer` and `cluster_id` (numbered from 0 in order
        of the cluster's smallest developer ID), sorted by (`cluster_id`, `developer`).
    """
    line_pieces: dict[str, set[int]] = {}
    for piece, text in zip(snapshots["piece_id"], snapshots["edit_full_file"]):
        for line in {raw.strip() for raw in text.split("\n")}:
            if len(line) >= settings.distinct_line_min_chars:
                line_pieces.setdefault(line, set()).add(piece)
    piece_user = snapshots.groupby("piece_id")["user_id"].first().to_dict()
    pair_lines: Counter = Counter()
    for holders in line_pieces.values():
        if len(holders) > settings.distinct_line_max_streams:
            continue
        users = sorted({piece_user[p] for p in holders})
        for i, a in enumerate(users):
            for b in users[i + 1:]:
                pair_lines[(a, b)] += 1
    developers = sorted(snapshots["user_id"].unique())
    index = {u: i for i, u in enumerate(developers)}
    pairs = [p for p, n in pair_lines.items() if n >= settings.dev_link_min_lines]
    graph = csr_matrix((np.ones(len(pairs)), ([index[a] for a, _ in pairs], [index[b] for _, b in pairs])),
                       shape=(len(developers), len(developers)))
    _, labels = connected_components(graph, directed=False)
    table = pd.DataFrame({"developer": developers, "component": labels})
    size = table.groupby("component")["developer"].transform("size")
    table = table[size >= 2].sort_values("developer")
    order = {c: i for i, c in enumerate(dict.fromkeys(table["component"]))}
    table["cluster_id"] = table["component"].map(order)
    return table[["developer", "cluster_id"]].sort_values(["cluster_id", "developer"]).reset_index(drop=True)


def states_table(items: pd.DataFrame, streams: pd.DataFrame) -> pd.DataFrame:
    """The states of each clean stream, in order: its kept snapshots and its inserted y0s.

    Args:
        items: The output of `build_items`.
        streams: The output of `stream_table`.

    Returns:
        One row per state: `stream_id`, `pos`, `kind` ("snapshot" or "y0"), `state_key` (the snapshot's
        `edit_completion_id`, or "y0:" and the group ID), `text`, `time`, `developer` and
        `is_accepted_request_state`.
    """
    states = items[~items["dropped"] & items["text"].notna()].copy()
    is_y0 = states["kind"] == "event"
    table = pd.DataFrame({
        "stream_id": states["stream_id"],
        "pos": states.groupby("stream_id").cumcount(),
        "kind": np.where(is_y0, "y0", "snapshot"),
        "state_key": np.where(is_y0, "y0:" + states["group"].astype(str), states["edit_completion_id"]),
        "text": states["text"],
        "time": states["time"],
        "developer": states["stream_id"].map(streams["developer"]),
        "is_accepted_request_state": states["is_accepted_request_state"].astype(bool),
    })
    assert table["state_key"].is_unique, "every state has its own key"
    return table.reset_index(drop=True)


def steps_table(steps: pd.DataFrame, states: pd.DataFrame) -> pd.DataFrame:
    """The steps of each clean stream, keyed by their two states, with their labels and flags.

    Args:
        steps: The output of `step_flags`.
        states: The output of `states_table`.

    Returns:
        One row per step: `stream_id`, `pos`, `source_key`, `target_key`, `step_label` and every column that
        `step_flags` adds, sorted by (`stream_id`, `pos`).
    """
    key = states.set_index(["stream_id", "pos"])["state_key"]
    table = steps.drop(columns=["source", "target"]).rename(columns={"label": "step_label"})
    table["source_key"] = key.loc[list(zip(table["stream_id"], table["pos"] - 1))].to_numpy()
    table["target_key"] = key.loc[list(zip(table["stream_id"], table["pos"]))].to_numpy()
    first = ["stream_id", "pos", "source_key", "target_key", "step_label"]
    table = table[first + [c for c in table.columns if c not in first]]
    return table.sort_values(["stream_id", "pos"]).reset_index(drop=True)

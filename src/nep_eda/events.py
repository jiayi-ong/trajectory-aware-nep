"""Accepted completions as events inside streams.

Each group follows one accepted AI completion. Its y0 (`outcome_full_file`) is the file at the request of the
completion with the completion inserted (notebook 04); the snapshot whose ID equals the group's ID, when the data
holds it, is that request state (notebooks 02 and 05). This module resolves each group's y0, places the acceptance
inside its stream, and labels the steps of a stream by whether they hold an AI insertion. Notebook 10 defines and
checks these rules; notebook 12 applies them.
"""
import numpy as np
import pandas as pd

from nep_eda.outcomes import contradicted, own_outcomes, recover_by_elimination, shared_copies

# Stands for a missing value while values are counted and compared; turned back into None in the results.
_NULL = "<null>"


def resolve_outcomes(rows: pd.DataFrame) -> pd.DataFrame:
    """Resolves each group's y0 and completion text, and says where each came from.

    The sources, in order of preference:
    - "own": the group's unshared rows agree on one value (`nep_eda.outcomes.own_outcomes`);
    - "recovered": elimination on the shared snapshots gives one value (`recover_by_elimination`, notebook 05);
    - "representative": the group's unshared rows disagree (one-line variants, notebook 05), and the value on the
      most unshared rows is taken; ties go to the lexicographically first y0, then completion;
    - "conflict": elimination gives disagreeing values;
    - "contradicted": elimination recovered a value that a shared snapshot, read again once every holder has a
      value, cannot hold (`nep_eda.outcomes.contradicted`);
    - "unknown": nothing is known.

    y0 and the completion are resolved separately, with the same sources, so either can be missing alone. The
    `y0_source` column describes y0.

    Args:
        rows: Raw rows with `outcome_completion_id`, `edit_completion_id`, `outcome_timestamp` and the four outcome
            fields.

    Returns:
        One row per group, sorted by `outcome_completion_id`: `outcome_timestamp` (the earliest; notebook 02 found
        one group with two), `y0`, `completion` and `y0_source`.
    """
    own = own_outcomes(rows).set_index("outcome_completion_id")
    unique = own[own["own_status"] == "unique"]
    copies = shared_copies(rows, ["outcome", "outcome_full_file"], null=_NULL)
    values = {}
    sources = {}
    for field, name in (("outcome_full_file", "y0"), ("outcome", "completion")):
        known = dict(zip(unique.index, unique[field].fillna(_NULL)))
        field_copies = [(h, v[field]) for h, v in copies.values()]
        recovered, conflicts, _, _ = recover_by_elimination(field_copies, known)
        blamed = contradicted(field_copies, known, recovered)
        recovered = {g: v for g, v in recovered.items() if g not in blamed}
        values[name] = {**known, **recovered}
        sources[name] = {**{g: "own" for g in known}, **{g: "recovered" for g in recovered},
                         **{g: "conflict" for g in conflicts}, **{g: "contradicted" for g in blamed}}

    # Representatives for groups whose unshared rows disagree and that elimination did not recover.
    groups_per_snapshot = rows.groupby("edit_completion_id")["outcome_completion_id"].nunique()
    unshared = rows[rows["edit_completion_id"].map(groups_per_snapshot) == 1]
    for group in own.index[own["own_status"] == "multiple"]:
        variants = (unshared[unshared["outcome_completion_id"] == group]
                    .groupby(["outcome_full_file", "outcome"], dropna=False).size().reset_index(name="n_rows"))
        variants = variants.fillna(_NULL).sort_values(["n_rows", "outcome_full_file", "outcome"],
                                                      ascending=[False, True, True])
        best = variants.iloc[0]
        for field, name in (("outcome_full_file", "y0"), ("outcome", "completion")):
            if sources[name].get(group) != "recovered":
                values[name][group] = best[field]
                sources[name][group] = "representative"

    resolved = pd.DataFrame({"outcome_completion_id": own.index})
    resolved["outcome_timestamp"] = resolved["outcome_completion_id"].map(
        rows.groupby("outcome_completion_id")["outcome_timestamp"].min())
    for name in ("y0", "completion"):
        usable = {g: (None if v == _NULL else v) for g, v in values[name].items()
                  if sources[name][g] in ("own", "recovered", "representative")}
        resolved[name] = resolved["outcome_completion_id"].map(usable)
    resolved["y0_source"] = resolved["outcome_completion_id"].map(sources["y0"]).fillna("unknown")
    return resolved.sort_values("outcome_completion_id").reset_index(drop=True)


def place_events(snapshots: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Places each acceptance event between two snapshots of its stream, and checks it against its request.

    An event at time t sits after every snapshot recorded at or before t and before every snapshot recorded later.
    So P = the last snapshot with timestamp <= t, and N = the first with timestamp > t. Timestamps are whole
    seconds; a snapshot recorded in the same second as the acceptance is most often the request state itself
    (notebook 10), so ties go before the event.

    When the stream holds the group's request snapshot S (the snapshot whose ID is the group's ID) at or before P,
    y0 is S with the completion inserted (notebook 04). If a snapshot with another text lies between S and the
    event, the developer edited the file while waiting, and y0 matches no state of the file: the event is
    **stale**.

    Args:
        snapshots: Snapshots with `stream_id`, `stream_pos`, `edit_completion_id`, `edit_timestamp` and
            `edit_full_file`, one stream after another.
        events: Events with `outcome_completion_id`, `stream_id` and `outcome_timestamp`.

    Returns:
        A copy of `events` with `prev_pos` (P's position, -1 when no snapshot comes before the event), `next_pos`
        (N's position, equal to the stream's length when none comes after), `tie` (P's timestamp equals t),
        `request_pos` (S's position, -1 when the stream does not hold S at or before P) and `stale`.
    """
    streams = {}
    for stream, part in snapshots.groupby("stream_id"):
        part = part.sort_values("stream_pos")
        streams[stream] = (part["edit_timestamp"].to_numpy(), part["edit_full_file"].tolist(),
                           dict(zip(part["edit_completion_id"], range(len(part)))))
    columns: dict[str, list] = {"prev_pos": [], "next_pos": [], "tie": [], "request_pos": [], "stale": []}
    for group, stream, t in zip(events["outcome_completion_id"], events["stream_id"], events["outcome_timestamp"]):
        times, texts, position = streams[stream]
        n = int(np.searchsorted(times, t, side="right"))
        request = position.get(group, -1)
        if request > n - 1:
            request = -1
        columns["prev_pos"].append(n - 1)
        columns["next_pos"].append(n)
        columns["tie"].append(n > 0 and times[n - 1] == t)
        columns["request_pos"].append(request)
        columns["stale"].append(request >= 0 and any(texts[i] != texts[request] for i in range(request + 1, n)))
    placed = events.copy()
    for name, values in columns.items():
        placed[name] = values
    return placed


def label_steps(items: pd.DataFrame) -> pd.DataFrame:
    """Labels each step between consecutive states of a stream by whether it holds an AI insertion.

    The items of a stream are its snapshots and its acceptance events, in order. A resolved event is a state (its
    y0); an event whose y0 is unresolved or stale is not a state, but the step across it holds an insertion that
    cannot be seen. The labels:
    - "AI insertion seen": the step into a y0 state (P -> y0, or y0 -> y0 when several acceptances share a slot);
    - "AI insertion unseen": the step spans an event with no y0 state;
    - "possible AI insertion": the step leaves a snapshot marked as a request (`is_outcome`) whose acceptance is
      not placed in this stream;
    - "developer step": none of these.

    Args:
        items: One row per item, in stream order, with `stream_id`, `kind` ("snapshot" or "event"),
            `event_status` ("resolved" for a y0 state; anything else for an event without one) and
            `possible_ai_after` (for snapshots).

    Returns:
        One row per step: `source` and `target` (index labels of `items`) and `label`.
    """
    records = []
    last_stream = object()
    last_state, last_possible, unseen = None, False, False
    for index, stream, kind, status, possible in zip(items.index, items["stream_id"], items["kind"],
                                                     items["event_status"], items["possible_ai_after"]):
        if stream != last_stream:
            last_stream, last_state, last_possible, unseen = stream, None, False, False
        if kind == "event" and status != "resolved":
            unseen = last_state is not None
            continue
        if last_state is not None:
            if kind == "event":
                label = "AI insertion seen"
            elif unseen:
                label = "AI insertion unseen"
            elif last_possible:
                label = "possible AI insertion"
            else:
                label = "developer step"
            records.append((last_state, index, label))
        last_state, last_possible, unseen = index, bool(possible) and kind == "snapshot", False
    return pd.DataFrame(records, columns=["source", "target", "label"])

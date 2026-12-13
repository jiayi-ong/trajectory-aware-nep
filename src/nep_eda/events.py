"""Accepted completions as events inside streams.

Each group follows one accepted AI completion. Its y0 (`outcome_full_file`) is the file just after the completion
was accepted, at `outcome_timestamp` (notebook 04). This module resolves each group's y0, places the acceptance
inside the group's stream, and finds the stream steps that contain an acceptance. Notebook 10 defines and checks
these rules; notebook 12 applies them.
"""
import numpy as np
import pandas as pd

from nep_eda.outcomes import own_outcomes, recover_by_elimination, shared_copies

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
        recovered, conflicts, _ = recover_by_elimination(((h, v[field]) for h, v in copies.values()), known)
        values[name] = {**known, **recovered}
        sources[name] = {**{g: "own" for g in known}, **{g: "recovered" for g in recovered},
                         **{g: "conflict" for g in conflicts}}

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
    """Places each acceptance event between two snapshots of its stream.

    An event at time t sits after every snapshot recorded strictly before t and before every snapshot recorded at
    t or later. So P = the last snapshot with timestamp < t, and N = the first with timestamp >= t. When N's
    timestamp equals t (a tie), the order is a convention: timestamps are whole seconds.

    Args:
        snapshots: Snapshots with `stream_id`, `stream_pos` and `edit_timestamp`, in stream order.
        events: Events with `stream_id` and `outcome_timestamp`.

    Returns:
        A copy of `events` with `prev_pos` (P's position, -1 when no snapshot comes before the event), `next_pos`
        (N's position, equal to the stream's length when none comes after) and `tie` (N's timestamp equals t).
    """
    times = {s: part.sort_values("stream_pos")["edit_timestamp"].to_numpy()
             for s, part in snapshots.groupby("stream_id")}
    placed = events.copy()
    next_pos = [int(np.searchsorted(times[s], t, side="left"))
                for s, t in zip(placed["stream_id"], placed["outcome_timestamp"])]
    placed["next_pos"] = next_pos
    placed["prev_pos"] = [n - 1 for n in next_pos]
    placed["tie"] = [n < len(times[s]) and times[s][n] == t
                     for s, t, n in zip(placed["stream_id"], placed["outcome_timestamp"], next_pos)]
    return placed


def transition_events(snapshots: pd.DataFrame, placed: pd.DataFrame) -> pd.DataFrame:
    """Finds, for each stream transition, the acceptance events that fall inside it.

    The transition into the snapshot at position k holds every event with `next_pos` = k. Inside a transition the
    events are ordered by (`outcome_timestamp`, `outcome_completion_id`). The step from the last event to the
    snapshot is the developer's own edit only when the last event's y0 is known; otherwise the step also contains
    an AI insertion that is not visible.

    Args:
        snapshots: Snapshots with `stream_id`, `stream_pos` and `edit_timestamp`.
        placed: Events from `place_events`, with `outcome_completion_id` and a boolean `resolved` (y0 is known).

    Returns:
        One row per transition (snapshots with `stream_pos` >= 1), in stream order: `stream_id`, `stream_pos` (of
        the snapshot the transition leads to), `n_events` and `step_class`, which is "no event",
        "event, last resolved" or "event, last unresolved".
    """
    inside = placed[placed["next_pos"] >= 1].sort_values(["stream_id", "next_pos", "outcome_timestamp",
                                                          "outcome_completion_id"])
    slots = inside.groupby(["stream_id", "next_pos"]).agg(n_events=("resolved", "size"),
                                                          last_resolved=("resolved", "last"))
    steps = snapshots.loc[snapshots["stream_pos"] >= 1, ["stream_id", "stream_pos"]].sort_values(
        ["stream_id", "stream_pos"]).reset_index(drop=True)
    keys = list(zip(steps["stream_id"], steps["stream_pos"]))
    steps["n_events"] = [int(slots["n_events"].get(k, 0)) for k in keys]
    last = [slots["last_resolved"].get(k) for k in keys]
    steps["step_class"] = ["no event" if n == 0 else ("event, last resolved" if r else "event, last unresolved")
                           for n, r in zip(steps["n_events"], last)]
    return steps

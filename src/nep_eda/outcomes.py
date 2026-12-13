"""A group's own outcome fields.

The outcome fields describe the accepted AI completion that a group follows. Notebook 04 shows that they can be
trusted only on rows whose snapshot no other group holds: on a shared snapshot, the copies carry the outcome fields
of the groups that hold it, shuffled among the copies (notebook 05). So a group's own outcome is read from its
unshared rows. For a group without one, notebook 05 recovers it by elimination on the shared snapshots.
"""
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence

import pandas as pd

OUTCOME_FIELDS = ("outcome", "outcome_snippet", "outcome_full_snippet", "outcome_full_file")


def own_outcomes(rows: pd.DataFrame) -> pd.DataFrame:
    """Reads each group's own outcome fields from the rows that no other group holds.

    A row is **unshared** when its `edit_completion_id` appears in no other group. A group's own outcome is the
    tuple of the four outcome fields on its unshared rows, when they all carry the same tuple. A missing value is
    compared as a value.

    Args:
        rows: Raw rows with `outcome_completion_id`, `edit_completion_id` and the four outcome fields.

    Returns:
        One row per group, sorted by `outcome_completion_id`: `n_unshared_rows`, `own_status` and the four outcome
        fields. `own_status` is "unique" (one tuple; the fields hold it), "multiple" (the unshared rows disagree;
        the fields are missing) or "undefined" (no unshared row; the fields are missing).
    """
    groups_per_snapshot = rows.groupby("edit_completion_id")["outcome_completion_id"].nunique()
    unshared = rows[rows["edit_completion_id"].map(groups_per_snapshot) == 1]
    n_unshared = unshared.groupby("outcome_completion_id").size()
    tuples = unshared.drop_duplicates(["outcome_completion_id", *OUTCOME_FIELDS])
    n_tuples = tuples.groupby("outcome_completion_id").size()

    own = pd.DataFrame({"outcome_completion_id": sorted(rows["outcome_completion_id"].unique())})
    own["n_unshared_rows"] = own["outcome_completion_id"].map(n_unshared).fillna(0).astype(int)
    tuple_count = own["outcome_completion_id"].map(n_tuples).fillna(0)
    own["own_status"] = "undefined"
    own.loc[tuple_count == 1, "own_status"] = "unique"
    own.loc[tuple_count > 1, "own_status"] = "multiple"
    unique_tuples = tuples[tuples["outcome_completion_id"].map(n_tuples) == 1].set_index("outcome_completion_id")
    for field in OUTCOME_FIELDS:
        own[field] = own["outcome_completion_id"].map(unique_tuples[field])
    return own


def texts_without(text: str, part: str) -> list[str]:
    """Every text obtained by removing one occurrence of `part` from `text`.

    Used to undo the insertion of a completion: if y0 is a state P with the completion o inserted, then P is one of
    `texts_without(y0, o)`. Overlapping occurrences each give one result. The list is in order of position.

    Args:
        text: The text to remove from, such as y0.
        part: The text to remove, such as the completion.

    Returns:
        One text per occurrence of `part`; empty when `part` does not occur.
    """
    results = []
    start = text.find(part)
    while start != -1:
        results.append(text[:start] + text[start + len(part):])
        start = text.find(part, start + 1)
    return results


def shared_copies(rows: pd.DataFrame, fields: Sequence[str], null: str
                  ) -> dict[str, tuple[list[str], dict[str, list[str]]]]:
    """Lists, for every snapshot held by more than one group, its holders and the field values on their copies.

    Each (group, snapshot) pair counts once: a repeated pair keeps its first row in row order.

    Args:
        rows: Raw rows with `outcome_completion_id`, `edit_completion_id` and the listed fields.
        fields: The fields whose values to list.
        null: The text that stands for a missing value, so that values can be counted and compared.

    Returns:
        A dict sorted by snapshot ID. Each value is (holders, values): the holders in row order, and for each field
        the values on their copies, in the same order.
    """
    holders_per_snapshot = rows.groupby("edit_completion_id")["outcome_completion_id"].nunique()
    pairs = rows.drop_duplicates(["outcome_completion_id", "edit_completion_id"])
    shared = pairs[pairs["edit_completion_id"].map(holders_per_snapshot) > 1]
    return {snapshot: (part["outcome_completion_id"].tolist(), {f: part[f].fillna(null).tolist() for f in fields})
            for snapshot, part in shared.groupby("edit_completion_id", sort=True)}


def leftover(values: list[str], others: list[str]) -> str | None:
    """The single value left after removing `others` from `values` (a multiset difference).

    Args:
        values: The values on all copies of one snapshot.
        others: The own values of every holder but one.

    Returns:
        The remaining value, or None when some value of `others` is not among `values`.

    Raises:
        ValueError: If more than one value remains, which would mean `values` has more than one copy per holder.
    """
    remaining = Counter(values)
    remaining.subtract(Counter(others))
    if any(n < 0 for n in remaining.values()):
        return None
    left = [v for v, n in remaining.items() if n > 0]
    if len(left) != 1 or remaining[left[0]] != 1:
        raise ValueError("a snapshot must have exactly one copy per holder")
    return left[0]


def recover_by_elimination(copies: Iterable[tuple[list[str], list[str]]], known: dict[str, str]
                           ) -> tuple[dict[str, str], set[str], int, int]:
    """Recovers missing own values of one field by elimination (notebook 05, section 5).

    The copies of a shared snapshot carry a permutation of its holders' own values (notebook 05, section 2). So on
    a snapshot where only one holder h_j lacks an own value,

        own(h_j) = V \\ {own(h_i) : i != j}   (multiset difference over the copies' values V).

    The rule runs in rounds, because a value recovered in one round can leave a single unknown holder on another
    snapshot in the next. In each round, every snapshot with exactly one unknown holder gives that holder a
    candidate. A group whose candidates all agree is recovered; a group with disagreeing candidates is a conflict
    and is never used. The rounds stop when no new group is recovered.

    Args:
        copies: For each shared snapshot, (holders, values of this field on their copies, in the same order).
        known: The own value of every group that has one.

    Returns:
        (recovered values by group, groups in conflict, number of rounds that recovered something, number of
        snapshots in the last round whose known values are not all among the copies, so they give no answer).
    """
    copies = list(copies)
    recovered: dict[str, str] = {}
    conflicts: set[str] = set()
    rounds = 0
    while True:
        candidates = defaultdict(set)
        inconsistent = 0
        for holders, values in copies:
            unknown = [h for h in holders if h not in known and h not in recovered]
            if len(unknown) != 1 or unknown[0] in conflicts:
                continue
            others = [known.get(h, recovered.get(h)) for h in holders if h != unknown[0]]
            answer = leftover(values, others)
            if answer is None:
                inconsistent += 1
            else:
                candidates[unknown[0]].add(answer)
        new = {g: next(iter(c)) for g, c in sorted(candidates.items()) if len(c) == 1}
        conflicts |= {g for g, c in candidates.items() if len(c) > 1}
        if not new:
            return recovered, conflicts, rounds, inconsistent
        recovered.update(new)
        rounds += 1


def contradicted(copies: Iterable[tuple[list[str], list[str]]], own: dict[str, str], recovered: dict[str, str]
                 ) -> set[str]:
    """Finds recovered values that some shared snapshot cannot hold, once every holder's value is assigned.

    Elimination reads each snapshot only while it has exactly one unknown holder. A snapshot whose holders were all
    recovered in different rounds is never read, so a wrong recovery can pass unseen. This check reads every
    snapshot again: the values assigned to its holders must be a sub-multiset of the values on its copies. When a
    value is assigned more often than the copies carry it, every recovered holder with that value is contradicted.
    Own values are the evidence and are never blamed; holders with no own or recovered value are left out.

    Args:
        copies: For each shared snapshot, (holders, values of this field on their copies, in the same order).
        own: The own value of every group that has one.
        recovered: The recovered value of every recovered group.

    Returns:
        The recovered groups that some snapshot contradicts.
    """
    blamed: set[str] = set()
    for holders, values in copies:
        assigned = {h: own.get(h, recovered.get(h)) for h in holders if h in own or h in recovered}
        excess = Counter(assigned.values()) - Counter(values)
        blamed |= {h for h, v in assigned.items() if v in excess and h in recovered}
    return blamed

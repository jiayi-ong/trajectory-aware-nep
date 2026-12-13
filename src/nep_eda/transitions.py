"""Stream transitions: the step from one snapshot of a stream to the next.

Notebook 08 defined these rules inline. They move here because notebooks 09, 10 and 12 use them too.
"""
import pandas as pd
from rapidfuzz import fuzz

from nep_eda.capture import starts_mid_line


def similarity(a: str, b: str) -> float:
    """Data engineering's character similarity of two texts: rapidfuzz `fuzz.ratio` / 100, in [0, 1].

    Args:
        a: One text.
        b: The other text.

    Returns:
        1.0 for equal texts (including two empty texts), 0.0 for texts with nothing in common.
    """
    return fuzz.ratio(a, b) / 100


def kept_pairs(rows: pd.DataFrame) -> set[tuple[str, str]]:
    """The (earlier, later) snapshot pairs that some group holds as consecutive rows (DE 01).

    A stream transition is **kept** when its two snapshots are such a pair, and **merge-created** otherwise: only
    the merging of groups into streams put them next to each other. A repeated (group, snapshot) pair counts once,
    and a group's rows are ordered by (`edit_timestamp`, `edit_completion_id`), as in the streams.

    Args:
        rows: Raw rows with `outcome_completion_id`, `edit_completion_id` and `edit_timestamp`.

    Returns:
        The set of (earlier edit ID, later edit ID) pairs.
    """
    group_rows = (rows.drop_duplicates(["outcome_completion_id", "edit_completion_id"])
                  .sort_values(["outcome_completion_id", "edit_timestamp", "edit_completion_id"]))
    previous = group_rows.groupby("outcome_completion_id")["edit_completion_id"].shift(1)
    return set(zip(previous[previous.notna()], group_rows.loc[previous.notna(), "edit_completion_id"]))


def capture_flagged(previous: str, text: str, previous_cut: bool, cut: bool) -> bool:
    """Tells whether a step compares two texts whose difference comes partly from the capture (notebook 07).

    The step is flagged when one text starts mid-line relative to the other (the window start moved), or when
    either text is a cut-off capture.

    Args:
        previous: The earlier text.
        text: The later text.
        previous_cut: Whether the earlier text is a cut-off capture (for example a cut tail).
        cut: Whether the later text is.

    Returns:
        True when the step is capture-flagged.
    """
    return starts_mid_line(text, previous) or starts_mid_line(previous, text) or cut or previous_cut


def return_steps(texts: list[str], position: int, return_sim: float) -> int | None:
    """Finds the first later snapshot that returns to the text before a step (an A-B-A return, notebook 08).

    For the step P → Q into `texts[position]`, a later snapshot R returns when similarity(R, P) >= `return_sim`
    and similarity(R, P) > similarity(R, Q).

    Args:
        texts: The texts of one stream, in order.
        position: The position of Q; P is the text before it.
        return_sim: The smallest similarity to P that counts as a return.

    Returns:
        How many steps after Q the first return comes (1 for the next snapshot), or None when none comes.
    """
    p, q = texts[position - 1], texts[position]
    for k, r in enumerate(texts[position + 1:], start=1):
        back = fuzz.ratio(r, p, score_cutoff=return_sim * 100)  # 0 below the cutoff, which skips most pairs fast
        if back and back > fuzz.ratio(r, q):
            return k
    return None

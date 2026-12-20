"""Stream transitions: the step from one snapshot of a stream to the next.

Notebook 08 defines these rules; notebooks 09, 10 and 12 use them too.
"""
from collections import Counter

import pandas as pd
from rapidfuzz import fuzz

from nep_eda.capture import starts_mid_line


def similarity(a: str, b: str) -> float:
    """The character similarity of two texts used in this EDA: rapidfuzz `fuzz.ratio` / 100, in [0, 1].

    It is 1 - (insertions + deletions) / (len(a) + len(b)), the normalised Indel similarity. It counts how much
    text two snapshots share, whatever its position, which is what matters when asking whether two texts are
    versions of one file.

    Args:
        a: One text.
        b: The other text.

    Returns:
        1.0 for equal texts (including two empty texts), 0.0 for texts with nothing in common.
    """
    return fuzz.ratio(a, b) / 100


def kept_pairs(rows: pd.DataFrame) -> set[tuple[str, str]]:
    """The (earlier, later) snapshot pairs that some group holds as consecutive rows.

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

    Raises:
        ValueError: If `position` is 0, which has no step into it.
    """
    if position < 1:
        raise ValueError("position 0 has no step into it")
    p, q = texts[position - 1], texts[position]
    for k, r in enumerate(texts[position + 1:], start=1):
        back = fuzz.ratio(r, p, score_cutoff=return_sim * 100)  # 0 below the cutoff, which skips most pairs fast
        if back and back > fuzz.ratio(r, q):
            return k
    return None


def change_shape(p: str, q: str, containment: float) -> str:
    """Names the shape of the step P -> Q: a large deletion, a large insertion, or other text.

    On multisets of non-blank lines: the step is a **deletion** when Q is shorter than P and at least `containment`
    of Q's lines are lines of P; an **insertion** when Q is longer and at least `containment` of P's lines are lines
    of Q; **other** otherwise. A deletion or insertion that is later undone is an edit inside one file; "other"
    replaces most of the text.

    Args:
        p: The earlier text.
        q: The later text.
        containment: The smallest share of the shorter text's lines that the longer text must hold.

    Returns:
        "deletion", "insertion" or "other".
    """
    p_lines = Counter(line for line in p.split("\n") if line.strip())
    q_lines = Counter(line for line in q.split("\n") if line.strip())
    n_p, n_q = sum(p_lines.values()), sum(q_lines.values())
    common = sum((p_lines & q_lines).values())
    if n_q < n_p and (n_q == 0 or common / n_q >= containment):
        return "deletion"
    if n_p < n_q and (n_p == 0 or common / n_p >= containment):
        return "insertion"
    return "other"

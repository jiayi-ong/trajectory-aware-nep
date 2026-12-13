"""Capture defects of snapshot texts: windows that start in the middle of a line, cut tails and cut heads.

Notebook 07 defines and measures them. Notebooks 08 and 09 use them to keep capture defects apart from real edits.
"""
import difflib


def starts_mid_line(text: str, neighbour: str | None) -> bool:
    """Tells whether a text begins partway through a line that a neighbouring snapshot holds in full.

    The text's first line must be non-blank, must not be a line of the neighbour, and must be a proper suffix of one
    of the neighbour's lines. Such a text is a window into the file rather than the whole file.

    Args:
        text: The snapshot text to test.
        neighbour: An adjacent snapshot of the same stream, or None when there is none.

    Returns:
        True when the text starts mid-line relative to the neighbour; False otherwise, and when there is no neighbour.
    """
    if neighbour is None:
        return False
    first = text.split("\n", 1)[0]
    if not first.strip():
        return False
    neighbour_lines = neighbour.split("\n")
    if first in set(neighbour_lines):
        return False
    return any(line.endswith(first) and len(line) > len(first) for line in neighbour_lines)


def cut_tail(previous: str | None, text: str, following: str | None, min_lines: int, restore_share: float) -> bool:
    """Tells whether a snapshot looks cut off at its end and restored at the next snapshot (data-engineering 02's rule).

    The line diff from `previous` to `text` must end with a block that removes at least `min_lines` lines up to the
    end of `previous`, and `following` must hold at least `restore_share` of those removed lines again (as lines,
    anywhere in the text).

    Args:
        previous: The previous snapshot of the stream, or None.
        text: The snapshot text to test.
        following: The next snapshot of the stream, or None.
        min_lines: The fewest end lines the diff must remove.
        restore_share: The smallest share of the removed lines that `following` must contain.

    Returns:
        True for a cut tail; False otherwise, and when either neighbour is missing.
    """
    if previous is None or following is None:
        return False
    previous_lines = previous.split("\n")
    opcodes = difflib.SequenceMatcher(None, previous_lines, text.split("\n"), autojunk=False).get_opcodes()
    tag, i1, i2, _, _ = opcodes[-1]
    if tag not in ("delete", "replace") or i2 != len(previous_lines) or i2 - i1 < min_lines:
        return False
    removed = previous_lines[i1:i2]
    following_lines = set(following.split("\n"))
    return sum(line in following_lines for line in removed) >= restore_share * len(removed)


def cut_head(previous: str | None, text: str, following: str | None, min_lines: int, restore_share: float) -> bool:
    """Tells whether a snapshot looks cut off at its start and restored at the next snapshot.

    This is the mirror of `cut_tail`. The line diff from `previous` to `text` must begin with a block that removes at
    least `min_lines` lines from the start of `previous`, and `following` must hold at least `restore_share` of those
    removed lines again (as lines, anywhere in the text).

    Args:
        previous: The previous snapshot of the stream, or None.
        text: The snapshot text to test.
        following: The next snapshot of the stream, or None.
        min_lines: The fewest start lines the diff must remove.
        restore_share: The smallest share of the removed lines that `following` must contain.

    Returns:
        True for a cut head; False otherwise, and when either neighbour is missing.
    """
    if previous is None or following is None:
        return False
    previous_lines = previous.split("\n")
    opcodes = difflib.SequenceMatcher(None, previous_lines, text.split("\n"), autojunk=False).get_opcodes()
    tag, i1, i2, _, _ = opcodes[0]
    if tag not in ("delete", "replace") or i1 != 0 or i2 - i1 < min_lines:
        return False
    removed = previous_lines[i1:i2]
    following_lines = set(following.split("\n"))
    return sum(line in following_lines for line in removed) >= restore_share * len(removed)

"""Capture defects of snapshot texts: windows that start in the middle of a line, and truncated texts.

A snapshot should hold the whole file. Notebook 07 finds two ways in which it does not: a **window** that starts
partway through a line, and a **truncation** that loses the end (or the start) of the file until a later snapshot
restores it. Notebooks 08, 09 and 12 use these rules to keep capture defects apart from real edits.
"""
import difflib
from collections import Counter
from collections.abc import Sequence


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


def ends_mid_line(text: str, neighbour: str | None) -> bool:
    """Tells whether a text stops partway through a line that a neighbouring snapshot holds in full.

    The text must not end with a newline, and its last line must be non-blank, must not be a line of the neighbour,
    and must be a proper prefix of one of the neighbour's lines. This is the mirror of `starts_mid_line`.

    Args:
        text: The snapshot text to test.
        neighbour: An adjacent snapshot of the same stream, or None when there is none.

    Returns:
        True when the text ends mid-line relative to the neighbour; False otherwise, and when there is no neighbour.
    """
    if neighbour is None or text.endswith("\n"):
        return False
    last = text.rsplit("\n", 1)[-1]
    if not last.strip():
        return False
    neighbour_lines = neighbour.split("\n")
    if last in set(neighbour_lines):
        return False
    return any(line.startswith(last) and len(line) > len(last) for line in neighbour_lines)


def distinct_neighbours(texts: Sequence[str]) -> tuple[list[int | None], list[int | None]]:
    """Finds, for each snapshot of a stream, the nearest earlier and later snapshot whose text differs.

    Exact repeats carry no edit, so a capture test compares a snapshot with the neighbouring **state** (run of equal
    texts) rather than with an identical copy of itself.

    Args:
        texts: The texts of one stream, in order.

    Returns:
        (previous, following): for each position, the index of the last snapshot of the previous run of equal texts
        and of the first snapshot of the next run, or None at either end of the stream.
    """
    runs: list[list[int]] = []
    for i, text in enumerate(texts):
        if i > 0 and text == texts[i - 1]:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    previous: list[int | None] = [None] * len(texts)
    following: list[int | None] = [None] * len(texts)
    for r, (start, end) in enumerate(runs):
        for i in range(start, end + 1):
            previous[i] = runs[r - 1][1] if r > 0 else None
            following[i] = runs[r + 1][0] if r + 1 < len(runs) else None
    return previous, following


def _lines(text: str) -> list[str]:
    """The lines of a text, without the empty string that a final newline leaves after it."""
    lines = text.split("\n")
    return lines[:-1] if text.endswith("\n") else lines


def _lost_lines(previous: str, text: str, side: str) -> list[str]:
    """The non-blank lines that `text` lacks at its end (side "tail") or start ("head") compared with `previous`.

    The line diff from `previous` to `text` must end (or start) with a block that deletes or replaces lines up to
    the end (or from the start) of `previous`. The lines of that block are returned in file order.
    """
    before, after = _lines(previous), _lines(text)
    if side == "head":
        before, after = before[::-1], after[::-1]
    opcodes = difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
    if not opcodes:
        return []
    tag, i1, i2, _, _ = opcodes[-1]
    if tag not in ("delete", "replace") or i2 != len(before):
        return []
    lost = [line for line in before[i1:i2] if line.strip()]
    return lost[::-1] if side == "head" else lost


def _restores(lost: list[str], cut: str, text: str, restore_share: float) -> bool:
    """Tells whether `text` holds at least `restore_share` of the lost lines again.

    Two conditions, each on at least that share of the lost lines:
    - `text` holds them in their order;
    - `text` holds more copies of them than the cut state does. A line the cut state still holds elsewhere (a
      closing brace, or a block that the file repeats) is not brought back by a state that merely keeps it.
    """
    lines = [line for line in _lines(text) if line.strip()]
    blocks = difflib.SequenceMatcher(None, lost, lines, autojunk=False).get_matching_blocks()
    in_order = sum(block.size for block in blocks)
    cut_counts = Counter(line for line in _lines(cut) if line.strip())
    text_counts = Counter(lines)
    added = sum(min(n, max(0, text_counts[line] - cut_counts[line])) for line, n in Counter(lost).items())
    return min(in_order, added) >= restore_share * len(lost)


def truncation_runs(texts: Sequence[str], side: str, min_lines: int, restore_share: float, max_k: int, *,
                    require_signature: bool) -> list[int | None]:
    """Finds the snapshots of one stream that lost the end (or start) of the file until a later state restored it.

    The stream is read as states (runs of equal texts). A truncation starts at state i when, compared with state
    i - 1, it lacks at least `min_lines` non-blank lines at its end (`side` = "tail") or start ("head"). It is
    confirmed when one of the next `max_k` states holds at least `restore_share` of those lines again, in order and
    as copies that state i lacks; the first such state j ends the run, and states i .. j - 1 are truncated, with
    k = j - i.

    A developer who deletes a block and undoes the deletion, at once or later, leaves the same pattern. So, with
    `require_signature`, state i must also end mid-line relative to state i - 1 (`ends_mid_line`; `starts_mid_line`
    for the head), as a cut by the capture does and a deletion of whole lines does not. Without it, every restored
    cut counts; notebook 07 uses that only to size what the signature excludes.

    Args:
        texts: The texts of one stream, in order.
        side: "tail" or "head".
        min_lines: The fewest non-blank lines that must be lost.
        restore_share: The smallest share of the lost lines that the restoring state must hold, in order.
        max_k: The most states a run may last.
        require_signature: Whether the first state of a run must end (or start) mid-line.

    Returns:
        For each position, the k of the truncated run it belongs to, or None when it is not truncated.
    """
    signature = ends_mid_line if side == "tail" else starts_mid_line
    starts = [i for i in range(len(texts)) if i == 0 or texts[i] != texts[i - 1]]
    states = [texts[i] for i in starts]
    state_k: list[int | None] = [None] * len(states)
    for i in range(1, len(states)):
        lost = _lost_lines(states[i - 1], states[i], side)
        if len(lost) < min_lines:
            continue
        for j in range(i + 1, min(i + max_k, len(states) - 1) + 1):
            if _restores(lost, states[i], states[j], restore_share):
                k = j - i
                if not require_signature or signature(states[i], states[i - 1]):
                    for s in range(i, j):
                        state_k[s] = state_k[s] if state_k[s] is not None else k
                break
    result: list[int | None] = [None] * len(texts)
    for s, (start, end) in enumerate(zip(starts, starts[1:] + [len(texts)])):
        for position in range(start, end):
            result[position] = state_k[s]
    return result

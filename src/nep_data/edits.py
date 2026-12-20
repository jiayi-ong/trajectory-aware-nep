"""Where an edit happened: the changed line blocks between two snapshots.

The diff policy is the one of nep_eval.diffs (difflib.SequenceMatcher over
split_lines, autojunk off), so locations agree with the evaluation's edit
blocks.
"""
import difflib

from nep_eval.diffs import split_lines

__all__ = ["blocks_touched", "changed_block_sizes", "changed_blocks", "changed_span", "rework_share"]


def changed_block_sizes(old: str, new: str) -> list[tuple[int, int, int, int]]:
    """Returns changed_blocks with the lines each block removes and adds.

    run_0002 section 3.5 locates an edit by "the single changed block with
    the most changed lines"; a block's size is removed + added, so that a
    large deletion is a large block although it covers one line of the new
    text. Summed over blocks, removed + added equals nep_eval.diffs.line_work
    (same matcher settings).

    Args:
        old: The earlier snapshot's text.
        new: The later snapshot's text.

    Returns:
        (first line, last line, lines removed, lines added) per block; the
        lines are those of changed_blocks.
    """
    new_lines = split_lines(new)
    last_line = max(len(new_lines) - 1, 0)
    blocks = []
    matcher = difflib.SequenceMatcher(None, split_lines(old), new_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        first, last = (j1, j2 - 1) if j2 > j1 else (min(j1, last_line), min(j1, last_line))
        blocks.append((first, last, i2 - i1, j2 - j1))
    return blocks


def changed_blocks(old: str, new: str) -> list[tuple[int, int]]:
    """Returns the line blocks of the new text touched by the change from old to new.

    Each non-equal opcode of the diff is one block. Inserted and replaced lines
    touch their own lines in the new text. A pure deletion touches the line
    now standing where the deleted lines were (clipped to the last line when
    the deletion is at the end of the file). Separate blocks are kept apart:
    in notebook 02 more than half of the snapshot pairs changed two or more
    blocks, often far apart, and the lines between them were not edited.

    Args:
        old: The earlier snapshot's text.
        new: The later snapshot's text.

    Returns:
        (first line, last line) per block, 0-based and inclusive, in the new
        text, in file order; empty when no line changed.
    """
    return [(first, last) for first, last, _, _ in changed_block_sizes(old, new)]


def changed_span(old: str, new: str) -> tuple[int, int] | None:
    """Returns the first and last line touched by the change, over all blocks.

    run_0002 section 3.5 defines the edit location as the middle of this span.

    Args:
        old: The earlier snapshot's text.
        new: The later snapshot's text.

    Returns:
        (first line, last line), 0-based and inclusive, in the new text; None
        when no line changed.
    """
    blocks = changed_blocks(old, new)
    return (blocks[0][0], max(last for _, last in blocks)) if blocks else None


def _lines_changed_again(y1: str, y2: str) -> set[int]:
    """The lines of y1 that the step y1 -> y2 deletes or replaces (inserted lines change no line of y1)."""
    matcher = difflib.SequenceMatcher(None, split_lines(y1), split_lines(y2), autojunk=False)
    return {line for tag, i1, i2, _, _ in matcher.get_opcodes() if tag in ("delete", "replace")
            for line in range(i1, i2)}


def rework_share(x: str, y1: str, y2: str) -> float:
    """The share of a step's lines that the next step changes again (protocol DR-04b).

    The step x -> y1 touches the lines of y1 that `changed_blocks(x, y1)` gives. The next step y1 -> y2 changes
    a line of y1 when it deletes or replaces it. Lines inserted next to the step leave it as it was, so they do not
    count. A share near 1 means the next step finished, fixed or undid what this step had just written.

    Args:
        x: The state before the step.
        y1: The state after the step.
        y2: The state after the next step.

    Returns:
        The share, between 0 and 1. A step always touches at least one line, because a pure deletion touches the
        line where it happened.
    """
    touched = {line for first, last in changed_blocks(x, y1) for line in range(first, last + 1)}
    assert touched, "a step that changes nothing has no lines to rework"
    return len(touched & _lines_changed_again(y1, y2)) / len(touched)


def blocks_touched(x: str, y1: str, y2: str) -> tuple[int, int]:
    """How many of a step's blocks the next step changes again (protocol DR-04b).

    A block of x -> y1 (`changed_blocks`) is touched when y1 -> y2 deletes or replaces any of its lines. This is
    the block-level view of `rework_share`: a block that is touched is not kept exactly as the step left it.

    Args:
        x: The state before the step.
        y1: The state after the step.
        y2: The state after the next step.

    Returns:
        (blocks of the step, blocks touched by the next step).
    """
    again = _lines_changed_again(y1, y2)
    blocks = changed_blocks(x, y1)
    return len(blocks), sum(any(line in again for line in range(first, last + 1)) for first, last in blocks)

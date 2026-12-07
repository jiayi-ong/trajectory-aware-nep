"""Where an edit happened: the changed line blocks between two snapshots.

The diff policy is the one of nep_eval.diffs (difflib.SequenceMatcher over
split_lines, autojunk off), so locations agree with the evaluation's edit
blocks.
"""
import difflib

from nep_eval.diffs import split_lines

__all__ = ["changed_blocks", "changed_span"]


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
    new_lines = split_lines(new)
    last_line = max(len(new_lines) - 1, 0)
    blocks = []
    matcher = difflib.SequenceMatcher(None, split_lines(old), new_lines, autojunk=False)
    for tag, _, _, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        blocks.append((j1, j2 - 1) if j2 > j1 else (min(j1, last_line), min(j1, last_line)))
    return blocks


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

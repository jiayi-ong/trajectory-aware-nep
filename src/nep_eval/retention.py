"""Edit retention in anchor coordinates (retention_v1) and the editing-work clock.

Definitions: docs/metric-definitions.md, section 3. A later state is always
aligned against the anchor, never against the state before it. A block's site
therefore stays fixed in the anchor's line numbers, however much code is added
or removed elsewhere.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache

from nep_eval.diffs import Block, line_work, split_lines

RETENTION_VERSION = "retention_v1"


@dataclass(frozen=True)
class AnchorAlignment:
    """How a later state's lines line up with the anchor's lines.

    Attributes:
        aligned_anchor: Anchor line indices that survive in the state.
        unaligned: One (line, a, b) entry per state line with no anchor
            partner, in state order. a is the anchor index of the nearest
            aligned line above it (-1 at the file start) and b the index of
            the nearest aligned line below it (n at the file end). Such a
            line could have been inserted at any anchor gap g with a < g <= b.
    """

    aligned_anchor: frozenset[int]
    unaligned: tuple[tuple[str, int, int], ...]


# The cache only avoids recomputing a pure function; it never changes a result.
# Every metric re-reads the same (anchor, later state) pairs many times.
@lru_cache(maxsize=65536)
def align_to_anchor(anchor: str, state: str) -> AnchorAlignment:
    """Aligns the lines of a later state with the anchor (section 3.1).

    Uses the same matcher as diff_v1, so a block extracted from (anchor,
    state) is always fully present in that state.
    """
    x_lines = split_lines(anchor)
    y_lines = split_lines(state)
    matcher = SequenceMatcher(None, x_lines, y_lines, autojunk=False)
    anchor_of_state_line: dict[int, int] = {}
    for i, j, size in matcher.get_matching_blocks():
        for offset in range(size):
            anchor_of_state_line[j + offset] = i + offset

    # Walk the state once from the top to find each unaligned line's upper
    # neighbour a, then once from the bottom to find its lower neighbour b.
    above: list[int] = []
    last_aligned = -1
    for j in range(len(y_lines)):
        if j in anchor_of_state_line:
            last_aligned = anchor_of_state_line[j]
        above.append(last_aligned)
    below = [0] * len(y_lines)
    next_aligned = len(x_lines)
    for j in range(len(y_lines) - 1, -1, -1):
        if j in anchor_of_state_line:
            next_aligned = anchor_of_state_line[j]
        below[j] = next_aligned

    unaligned = tuple(
        (y_lines[j], above[j], below[j])
        for j in range(len(y_lines))
        if j not in anchor_of_state_line
    )
    return AnchorAlignment(frozenset(anchor_of_state_line.values()), unaligned)


def lcs_flags(predicted: list[str], candidates: list[str]) -> tuple[bool, ...]:
    """Marks which predicted lines belong to an order-preserving longest common subsequence.

    Lines are compared exactly. On ties the earliest predicted line takes the
    earliest candidate line, so the marking is deterministic. Matching two
    equal lines straight away is always part of some longest subsequence, so
    this greedy walk over the suffix table stays optimal.
    """
    m, n = len(predicted), len(candidates)
    # suffix[i][j] = LCS length of predicted[i:] and candidates[j:].
    suffix = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m - 1, -1, -1):
        for j in range(n - 1, -1, -1):
            if predicted[i] == candidates[j]:
                suffix[i][j] = suffix[i + 1][j + 1] + 1
            else:
                suffix[i][j] = max(suffix[i + 1][j], suffix[i][j + 1])
    flags = [False] * m
    i = j = 0
    while i < m and j < n:
        if predicted[i] == candidates[j]:
            flags[i] = True
            i += 1
            j += 1
        elif suffix[i + 1][j] >= suffix[i][j + 1]:
            i += 1
        else:
            j += 1
    return tuple(flags)


def retained_flags(
    block: Block, anchor: str, state: str
) -> tuple[tuple[bool, ...], tuple[bool, ...]]:
    """Returns which of a block's line effects are still present in a later state (section 3.2).

    Args:
        block: An edit block positioned in the anchor (from extract_blocks).
        anchor: The anchor state x.
        state: A later state y_h.

    Returns:
        (added, removed). added has one flag per new line of an insert or
        replace block. removed has one flag per anchor line in [start, end)
        of a delete or replace block; a flag is True while that line stays
        removed.
    """
    alignment = align_to_anchor(anchor, state)
    added_lines = split_lines(block.payload) if block.op in ("insert", "replace") else []
    removed_range = range(block.start, block.end) if block.op in ("delete", "replace") else range(0)

    # The block's site is the closed interval of anchor gaps [start, end].
    # A state line with neighbours (a, b) could sit at gaps a+1..b; it is at
    # the site when those two intervals overlap.
    site_lines = [
        line for line, a, b in alignment.unaligned if a + 1 <= block.end and b >= block.start
    ]
    added = lcs_flags(added_lines, site_lines)
    removed = tuple(i not in alignment.aligned_anchor for i in removed_range)
    return added, removed


def retained_counts(block: Block, anchor: str, state: str) -> tuple[int, int]:
    """Returns (retained, total) line effects of a block in a later state.

    rho(b, h) = retained / total, and the block is present when the two are
    equal (docs/metric-definitions.md, section 3.2).

    Raises:
        AssertionError: If the block has no line effects, so rho is undefined.
    """
    added, removed = retained_flags(block, anchor, state)
    total = len(added) + len(removed)
    assert total > 0, f"block {block} has no line effects; retention is undefined"
    return sum(added) + sum(removed), total


def is_present(block: Block, anchor: str, state: str) -> bool:
    """True when every line effect of the block is retained (rho = 1)."""
    retained, total = retained_counts(block, anchor, state)
    return retained == total


def cumulative_work(anchor: str, futures: Sequence[str]) -> list[int]:
    """Returns the work clock c_0..c_F: line work summed since the anchor (section 3.4).

    c_0 = 0 and c_j = c_{j-1} + d(y_{j-1}, y_j), with y_0 the anchor. A
    duplicate capture adds 0.
    """
    clock = [0]
    previous = anchor
    for state in futures:
        clock.append(clock[-1] + line_work(previous, state))
        previous = state
    return clock

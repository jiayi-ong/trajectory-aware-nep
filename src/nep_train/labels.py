"""Durable next-state labels for arm B (spec section 5.1).

The durable label is the current file x with only those edit blocks of
x -> y_1 applied that are still fully present (rho = 1, retention_v1;
docs/metric-definitions.md section 3.2) in every later state y_1..y_k.
"""

from dataclasses import dataclass

# _opcodes is private, but it is the one place diff_v1 is defined, and
# changed_spans needs its label-side line indices (j1, j2).
from nep_eval.diffs import Block, _opcodes, extract_blocks, split_lines
from nep_eval.retention import is_present


@dataclass(frozen=True)
class DurableLabel:
    """A durable label and how many of the blocks of x -> y_1 it keeps.

    Attributes:
        text: The label file text.
        n_blocks: Number of edit blocks in x -> y_1.
        n_kept: Number of those blocks that survived every check.
    """

    text: str
    n_blocks: int
    n_kept: int


def apply_blocks(current: str, blocks: list[Block], keep: list[bool]) -> str:
    """Applies the kept blocks to current and leaves the dropped ones out.

    Blocks must come from extract_blocks(current, other), so they are sorted
    and do not overlap. A kept block writes its payload (nothing for a
    delete); a dropped block writes the original lines.

    Args:
        current: The current file text x.
        blocks: Edit blocks of x -> other.
        keep: One flag per block; True applies the block.

    Returns:
        The resulting file text.
    """
    assert len(blocks) == len(keep), "one keep flag per block is required"
    lines = split_lines(current)
    out: list[str] = []
    position = 0
    for block, kept in zip(blocks, keep):
        assert block.start >= position, "blocks must be sorted and non-overlapping"
        out.extend(lines[position : block.start])
        if kept:
            out.append(block.payload if block.op != "delete" else "")
        else:
            out.extend(lines[block.start : block.end])
        position = block.end
    out.extend(lines[position:])
    return "".join(out)


def durable_label(current: str, futures: list[str], k: int) -> DurableLabel:
    """Builds the durable label from x and the next k states.

    A block of x -> y_1 is kept when it is fully present (rho = 1) in each of
    y_1..y_k, always measured against the anchor x.

    Args:
        current: The current file text x.
        futures: Later states, where futures[0] is y_1.
        k: Number of later states to check.

    Returns:
        The label text with block counts.
    """
    assert k >= 1 and len(futures) >= k, "need at least k later states"
    blocks = extract_blocks(current, futures[0])
    keep: list[bool] = []
    for block in blocks:
        # Spec: a block is always present in its own y_1.
        assert is_present(block, current, futures[0]), f"block {block} absent from y_1"
        keep.append(all(is_present(block, current, futures[j]) for j in range(k)))
    return DurableLabel(apply_blocks(current, blocks, keep), len(blocks), sum(keep))


def changed_spans(current: str, label: str) -> list[tuple[int, int]]:
    """Returns character spans of the changed target tokens (section 5.5).

    Spans are offsets into the target string label + "\n" + fence. An insert
    or replace gives the span of its label lines. A delete gives a one-
    character span at the first label line after the gap; when the deletion
    is at the end of the file, that is the framing newline at len(label).

    Args:
        current: The current file text x.
        label: The label text.

    Returns:
        One (start, end) span per diff_v1 opcode between x and label.
    """
    starts = [0]
    for line in split_lines(label):
        starts.append(starts[-1] + len(line))
    n_lines = len(starts) - 1
    spans: list[tuple[int, int]] = []
    for tag, _i1, _i2, j1, j2 in _opcodes(current, label):
        if tag == "delete":
            s = starts[j1] if j1 < n_lines else len(label)
            spans.append((s, s + 1))
        else:
            spans.append((starts[j1], starts[j2]))
    return spans

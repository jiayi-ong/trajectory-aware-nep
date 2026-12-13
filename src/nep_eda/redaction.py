"""Redaction placeholders and the edits they fake.

DECODE replaces sensitive values with tags such as <SECRET>. Run_0001 (lead 3) found a tag that turns into the
literal value in one snapshot and back in the next. Such a **flip** changes a line that the developer never
touched. Notebook 11 measures flips and chooses one text for snapshots whose copies differ; notebook 12 labels
steps with them.
"""
import re
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache


@lru_cache(maxsize=None)
def _tag_regex(placeholders: tuple[str, ...]) -> re.Pattern:
    return re.compile("|".join(re.escape(tag) for tag in placeholders))


@lru_cache(maxsize=200_000)
def _parts(line: str, placeholders: tuple[str, ...]) -> tuple[str, ...] | None:
    """The line's text around its tags (one more part than tags), or None when the line holds no tag."""
    parts = tuple(_tag_regex(placeholders).split(line))
    return parts if len(parts) > 1 else None


def _fills(parts: tuple[str, ...], other: str) -> list[str] | None:
    """The text that each tag stands for when `other` is read as the tagged line, or None when it cannot be.

    This matches the pattern part0 (.+?) part1 (.+?) ... partk over the whole of `other`. Placing each middle part
    at its leftmost possible position leaves the most room for the rest, so one left-to-right pass decides whether
    a match exists; the fills returned are those of the leftmost match.
    """
    first, *middle, last = parts
    if not other.startswith(first) or not other.endswith(last):
        return None
    fills = []
    position = len(first)
    for part in middle:
        found = other.find(part, position + 1)  # the tag before this part stands for at least one character
        if found == -1:
            return None
        fills.append(other[position:found])
        position = found + len(part)
    end = len(other) - len(last)
    if end < position + 1:  # the last tag stands for at least one character too
        return None
    fills.append(other[position:end])
    return fills


def _is_flip(parts: tuple[str, ...], other: str, placeholders: tuple[str, ...], min_fixed_chars: int) -> bool:
    """Tells whether `other` is the tagged line with each tag replaced by a plausible hidden value.

    A tag can stand for any text, so without limits every edit next to a tag would pass. A fill must therefore not
    contain a tag itself (that is a tagged line with code added), must not be blank, and the line must keep at
    least `min_fixed_chars` non-blank characters outside its tags (a line that is only a tag, or a tag after
    indentation, would match any line).
    """
    if sum(not c.isspace() for part in parts for c in part) < min_fixed_chars:
        return False
    fills = _fills(parts, other)
    if fills is None:
        return False
    tags = _tag_regex(placeholders)
    return all(fill.strip() and not tags.search(fill) for fill in fills)


def flip_kind(removed: str, added: str, placeholders: Sequence[str], min_fixed_chars: int) -> str | None:
    """Tells whether two lines differ only by redaction, and how.

    "tag kind change": both lines have the same text with tags in the same places, of other kinds. "tag to
    literal": the removed line's tags stand for text in the added line. "literal to tag": the reverse. A tag can
    stand for any text, so a real edit of a hidden value still counts as a flip; the rule in `_is_flip` keeps out
    the edits that a tag could hide most easily.

    Args:
        removed: A line of the earlier text.
        added: A line of the later text.
        placeholders: The redaction tags, such as "<SECRET>".
        min_fixed_chars: The fewest non-blank characters the tagged line must keep outside its tags.

    Returns:
        "tag to literal", "literal to tag" or "tag kind change"; None when the lines are equal or differ otherwise.
    """
    if removed == added:
        return None
    placeholders = tuple(placeholders)
    removed_parts, added_parts = _parts(removed, placeholders), _parts(added, placeholders)
    if removed_parts is not None and added_parts is not None and removed_parts == added_parts:
        fixed = sum(not c.isspace() for part in removed_parts for c in part)
        return "tag kind change" if fixed >= min_fixed_chars else None
    if removed_parts is not None and _is_flip(removed_parts, added, placeholders, min_fixed_chars):
        return "tag to literal"
    if added_parts is not None and _is_flip(added_parts, removed, placeholders, min_fixed_chars):
        return "literal to tag"
    return None


def _max_matching(edges: list[list[int]], n_right: int) -> dict[int, int]:
    """A maximum matching of a bipartite graph by augmenting paths; returns {left: right}."""
    match_right: dict[int, int] = {}

    def augment(left: int, seen: set[int]) -> bool:
        for right in edges[left]:
            if right in seen:
                continue
            seen.add(right)
            if right not in match_right or augment(match_right[right], seen):
                match_right[right] = left
                return True
        return False

    for left in range(len(edges)):
        augment(left, set())
    return {left: right for right, left in match_right.items()}


def classify_change(before: str, after: str, placeholders: Sequence[str], min_fixed_chars: int
                    ) -> tuple[str, dict[str, int]]:
    """Classifies the change between two texts by its redaction flips, on line multisets.

    The removed lines are the lines of `before` beyond their count in `after`, and the added lines the reverse. The
    removed and added lines are paired so that as many pairs as possible are flips (`flip_kind`): a maximum
    matching, so the result does not depend on line order.

    Args:
        before: The earlier text.
        after: The later text.
        placeholders: The redaction tags.
        min_fixed_chars: Passed to `flip_kind`.

    Returns:
        (class, flips by kind). The class is "no change", "no tag in changed lines", "tagged line changed" (a tag is
        in a changed line, but no line pair is a flip), "flip only" (every changed line is in a flip pair) or
        "flip and real change".
    """
    if before == after:
        return "no change", {}
    old, new = Counter(before.split("\n")), Counter(after.split("\n"))
    removed, added = list((old - new).elements()), list((new - old).elements())
    placeholders = tuple(placeholders)
    if not any(_parts(line, placeholders) for line in removed + added):
        return "no tag in changed lines", {}
    kinds: dict[tuple[int, int], str] = {}
    edges: list[list[int]] = []
    for i, line in enumerate(removed):
        row = []
        for j, other in enumerate(added):
            # A pair can only flip when one of its two lines holds a tag.
            if _parts(line, placeholders) is None and _parts(other, placeholders) is None:
                continue
            kind = flip_kind(line, other, placeholders, min_fixed_chars)
            if kind is not None:
                kinds[(i, j)] = kind
                row.append(j)
        edges.append(row)
    matching = _max_matching(edges, len(added))
    if not matching:
        return "tagged line changed", {}
    counts = dict(Counter(kinds[(i, j)] for i, j in matching.items()))
    if len(matching) == len(removed) == len(added):
        return "flip only", counts
    return "flip and real change", counts


def choose_copy(copies: Sequence[str], previous: str | None, following: str | None, placeholders: Sequence[str]
                ) -> tuple[int, str]:
    """Chooses one text for a snapshot whose copies differ (notebook 02: one line each), and says what decided it.

    The criteria, in order:
    - "neighbours": the copy whose differing lines a neighbouring state (the previous or next different text of
      the stream) holds, because that copy agrees with the rest of the stream;
    - "tags": the copy with more tags in its differing lines, because a value redacted in one copy was meant to be
      hidden;
    - "earliest": the copy that comes first in the files.

    Args:
        copies: The distinct texts of the snapshot's copies, in file-row order.
        previous: The previous different text of the stream, or None.
        following: The next different text, or None.
        placeholders: The redaction tags.

    Returns:
        (index of the chosen copy in `copies`, the criterion that decided).
    """
    lines = [Counter(copy.split("\n")) for copy in copies]
    common = lines[0]
    for counter in lines[1:]:
        common = common & counter
    differing = [counter - common for counter in lines]
    neighbours = [Counter(text.split("\n")) for text in (previous, following) if text is not None]
    tags = _tag_regex(tuple(placeholders))
    keys = []
    for index, diff in enumerate(differing):
        agree = sum(1 for n in neighbours if diff and not (diff - n))
        n_tags = sum(len(tags.findall(line)) * count for line, count in diff.items())
        keys.append((agree, n_tags, -index))
    order = sorted(range(len(copies)), key=lambda i: keys[i], reverse=True)
    best, runner_up = keys[order[0]], keys[order[1]]
    criterion = "neighbours" if best[0] != runner_up[0] else ("tags" if best[1] != runner_up[1] else "earliest")
    return order[0], criterion

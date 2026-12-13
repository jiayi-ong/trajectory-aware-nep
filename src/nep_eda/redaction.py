"""Redaction placeholders and the edits they fake.

DECODE replaces sensitive values with tags such as <SECRET>. Run_0001 (lead 3) found a tag that turns into the
literal value in one snapshot and back in the next. Such a **flip** changes a line that the developer never
touched. Notebook 11 measures flips; notebook 12 uses them to mark steps.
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


def _fits(parts: tuple[str, ...], other: str) -> bool:
    """Tells whether `other` is the tagged line with each tag replaced by some non-empty text.

    This is the match of the pattern part0 .+? part1 .+? ... partk over the whole of `other`. Placing each middle
    part at its leftmost possible position leaves the most room for the rest, so one left-to-right pass decides it.
    """
    first, *middle, last = parts
    if not other.startswith(first) or not other.endswith(last):
        return False
    position = len(first)
    for part in middle:
        found = other.find(part, position + 1)  # the tag before this part stands for at least one character
        if found == -1:
            return False
        position = found + len(part)
    return len(other) - len(last) >= position + 1  # the last tag stands for at least one character too


def flip_kind(removed: str, added: str, placeholders: Sequence[str]) -> str | None:
    """Tells whether two lines differ only by redaction, and how.

    The removed line's tags may stand for any non-empty text in the added line ("tag to literal"; "tag kind change"
    when the added line has tags in the same places), or the added line's tags may stand for text in the removed line
    ("literal to tag"). Because a tag can stand for any text, a real edit of the hidden value cannot be told apart
    from a flip, so the counts are an upper bound.

    Args:
        removed: A line of the earlier text.
        added: A line of the later text.
        placeholders: The redaction tags, such as "<SECRET>".

    Returns:
        "tag to literal", "literal to tag" or "tag kind change"; None when the lines are equal or differ otherwise.
    """
    if removed == added:
        return None
    placeholders = tuple(placeholders)
    removed_parts, added_parts = _parts(removed, placeholders), _parts(added, placeholders)
    if removed_parts is not None and _fits(removed_parts, added):
        tags = _tag_regex(placeholders)
        return "tag kind change" if tags.sub("<>", removed) == tags.sub("<>", added) else "tag to literal"
    if added_parts is not None and _fits(added_parts, removed):
        return "literal to tag"
    return None


def classify_change(before: str, after: str, placeholders: Sequence[str]) -> tuple[str, dict[str, int]]:
    """Classifies the change between two texts by its redaction flips, on line multisets.

    The removed lines are the lines of `before` beyond their count in `after`, and the added lines the reverse. Each
    removed line, in text order, is paired with the first unpaired added line that it flips to (`flip_kind`).

    Args:
        before: The earlier text.
        after: The later text.
        placeholders: The redaction tags.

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
    kinds: Counter = Counter()
    unpaired_removed = 0
    for line in removed:
        # A line without a tag can only flip into a line with one.
        tagged_only = _parts(line, placeholders) is None
        match = next(((i, k) for i, a in enumerate(added)
                      if not (tagged_only and _parts(a, placeholders) is None)
                      and (k := flip_kind(line, a, placeholders))), None)
        if match is None:
            unpaired_removed += 1
            continue
        kinds[match[1]] += 1
        added.pop(match[0])
    if not kinds:
        return "tagged line changed", {}
    if unpaired_removed == 0 and not added:
        return "flip only", dict(kinds)
    return "flip and real change", dict(kinds)

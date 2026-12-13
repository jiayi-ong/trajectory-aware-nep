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


def _template(line: str, tags: re.Pattern) -> re.Pattern:
    """A pattern that matches the line with each tag replaced by any non-empty text."""
    return re.compile(".+?".join(re.escape(part) for part in tags.split(line)) + r"\Z", re.DOTALL)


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
    tags = _tag_regex(tuple(placeholders))
    if tags.search(removed) and _template(removed, tags).match(added):
        return "tag kind change" if tags.sub("<>", removed) == tags.sub("<>", added) else "tag to literal"
    if tags.search(added) and _template(added, tags).match(removed):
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
    tags = _tag_regex(tuple(placeholders))
    if not any(tags.search(line) for line in removed + added):
        return "no tag in changed lines", {}
    kinds: Counter = Counter()
    unpaired_removed = 0
    for line in removed:
        match = next(((i, k) for i, a in enumerate(added) if (k := flip_kind(line, a, placeholders))), None)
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

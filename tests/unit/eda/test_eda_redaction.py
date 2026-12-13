"""Tests for nep_eda.redaction: lines whose only difference is a redaction placeholder."""
from nep_eda.redaction import classify_change, flip_kind

TAGS = ("<SECRET>", "<EMAIL>")


def test_flip_kind() -> None:
    assert flip_kind('key = "<SECRET>"', 'key = "abc123"', TAGS) == "tag to literal"
    assert flip_kind('key = "abc123"', 'key = "<SECRET>"', TAGS) == "literal to tag"
    assert flip_kind('to = "<EMAIL>"', 'to = "<SECRET>"', TAGS) == "tag kind change"
    assert flip_kind('key = "<SECRET>"', 'key = "<SECRET>"  # note', TAGS) is None    # a real edit of a tagged line
    assert flip_kind('key = "abc"', 'key = "abd"', TAGS) is None                       # no tag at all
    assert flip_kind('key = "<SECRET>"', 'key = "<SECRET>"', TAGS) is None             # no change


def test_classify_change() -> None:
    before = 'a = 1\nkey = "<SECRET>"\nb = 2'
    assert classify_change(before, before, TAGS) == ("no change", {})
    assert classify_change(before, 'a = 1\nkey = "abc"\nb = 2', TAGS) == ("flip only", {"tag to literal": 1})
    assert classify_change(before, 'a = 5\nkey = "abc"\nb = 2', TAGS) == ("flip and real change", {"tag to literal": 1})
    assert classify_change(before, 'a = 1\nkey = "<SECRET>"\nb = 3', TAGS) == ("no tag in changed lines", {})
    assert classify_change(before, 'a = 1\nkey = "<SECRET>" + x\nb = 2', TAGS) == ("tagged line changed", {})
    # The same tagged line twice, both flipped: each removed line pairs with one added line.
    twice = 'x = "<SECRET>"\nx = "<SECRET>"'
    assert classify_change(twice, 'x = "p"\nx = "q"', TAGS) == ("flip only", {"tag to literal": 2})

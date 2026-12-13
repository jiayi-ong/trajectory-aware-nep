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


def test_flip_kind_tags_at_the_edges_and_side_by_side() -> None:
    assert flip_kind("<SECRET> = 1", "abc = 1", TAGS) == "tag to literal"           # tag at the start of the line
    assert flip_kind("x = <SECRET>", "x = abc", TAGS) == "tag to literal"           # tag at the end
    assert flip_kind("x = <SECRET><EMAIL>", "x = ab", TAGS) == "tag to literal"     # each tag stands for >= 1 char
    assert flip_kind("x = <SECRET><EMAIL>", "x = a", TAGS) is None
    assert flip_kind("f(<SECRET>, <EMAIL>)", "f(a, b, c)", TAGS) == "tag to literal"
    assert flip_kind("f(<SECRET>, <EMAIL>)", "g(a, b)", TAGS) is None
    assert flip_kind("x = <SECRET>", "x = ", TAGS) is None                           # a tag never stands for nothing

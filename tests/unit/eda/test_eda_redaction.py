"""Tests for nep_eda.redaction: lines whose only difference is a redaction placeholder."""
from nep_eda.redaction import choose_copy, classify_change, flip_kind

TAGS = ("<SECRET>", "<EMAIL>")
FIXED = 3  # the fewest non-blank characters a flipped line must keep outside its tags


def test_flip_kind() -> None:
    assert flip_kind('key = "<SECRET>"', 'key = "abc123"', TAGS, FIXED) == "tag to literal"
    assert flip_kind('key = "abc123"', 'key = "<SECRET>"', TAGS, FIXED) == "literal to tag"
    assert flip_kind('to = "<EMAIL>"', 'to = "<SECRET>"', TAGS, FIXED) == "tag kind change"
    assert flip_kind('key = "abc"', 'key = "abd"', TAGS, FIXED) is None                       # no tag at all
    assert flip_kind('key = "<SECRET>"', 'key = "<SECRET>"', TAGS, FIXED) is None             # no change


def test_flip_kind_rejects_edits_that_a_tag_could_hide() -> None:
    assert flip_kind('key = "<SECRET>"', 'key = "<SECRET>"  # note', TAGS, FIXED) is None    # the fill holds the tag
    assert flip_kind("x = <SECRET>", "x = <SECRET> + f()", TAGS, FIXED) is None
    assert flip_kind("<SECRET>", "def f(): return 1", TAGS, FIXED) is None                   # nothing fixed around it
    assert flip_kind("    <SECRET>", "    return x", TAGS, FIXED) is None                    # only indentation fixed
    assert flip_kind("x = (<SECRET>)", "x = ( )", TAGS, FIXED) is None                       # a blank fill
    assert flip_kind("ab <SECRET>", "ab c", TAGS, FIXED) is None                              # 2 fixed characters
    assert flip_kind("ab <SECRET>", "ab c", TAGS, 2) == "tag to literal"


def test_flip_kind_tags_at_the_edges_and_side_by_side() -> None:
    assert flip_kind("<SECRET> = 10", "abc = 10", TAGS, FIXED) == "tag to literal"          # tag at the start
    assert flip_kind("xy = <SECRET>", "xy = abc", TAGS, FIXED) == "tag to literal"          # tag at the end
    assert flip_kind("xy = <SECRET><EMAIL>", "xy = ab", TAGS, FIXED) == "tag to literal"    # each tag >= 1 char
    assert flip_kind("xy = <SECRET><EMAIL>", "xy = a", TAGS, FIXED) is None
    assert flip_kind("f(<SECRET>, <EMAIL>)", "f(a, b, c)", TAGS, FIXED) == "tag to literal"
    assert flip_kind("f(<SECRET>, <EMAIL>)", "g(a, b)", TAGS, FIXED) is None
    assert flip_kind("xy = <SECRET>", "xy = ", TAGS, FIXED) is None                          # never stands for nothing


def test_classify_change() -> None:
    before = 'a = 1\nkey = "<SECRET>"\nb = 2'
    assert classify_change(before, before, TAGS, FIXED) == ("no change", {})
    assert classify_change(before, 'a = 1\nkey = "abc"\nb = 2', TAGS, FIXED) == ("flip only", {"tag to literal": 1})
    assert classify_change(before, 'a = 5\nkey = "abc"\nb = 2', TAGS, FIXED) == (
        "flip and real change", {"tag to literal": 1})
    assert classify_change(before, 'a = 1\nkey = "<SECRET>"\nb = 3', TAGS, FIXED) == ("no tag in changed lines", {})
    assert classify_change(before, 'a = 1\nkey = "<SECRET>" + x\nb = 2', TAGS, FIXED) == ("tagged line changed", {})
    # The same tagged line twice, both flipped: each removed line pairs with one added line.
    twice = 'x = "<SECRET>"\nx = "<SECRET>"'
    assert classify_change(twice, 'x = "p"\nx = "q"', TAGS, FIXED) == ("flip only", {"tag to literal": 2})


def test_classify_change_pairs_lines_by_maximum_matching() -> None:
    # "name = <SECRET>" fits both added lines, "name = <EMAIL>c" only the first. Pairing the first removed line with
    # the first added line would leave the second removed line unpaired; the best pairing flips both.
    before = "name = <SECRET>\nname = <EMAIL>c"
    after = "name = abc\nname = abc # note"
    assert classify_change(before, after, TAGS, FIXED) == ("flip only", {"tag to literal": 2})


def test_choose_copy() -> None:
    redacted, literal = 'a = 1\nkey = "<SECRET>"\nb = 2', 'a = 1\nkey = "xyz"\nb = 2'
    # The copy whose differing line a neighbouring state holds is the one that fits its stream.
    assert choose_copy([redacted, literal], 'a = 0\nkey = "xyz"\nb = 2', None, TAGS) == (1, "neighbours")
    # No neighbour decides: the copy with more tags in its differing line.
    assert choose_copy([literal, redacted], "a = 0", "b = 9", TAGS) == (1, "tags")
    # Nothing decides: the earliest copy.
    other = 'a = 1\nkey = "abc"\nb = 2'
    assert choose_copy([literal, other], None, None, TAGS) == (0, "earliest")

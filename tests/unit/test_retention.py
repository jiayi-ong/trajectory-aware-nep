"""Tests for retention_v1 (docs/metric-definitions.md, section 3).

Every expected value is worked out by hand from the anchor below. Line
indices count from 0, and gap g sits between anchor lines g-1 and g.
"""

import pytest

from nep_eval.diffs import Block, extract_blocks
from nep_eval.retention import cumulative_work, retained_counts, retained_flags

# Anchor lines: 0 "def f(a):", 1 "    b = a + 1", 2 "    return b".
ANCHOR = "def f(a):\n    b = a + 1\n    return b\n"
PRINT_AT_GAP_2 = Block("insert", 2, 2, "    print(b)\n")


def test_inserted_line_at_its_site_is_retained() -> None:
    """The predicted line is present between anchor lines 1 and 2."""
    state = "def f(a):\n    b = a + 1\n    print(b)\n    return b\n"
    assert retained_counts(PRINT_AT_GAP_2, ANCHOR, state) == (1, 1)


def test_identical_text_at_another_site_is_not_retained() -> None:
    """The same line inserted at gap 1 does not count for a block at gap 2."""
    state = "def f(a):\n    print(b)\n    b = a + 1\n    return b\n"
    assert retained_counts(PRINT_AT_GAP_2, ANCHOR, state) == (0, 1)


def test_identical_text_below_the_site_is_not_retained() -> None:
    """The same line inserted at gap 3 (after 'return b') does not count for gap 2."""
    state = ANCHOR + "    print(b)\n"
    assert retained_counts(PRINT_AT_GAP_2, ANCHOR, state) == (0, 1)


def test_unrelated_earlier_insertion_does_not_move_the_site() -> None:
    """A comment added above shifts absolute line numbers but not the anchor gap."""
    state = "def f(a):\n    # note\n    b = a + 1\n    print(b)\n    return b\n"
    assert retained_counts(PRINT_AT_GAP_2, ANCHOR, state) == (1, 1)


def test_site_widens_when_a_neighbouring_anchor_line_is_deleted() -> None:
    """With anchor line 1 gone, the inserted line's region spans gaps 1 and 2."""
    state = "def f(a):\n    print(b)\n    return b\n"
    assert retained_counts(PRINT_AT_GAP_2, ANCHOR, state) == (1, 1)


def test_insertions_at_file_start_and_end_are_found() -> None:
    """Gap 0 and gap n (3 here) are valid sites."""
    start = Block("insert", 0, 0, "import os\n")
    end = Block("insert", 3, 3, "print(f(1))\n")
    state = "import os\n" + ANCHOR + "print(f(1))\n"
    assert retained_counts(start, ANCHOR, state) == (1, 1)
    assert retained_counts(end, ANCHOR, state) == (1, 1)


def test_deleted_line_is_retained_only_while_it_stays_removed() -> None:
    """A deletion counts as present while anchor line 1 is absent."""
    delete = Block("delete", 1, 2, "    b = a + 1\n")
    assert retained_counts(delete, ANCHOR, "def f(a):\n    return b\n") == (1, 1)
    assert retained_counts(delete, ANCHOR, ANCHOR) == (0, 1)


def test_replacement_counts_its_removed_and_added_sides() -> None:
    """A replacement retains 2 of 2 effects, or 1 of 2 when its new line changes."""
    replace = Block("replace", 1, 2, "    b = a + 2\n")
    exact = "def f(a):\n    b = a + 2\n    return b\n"
    edited = "def f(a):\n    b = a + 3\n    return b\n"
    assert retained_counts(replace, ANCHOR, exact) == (2, 2)
    assert retained_counts(replace, ANCHOR, edited) == (1, 2)


def test_partly_kept_block_marks_each_added_line() -> None:
    """The developer keeps lines 1 and 3 of a three-line insertion."""
    block = Block("insert", 2, 2, "    e = {}\n    e['s'] = 1\n    print(e)\n")
    state = "def f(a):\n    b = a + 1\n    e = {}\n    print(e)\n    return b\n"
    added, removed = retained_flags(block, ANCHOR, state)
    assert added == (True, False, True)
    assert removed == ()


def test_repeated_lines_match_the_earliest_predicted_line() -> None:
    """Only one 'x = 1' is present, and the first of the two predicted copies takes it."""
    block = Block("insert", 2, 2, "    x = 1\n    y = 2\n    x = 1\n")
    state = "def f(a):\n    b = a + 1\n    x = 1\n    return b\n"
    added, _ = retained_flags(block, ANCHOR, state)
    assert added == (True, False, False)


def test_reference_blocks_are_fully_present_in_their_own_state() -> None:
    """Every block of E(x, y) is present in y: the property in section 3.3."""
    state = "import os\ndef f(a):\n    b = a + 2\n    print(b)\n"
    blocks = extract_blocks(ANCHOR, state)
    assert len(blocks) >= 2
    for block in blocks:
        retained, total = retained_counts(block, ANCHOR, state)
        assert retained == total


def test_empty_block_fails_fast() -> None:
    """A block with no line effects has no defined retention."""
    with pytest.raises(AssertionError):
        retained_counts(Block("insert", 1, 1, ""), ANCHOR, ANCHOR)


def test_cumulative_work_sums_line_work_since_the_anchor() -> None:
    """c_0 = 0, c_1 = 1 (one line added), c_2 = 3 (one line replaced: 1 out, 1 in)."""
    y1 = "def f(a):\n    b = a + 1\n    print(b)\n    return b\n"
    y2 = "def f(a):\n    b = a + 1\n    print(a)\n    return b\n"
    assert cumulative_work(ANCHOR, [y1, y2]) == [0, 1, 3]


def test_duplicate_capture_adds_no_work() -> None:
    """Repeating a state adds 0 to the work clock (section 3.4)."""
    y1 = "def f(a):\n    b = a + 1\n    print(b)\n    return b\n"
    assert cumulative_work(ANCHOR, [y1, y1, y1]) == [0, 1, 1, 1]

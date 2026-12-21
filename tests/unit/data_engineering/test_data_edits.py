"""Tests for nep_data.edits: how much of a step the next step changes again (protocol DR-04b)."""
from nep_data.edits import blocks_touched, rework_share


def test_a_line_finished_by_the_next_step_is_reworked():
    # x -> y1 types "de" on line 1; y1 -> y2 completes it to "def".
    assert rework_share("a\n", "a\nde\n", "a\ndef\n") == 1.0


def test_a_next_step_elsewhere_reworks_nothing():
    assert rework_share("a\nb\n", "a\nB\n", "A\nB\n") == 0.0


def test_lines_inserted_next_to_a_step_do_not_rework_it():
    assert rework_share("a\nb\n", "a\nB\n", "z\na\nB\nw\n") == 0.0


def test_a_full_undo_reworks_every_line():
    assert rework_share("a\n", "a\nb\nc\n", "a\n") == 1.0


def test_rework_is_the_share_of_the_step_lines():
    # The step wrote lines 1 and 2; the next step replaces line 2 only.
    assert rework_share("a\n", "a\nb\nc\n", "a\nb\nC\n") == 0.5


def test_a_pure_deletion_touches_the_line_where_it_happened():
    # Deleting "b" touches line 1 of y1 ("c"), which the next step replaces.
    assert rework_share("a\nb\nc\n", "a\nc\n", "a\nC\n") == 1.0


def test_a_block_counts_as_touched_when_the_next_step_changes_any_of_its_lines():
    # x -> y1 changes lines 1 and 3, two blocks; y1 -> y2 rewrites line 1 only.
    assert blocks_touched("a\nb\nc\nd\n", "a\nB\nc\nD\n", "a\nB2\nc\nD\n") == (2, 1)


def test_no_block_is_touched_by_a_next_step_elsewhere():
    assert blocks_touched("a\nb\nc\nd\n", "a\nB\nc\nD\n", "A\nB\nc\nD\n") == (2, 0)


def test_an_undo_touches_every_block():
    assert blocks_touched("a\nb\nc\nd\n", "a\nB\nc\nD\n", "a\nb\nc\nd\n") == (2, 2)

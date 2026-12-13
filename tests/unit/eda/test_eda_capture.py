"""Tests for nep_eda.capture: windows that start mid-line, cuts that end mid-line, and truncated runs."""
from nep_eda.capture import distinct_neighbours, ends_mid_line, starts_mid_line, truncation_runs

FULL = "import os\nvalue = compute(1)\nprint(value)\n"
LINES = [f"line {i}" for i in range(10)]
TEN = "\n".join(LINES) + "\n"


def test_starts_mid_line() -> None:
    assert starts_mid_line("ute(1)\nprint(value)\n", FULL)       # begins inside "value = compute(1)"
    assert not starts_mid_line(FULL, FULL)                        # the whole file
    assert not starts_mid_line("print(value)\n", FULL)            # begins at a line start
    assert not starts_mid_line("ute(1)\nprint(value)\n", None)    # no neighbour to compare with
    assert not starts_mid_line("\nprint(value)\n", FULL)          # a blank first line says nothing


def test_ends_mid_line() -> None:
    assert ends_mid_line("import os\nvalue = comp", FULL)         # stops inside "value = compute(1)"
    assert not ends_mid_line("import os\n", FULL)                 # ends at a line end
    assert not ends_mid_line("import os\nprint(value)", FULL)     # the last line is a whole line of the neighbour
    assert not ends_mid_line("import os\nvalue = comp", None)
    assert not ends_mid_line("import os\n   ", FULL)              # a blank last line says nothing


def test_distinct_neighbours_skip_repeats() -> None:
    previous, following = distinct_neighbours(["a", "b", "b", "c", "c"])
    assert previous == [None, 0, 0, 2, 2]
    assert following == [1, 3, 3, None, None]


def test_truncation_run_of_one_state() -> None:
    cut = "\n".join(LINES[:4]) + "\nli"                           # the last 6 lines are lost; ends mid-line
    assert truncation_runs([TEN, cut, TEN], "tail", 5, 0.9, 1, require_signature=True) == [None, 1, None]
    assert truncation_runs([TEN, cut, TEN], "tail", 7, 0.9, 1, require_signature=True) == [None] * 3
    assert truncation_runs([TEN, cut, "line 0\n"], "tail", 5, 0.9, 1, require_signature=True) == [None] * 3  # never restored
    assert truncation_runs([cut, TEN], "tail", 5, 0.9, 1, require_signature=True) == [None] * 2  # no state before it


def test_truncation_runs_ignore_repeats() -> None:
    cut = "\n".join(LINES[:4]) + "\nli"
    assert truncation_runs([TEN, TEN, cut, cut, TEN], "tail", 5, 0.9, 1, require_signature=True) == [None, None, 1, 1, None]


def test_truncation_counts_only_non_blank_lines_of_the_text() -> None:
    # The final newline of TEN is not a removed line: here only 4 lines are lost, so min_lines=5 is not met.
    cut = "\n".join(LINES[:6]) + "\nli"
    assert truncation_runs([TEN, cut, TEN], "tail", 5, 0.9, 1, require_signature=True) == [None] * 3
    # Blank lines in the lost block do not count either.
    with_blanks = "\n".join(LINES[:6] + ["", "", ""] + LINES[6:]) + "\n"
    assert truncation_runs([with_blanks, cut, with_blanks], "tail", 5, 0.9, 1, require_signature=True) == [None] * 3


def test_truncation_restore_must_keep_the_order_of_the_lost_lines() -> None:
    cut = "\n".join(LINES[:4]) + "\nli"
    shuffled = "\n".join(LINES[:4] + LINES[:3:-1]) + "\n"          # the lost lines come back in reverse order
    assert truncation_runs([TEN, cut, shuffled], "tail", 5, 0.9, 1, require_signature=True) == [None] * 3


def test_truncation_restore_must_add_copies_the_cut_state_lacks() -> None:
    # The file holds the ten lines twice; the cut keeps the first copy and loses most of the second.
    twice = TEN + TEN
    cut = TEN + "\n".join(LINES[:4]) + "\nli"
    edited = "line 0 edited\n" + "\n".join(LINES[1:]) + "\n" + "\n".join(LINES[:4]) + "\nli"
    # The edited state holds the lost lines in order, but only in the copy the cut state kept: nothing came back.
    assert truncation_runs([twice, cut, edited], "tail", 5, 0.9, 1, require_signature=True) == [None] * 3
    assert truncation_runs([twice, cut, twice], "tail", 5, 0.9, 1, require_signature=True) == [None, 1, None]


def test_truncation_runs_must_end_mid_line() -> None:
    cut = "\n".join(LINES[:4]) + "\nli"
    edited = "line 0 edited\n" + "\n".join(LINES[1:4]) + "\nli"   # still without its tail
    assert truncation_runs([TEN, cut, edited, TEN], "tail", 5, 0.9, 2, require_signature=True) == [None, 2, 2, None]
    assert truncation_runs([TEN, cut, edited, TEN], "tail", 5, 0.9, 1, require_signature=True) == [None] * 4
    clean_cut = "\n".join(LINES[:4]) + "\n"                       # ends at a line end: could be a deletion undone
    clean_edited = "line 0 edited\n" + "\n".join(LINES[1:4]) + "\n"
    assert truncation_runs([TEN, clean_cut, clean_edited, TEN], "tail", 5, 0.9, 2, require_signature=True) == [None] * 4
    assert truncation_runs([TEN, clean_cut, TEN], "tail", 5, 0.9, 1, require_signature=True) == [None] * 3
    # Without the signature, every restored cut counts, whatever its length.
    assert truncation_runs([TEN, clean_cut, TEN], "tail", 5, 0.9, 1, require_signature=False) == [None, 1, None]
    assert (truncation_runs([TEN, clean_cut, clean_edited, TEN], "tail", 5, 0.9, 2, require_signature=False)
            == [None, 2, 2, None])


def test_truncation_at_the_head() -> None:
    cut = "ne 5\n" + "\n".join(LINES[6:]) + "\n"                   # starts inside "line 5": lines 0-5 are lost
    assert truncation_runs([TEN, cut, TEN], "head", 5, 0.9, 1, require_signature=True) == [None, 1, None]
    assert truncation_runs([TEN, cut, TEN], "tail", 5, 0.9, 1, require_signature=True) == [None] * 3
    clean_cut = "\n".join(LINES[6:]) + "\n"                       # starts at a line start
    assert truncation_runs([TEN, clean_cut, TEN], "head", 5, 0.9, 1, require_signature=True) == [None] * 3
    edited = "ne 5\n" + "\n".join(LINES[6:]) + "\nextra\n"
    assert (truncation_runs([TEN, cut, edited, TEN + "extra\n"], "head", 5, 0.9, 2, require_signature=True)
            == [None, 2, 2, None])

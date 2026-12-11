"""Tests for nep_eda.capture: windows that start mid-line, and cut tails."""
from nep_eda.capture import cut_tail, starts_mid_line

FULL = "import os\nvalue = compute(1)\nprint(value)\n"


def test_starts_mid_line() -> None:
    assert starts_mid_line("ute(1)\nprint(value)\n", FULL)       # begins inside "value = compute(1)"
    assert not starts_mid_line(FULL, FULL)                        # the whole file
    assert not starts_mid_line("print(value)\n", FULL)            # begins at a line start
    assert not starts_mid_line("ute(1)\nprint(value)\n", None)    # no neighbour to compare with
    assert not starts_mid_line("\nprint(value)\n", FULL)          # a blank first line says nothing


def test_cut_tail() -> None:
    previous = "\n".join(f"line {i}" for i in range(10))
    cut = "\n".join(f"line {i}" for i in range(4)) + "\nli"       # last 6 lines lost, ends mid-line
    assert cut_tail(previous, cut, previous, min_lines=5, restore_share=0.9)
    assert not cut_tail(previous, cut, "line 0", min_lines=5, restore_share=0.9)    # not restored
    assert not cut_tail(previous, cut, previous, min_lines=7, restore_share=0.9)    # too few lines removed
    assert not cut_tail(None, cut, previous, min_lines=5, restore_share=0.9)

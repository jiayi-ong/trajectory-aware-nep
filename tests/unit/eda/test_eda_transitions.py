"""Tests for nep_eda.transitions: the similarity of two snapshot texts."""
from nep_eda.transitions import similarity


def test_similarity() -> None:
    assert similarity("abcd", "abcd") == 1.0
    assert similarity("abcd", "wxyz") == 0.0
    assert similarity("", "") == 1.0
    assert 0.5 < similarity("abcdef", "abcdeX") < 1.0

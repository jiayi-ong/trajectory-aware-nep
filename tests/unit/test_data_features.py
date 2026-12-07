"""Tests for the boundary-feature kernels of notebook 04: block sizes, enclosing scopes, nearest earlier similarity."""
import numpy as np
import pytest

from nep_data.edits import changed_block_sizes, changed_blocks
from nep_data.features import nearest_earlier_similarity
from nep_data.parsing import make_parser
from nep_data.scopes import enclosing_scope
from nep_eval.diffs import line_work
from nep_traj_analysis.measures import char_similarity


def test_changed_block_sizes_count_removed_and_added_lines() -> None:
    old = "a\nb\nc\nd\ne\nf\n"
    new = "a\nB\nc\nd\nX\nY\nZ\nf\n"
    # b -> B replaces 1 line with 1; e -> X, Y, Z replaces 1 line with 3.
    assert changed_block_sizes(old, new) == [(1, 1, 1, 1), (4, 6, 1, 3)]
    assert [(first, last) for first, last, _, _ in changed_block_sizes(old, new)] == changed_blocks(old, new)
    assert sum(r + a for _, _, r, a in changed_block_sizes(old, new)) == line_work(old, new)
    # A pure deletion at the end touches the last remaining line and counts the deleted lines.
    assert changed_block_sizes("a\nb\nc\n", "a\n") == [(0, 0, 2, 0)]


PYTHON = """class A:
    def f(self):
        x = 1
        return x

def g():
    pass
y = 2
"""
JAVASCRIPT = """class A {
  m() {
    return 1;
  }
}
const h = () => {
  return 2;
};
function k() { return 3; }
"""


@pytest.mark.parametrize(("grammar", "text", "line", "expected"), [
    ("python", PYTHON, 2, "A/f"),
    ("python", PYTHON, 6, "g"),
    ("python", PYTHON, 7, ""),
    ("python", PYTHON, 4, ""),  # the blank line between the class and g belongs to no function
    ("javascript", JAVASCRIPT, 2, "A/m"),
    ("javascript", JAVASCRIPT, 6, "h"),
    ("javascript", JAVASCRIPT, 8, "k"),
    ("typescript", "class B {\n  run(): void {\n    go();\n  }\n}\n", 2, "B/run"),
])
def test_enclosing_scope_names_the_named_functions_and_classes_around_a_line(
        grammar: str, text: str, line: int, expected: str) -> None:
    data = text.encode("utf-8")
    assert enclosing_scope(make_parser(grammar).parse(data).root_node, data, line) == expected


def test_enclosing_scope_clips_a_line_past_the_end() -> None:
    data = PYTHON.encode("utf-8")
    assert enclosing_scope(make_parser("python").parse(data).root_node, data, 99) == ""


def test_nearest_earlier_similarity_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    words = ["alpha", "beta", "gamma", "delta"]
    texts = [" ".join(rng.choice(words, size=6)) for _ in range(9)]
    texts[5] = texts[1]  # an exact return
    states = [0, 1, 1, 2, 3, 4, 4, 5, 6]  # positions 1-2 and 5-6 share a state
    result = nearest_earlier_similarity(texts, states)
    for i in range(len(texts)):
        if i == 0 or states[i] == states[i - 1]:
            assert np.isnan(result[i])  # not the start of a new state
            continue
        earlier = [j for j in range(i) if states[j] < states[i - 1]]
        expected = max((char_similarity(texts[i], texts[j]) for j in earlier), default=np.nan)
        assert result[i] == pytest.approx(expected, nan_ok=True)
    assert result[5] == pytest.approx(1.0)

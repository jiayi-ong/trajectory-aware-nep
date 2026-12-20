"""Tests for the two formatting-equivalence rules of nep_data.formatting (notebook 03)."""
import re

import pytest

from nep_data.formatting import fmt_layout, normalize_line_endings, token_fingerprints, tree_tokens
from nep_data.parsing import make_parser


def same_tokens(grammar: str, a: str, b: str, keep_comments: bool = True) -> bool:
    parser = make_parser(grammar)
    which = 0 if keep_comments else 1  # token_fingerprints returns (with comments, without comments)
    fingerprints = [token_fingerprints(parser.parse(t.encode("utf-8")).root_node, t.encode("utf-8"))[which]
                    for t in (a, b)]
    return fingerprints[0] == fingerprints[1]


def test_fmt_layout_normalizes_blank_lines_trailing_space_and_final_newline() -> None:
    a = "x = 1   \n\n\n   \ny = 2"
    b = "\nx = 1\n\ny = 2\n\n"
    assert fmt_layout(a, "python") == fmt_layout(b, "python") == "x = 1\n\ny = 2\n"
    assert fmt_layout("a\r\nb\r\n", "python") == fmt_layout("a\nb\n", "python")


def test_fmt_layout_keeps_python_indentation_but_not_javascript() -> None:
    assert fmt_layout("if x:\n    a()\n    b()\n", "python") != fmt_layout("if x:\n    a()\nb()\n", "python")
    assert fmt_layout("if (x) {\n    a();\n}\n", "js_ts") == fmt_layout("if (x) {\na();\n}\n", "js_ts")


def test_fmt_layout_does_not_absorb_line_wrapping() -> None:
    assert fmt_layout("f(a, b)\n", "python") != fmt_layout("f(a,\n  b)\n", "python")


@pytest.mark.parametrize("grammar", ["python", "javascript"])
def test_tokens_ignore_spacing_and_line_wrapping(grammar: str) -> None:
    assert same_tokens(grammar, "f(a, b)\n", "f( a,\n   b )\n")


def test_tokens_keep_whitespace_inside_strings() -> None:
    assert not same_tokens("python", 'x = "a  b"\n', 'x = "a b"\n')
    assert not same_tokens("javascript", "const x = 'a  b';\n", "const x = 'a b';\n")


@pytest.mark.parametrize(("grammar", "a", "b"), [
    # tree-sitter-python keeps the text of a string with an escape sequence outside any leaf.
    ("python", 'x = "for the \\n end"\n', 'x = "for the \\n regression"\n'),
    ("python", 'x = f"{v:>10}"\n', 'x = f"{v:>12}"\n'),
    ("javascript", "const x = `a ${b} c`;\n", "const x = `a ${b} d`;\n"),
])
def test_tokens_see_all_text_inside_strings(grammar: str, a: str, b: str) -> None:
    assert not same_tokens(grammar, a, b)


@pytest.mark.parametrize(("grammar", "text"), [
    ("python", 'def f(:\n    return {1: 2,, "a\\tb"}\n  x = = 3\n'),
    ("python", 'print(f"{a!r:>{w}}", "\\n")\nclass :\n'),
    ("javascript", "function (a, { return `x${a}` ;; }\nconst = 'q\\n';\n"),
])
def test_tokens_cover_every_non_whitespace_character(grammar: str, text: str) -> None:
    """Broken code included: no text may fall outside the tokens, or a real change could pass as formatting."""
    data = text.encode("utf-8")
    root = make_parser(grammar).parse(data).root_node
    joined = b"".join(token for _, token, _ in tree_tokens(root, data))
    assert re.sub(rb"\s+", b"", joined) == re.sub(rb"\s+", b"", data)


@pytest.mark.parametrize(("grammar", "a", "b"), [
    ("python", "x = 1  # note   \n", "x = 1  # note\n"),
    ("javascript", "/* a   \n   b */\nlet x;\n", "/* a\n   b */\nlet x;\n"),
    ("python", 's = """a\r\nb"""  # c\r\nt = 1\r\n', 's = """a\nb"""  # c\nt = 1\n'),
    ("javascript", "const s = `a\r\nb`; // c\r\n", "const s = `a\nb`; // c\n"),
])
def test_trailing_spaces_and_line_endings_are_formatting(grammar: str, a: str, b: str) -> None:
    """Trailing spaces are invisible, and both languages read CRLF inside strings as LF."""
    assert same_tokens(grammar, normalize_line_endings(a), normalize_line_endings(b))


@pytest.mark.parametrize(("grammar", "a", "b"), [
    ("python", "x = 1  # old\n", "x = 1  # new\n"),
    ("javascript", "let x = 1; // old\n", "let x = 1; // new\n"),
])
def test_comments_count_as_content_unless_ignored(grammar: str, a: str, b: str) -> None:
    assert not same_tokens(grammar, a, b, keep_comments=True)
    assert same_tokens(grammar, a, b, keep_comments=False)


def test_a_line_break_that_changes_the_syntax_tree_is_content() -> None:
    """Same tokens at the same depths, different trees: `return x` returns x; `return` then `x` returns None."""
    assert not same_tokens("python", "def f(x):\n    return x\n", "def f(x):\n    return\n    x\n")


def test_python_block_membership_is_content_but_uniform_reindent_is_not() -> None:
    """Moving a statement out of a block changes behaviour; re-indenting a whole block by the same amount does not."""
    four = "def f(x):\n    if x:\n        return 1\n    return 2\n"
    two = "def f(x):\n  if x:\n    return 1\n  return 2\n"
    assert same_tokens("python", four, two)
    assert not same_tokens("python", "if x:\n    a()\n    b()\n", "if x:\n    a()\nb()\n")

"""Tests for nep_data.syntax: the syntax of one state and the mid-edit flag of one step (protocol DR-05)."""
from nep_data.syntax import mid_edit_flags, state_syntax

PLACEHOLDERS = ["<SECRET>"]


def test_clean_python_parses_in_both_parsers():
    result = state_syntax("def f(x):\n    return x\n", "python", PLACEHOLDERS)
    assert result["grammar"] == "python"
    assert result["ts_parses"] and result["ast_parses"]
    assert result["error_lines"] == []


def test_half_typed_python_has_an_error_on_its_line():
    result = state_syntax("x = 1\ndef f(:\n    pass\n", "python", PLACEHOLDERS)
    assert not result["ts_parses"] and not result["ast_parses"]
    assert any(first <= 1 <= last for first, last in result["error_lines"])


def test_a_redaction_tag_is_not_a_syntax_error():
    result = state_syntax("key = <SECRET>\n", "python", PLACEHOLDERS)
    assert result["ts_parses"] and result["ast_parses"]


def test_javascript_gets_a_grammar_and_no_ast_check():
    result = state_syntax("const a = 1;\n", "js_ts", PLACEHOLDERS)
    assert result["grammar"] == "javascript" and result["ts_parses"]
    assert result["ast_parses"] is None


def test_the_unknown_family_has_no_syntax():
    result = state_syntax("anything", "unknown", PLACEHOLDERS)
    assert result["grammar"] is None and result["ts_parses"] is None and result["error_lines"] is None


def test_an_error_inside_the_changed_block_is_mid_edit():
    assert mid_edit_flags("x = 1\ny = 2\n", "x = 1\ny = (\n", [(1, 1)], window=2) == (True, False)


def test_an_error_far_from_the_change_is_elsewhere():
    old = "".join(f"v{i} = {i}\n" for i in range(20))
    new = old.replace("v15 = 15", "v15 = 16")
    assert mid_edit_flags(old, new, [(0, 0)], window=2) == (False, True)


def test_the_window_counts_lines_on_both_sides_of_a_block():
    old = "".join(f"v{i} = {i}\n" for i in range(20))
    new = old.replace("v10 = 10", "v10 = 11")  # the block is line 10
    assert mid_edit_flags(old, new, [(12, 12)], window=2) == (True, False)
    assert mid_edit_flags(old, new, [(13, 13)], window=2) == (False, True)
    assert mid_edit_flags(old, new, [(8, 8)], window=2) == (True, False)


def test_a_clean_target_is_neither():
    assert mid_edit_flags("a = 1\n", "a = 2\n", [], window=2) == (False, False)


def test_python_warnings_during_the_ast_check_are_silenced():
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = state_syntax("x = 1if True else 2\n", "python", PLACEHOLDERS)
    assert result["ast_parses"] is not None
    assert not [w for w in caught if issubclass(w.category, SyntaxWarning)]

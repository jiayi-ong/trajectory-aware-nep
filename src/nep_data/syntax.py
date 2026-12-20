"""Syntax of a state, and whether a step leaves the code half-typed where it edited (protocol DR-05).

A developer's file is often not valid code while they type. A state that does not parse is not "code without
structure". It is code in the middle of an edit, and it may be harder to predict. tree-sitter (error-tolerant)
marks the broken regions as ERROR or MISSING nodes. For Python, the standard library's `ast` parser gives a
strict second opinion.

A step is **mid-edit** when its target state has a syntax error within `window` lines of a block the step changed.
`mid_edit` is an attribute and a feature, never a filter.
"""
import ast
import warnings

from nep_data.edits import changed_blocks
from nep_data.locations import grammar_for
from nep_data.parsing import error_spans, neutralize_placeholders
from nep_eda.language import parse

__all__ = ["mid_edit_flags", "state_syntax"]


def state_syntax(text: str, family: str, placeholders: list[str]) -> dict:
    """The syntax of one state.

    Redaction tags are replaced by identifiers of the same length first, so that they are not syntax errors and
    line numbers do not move. Line endings are left as they are, for the same reason.

    Args:
        text: The state's text.
        family: The stream's language family: "python", "js_ts" or "unknown".
        placeholders: The redaction tags of the dataset.

    Returns:
        A dict with:
        - `grammar`: "python", "javascript" or "typescript" (for JS/TS, chosen per state as in notebook 02);
          None for "unknown".
        - `ts_parses`: True when tree-sitter finds no ERROR or MISSING node.
        - `error_lines`: the (first line, last line) of each outermost error region, 0-based.
        - `error_bytes`: the bytes inside outermost ERROR nodes.
        - `ast_parses`: for Python, whether `ast.parse` accepts the text; None for other families.
        For "unknown", every value but `grammar` is None: syntax is unavailable, not error-free.
    """
    grammar = grammar_for(text, family)
    if grammar is None:
        return {"grammar": None, "ts_parses": None, "error_lines": None, "error_bytes": None, "ast_parses": None}
    neutral = neutralize_placeholders(text, placeholders)
    spans = error_spans(parse(neutral, grammar))
    ast_parses = None
    if family == "python":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # ast warns on odd literals; only whether it parses matters here
                ast.parse(neutral)
            ast_parses = True
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            ast_parses = False
    return {"grammar": grammar, "ts_parses": not spans, "error_lines": sorted((first, last) for first, last, _ in spans),
            "error_bytes": sum(size for _, _, size in spans), "ast_parses": ast_parses}


def mid_edit_flags(old: str, new: str, error_lines: list[tuple[int, int]], window: int) -> tuple[bool, bool]:
    """Whether a step leaves a syntax error near what it changed.

    Args:
        old: The source state's text.
        new: The target state's text.
        error_lines: state_syntax(new, ...)["error_lines"].
        window: Lines on each side of a changed block that still count as "near".

    Returns:
        (mid_edit, error_elsewhere). `mid_edit` is True when an error region of the target overlaps a changed
        block (nep_data.edits.changed_blocks, in the target's lines) widened by `window` lines on each side.
        `error_elsewhere` is True when the target has errors but none is near a changed block.
    """
    if not error_lines:
        return False, False
    blocks = changed_blocks(old, new)
    near = any(first <= block_last + window and last >= block_first - window
               for first, last in error_lines for block_first, block_last in blocks)
    return near, not near

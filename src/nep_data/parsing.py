"""Error-tolerant parsing of Python, JavaScript and TypeScript with tree-sitter.

tree-sitter is built for code editors, where code is constantly unfinished. On
broken input it still returns a full syntax tree and marks the broken regions
as ERROR nodes (text it could not fit into the grammar) or MISSING nodes (a
token it had to assume, such as a closing bracket). run_0002 section 5.3 step 5
proposed it because Python's own parser fails on about 41 % of Python-looking
files and cannot read JavaScript or TypeScript at all.

Needs the `parsing` extra: tree-sitter and its three grammars.
"""
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

__all__ = ["FAMILY_OF_GRAMMAR", "GRAMMARS", "error_node_count", "error_spans", "make_parser", "neutralize_placeholders"]

GRAMMARS = {
    "python": tree_sitter_python.language,
    "javascript": tree_sitter_javascript.language,
    "typescript": tree_sitter_typescript.language_typescript,
}
# Language families of run_0002 assumption A: JavaScript and TypeScript are merged, because
# TypeScript's grammar also accepts plain JavaScript and the two cannot be told apart reliably.
FAMILY_OF_GRAMMAR = {"python": "python", "javascript": "js_ts", "typescript": "js_ts"}


def make_parser(grammar: str) -> Parser:
    """Returns a tree-sitter parser for one of GRAMMARS."""
    return Parser(Language(GRAMMARS[grammar]()))


def neutralize_placeholders(text: str, placeholders: list[str]) -> str:
    """Replaces each redaction placeholder by an identifier of the same length.

    DECODE redacts sensitive values with tags such as <SECRET>, which are not
    valid code in any of the three languages. Replacing "<SECRET>" by
    "_SECRET_" keeps every line and column in place, so that redaction is not
    counted as a syntax error. The result is used for parsing only; stored text
    is never rewritten.

    Args:
        text: The file text.
        placeholders: Tags of the form "<NAME>".

    Returns:
        The text with each tag's angle brackets replaced by underscores.
    """
    for tag in placeholders:
        text = text.replace(tag, "_" + tag[1:-1] + "_")
    return text


def error_spans(root: Node) -> list[tuple[int, int, int]]:
    """Lists the outermost error regions of a syntax tree.

    Only subtrees whose `has_error` is true are visited, so error-free regions
    cost nothing. An ERROR node is reported once, without the errors nested in
    it. A MISSING node covers no text, so its byte count is 0.

    Args:
        root: The root node of a parsed tree.

    Returns:
        One (first line, last line, bytes) triple per error region, with
        0-based line numbers, in no particular order.
    """
    if not root.has_error:
        return []
    found = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_missing:
            found.append((node.start_point[0], node.start_point[0], 0))
        elif node.type == "ERROR":
            found.append((node.start_point[0], node.end_point[0], node.end_byte - node.start_byte))
        else:
            stack.extend(child for child in node.children if child.has_error or child.is_missing)
    return found


def error_node_count(root: Node) -> int:
    """Counts every ERROR and MISSING node of a syntax tree, nested ones included.

    When a grammar cannot make sense of a file at all, tree-sitter may wrap the
    whole file in one ERROR node. The error-byte share is then 1.0 for every
    grammar and cannot tell the languages apart. The number of nested error
    nodes still can: in notebook 02 it resolved 89 % of such ties in agreement
    with the other snapshots of the same stream.

    Args:
        root: The root node of a parsed tree.

    Returns:
        The number of ERROR and MISSING nodes.
    """
    count = 0
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_missing or node.type == "ERROR":
            count += 1
        stack.extend(child for child in node.children if child.has_error or child.is_missing)
    return count

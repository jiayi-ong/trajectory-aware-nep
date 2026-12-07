"""Formatting equivalence of two snapshots: a line-layout rule and a token rule (run_0002 section 5.3, step 4).

Two snapshots are formatting-equivalent under a rule when the rule maps them
to the same value. A transition between formatting-equivalent snapshots is
"formatting-only": it changed how the code looks, not what it says.
"""
import hashlib
import re
from collections.abc import Iterator

from tree_sitter import Node

__all__ = ["ATOMIC_TYPES", "COMMENT_TYPES", "fmt_layout", "normalize_line_endings", "token_fingerprints", "tree_tokens"]

# Leaf node types that hold comments in the Python, JavaScript and TypeScript grammars.
COMMENT_TYPES = frozenset({"comment", "html_comment"})
# String literals (with f-string and template parts) are kept whole, as one token each.
ATOMIC_TYPES = frozenset({"string", "template_string"})
_WHITESPACE = re.compile(rb"\s+")
_TRAILING_SPACE = re.compile(rb"[ \t]+(?=\n|$)")


def normalize_line_endings(text: str) -> str:
    """Turns CRLF and lone CR line endings into LF.

    Both Python and JavaScript read a line break inside a string literal as
    LF whatever its bytes in the file, so a change of line endings is
    formatting even inside strings. Apply this before parsing for fmt_tokens.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n")


def fmt_layout(text: str, family: str) -> str:
    """Normalizes the line layout of a file (rule `fmt_layout`).

    Line endings become LF; trailing whitespace is removed from every line
    (so whitespace-only lines become empty); runs of blank lines become one;
    blank lines at the start and end are dropped and the text ends with one
    newline. Leading indentation is kept for Python, where it decides which
    block a statement belongs to, and removed for JavaScript and TypeScript,
    where it carries no meaning. Line wrapping is not absorbed.

    Args:
        text: The file text.
        family: "python" or "js_ts".

    Returns:
        The normalized text.
    """
    lines = [line.rstrip() for line in normalize_line_endings(text).split("\n")]
    if family != "python":
        lines = [line.lstrip() for line in lines]
    kept: list[str] = []
    for line in lines:
        if line == "" and kept and kept[-1] == "":
            continue
        kept.append(line)
    return "\n".join(kept).strip("\n") + "\n"


def _uncovered(gap: bytes, depth: int) -> Iterator[tuple[str, bytes, int]]:
    """Yields the non-whitespace pieces of text that lies between two tokens (inside error regions)."""
    if gap and not gap.isspace():
        for piece in _WHITESPACE.split(gap):
            if piece:
                yield "uncovered", piece, depth


def tree_tokens(root: Node, data: bytes) -> Iterator[tuple[str, bytes, int]]:
    """Yields a syntax tree in pre-order as (node type, text, depth): its structure and its tokens.

    Every internal node is yielded with empty text, as a marker of the
    tree's structure. The tokens are the leaves of the tree (keywords,
    names, operators, comments), except that a whole string literal
    (ATOMIC_TYPES) is one token: whitespace inside a string is content, and
    tree-sitter-python keeps a string's text outside any leaf when it holds
    an escape sequence. Whitespace between tokens is not part of any token.
    Any other text that falls between two tokens (it happens inside error
    regions) is yielded piece by piece with type "uncovered", so that no
    non-whitespace character of the file is left out.

    The structure markers matter because a change of whitespace can change
    the meaning of code without changing its tokens: in Python, indentation
    decides which block a statement belongs to, and `return x` differs from
    `return` followed by `x` on the next line. Pre-order types with depths
    determine the whole tree, so equal sequences mean equal syntax trees.

    Args:
        root: The root node of a parsed tree.
        data: The bytes that were parsed.

    Yields:
        (type, text, depth) per internal node (text b"") and per token.
    """
    cursor = root.walk()
    depth = 0
    covered = 0  # the end of the last token yielded
    while True:
        node = cursor.node
        if node.child_count == 0 or node.type in ATOMIC_TYPES:
            yield from _uncovered(data[covered:node.start_byte], depth)
            yield node.type, data[node.start_byte:node.end_byte], depth
            covered = max(covered, node.end_byte)
        else:
            yield node.type, b"", depth
            cursor.goto_first_child()
            depth += 1
            continue
        while not cursor.goto_next_sibling():
            if not cursor.goto_parent():
                yield from _uncovered(data[covered:], 0)
                return
            depth -= 1


def token_fingerprints(root: Node, data: bytes) -> tuple[str, str]:
    """Returns hashes of the syntax tree and its tokens (rules `fmt_tokens` and `fmt_tokens_no_comments`).

    Two snapshots are token-equivalent when their tree_tokens sequences
    (node type, token text, depth) are equal: they have the same syntax
    tree and the same tokens, and differ only in whitespace between tokens
    and in line wrapping. Whitespace inside strings is part of the string's
    tokens and so counts as content. Spaces at the end of a comment's lines
    are removed, because a reader cannot see them. The second hash leaves
    comment tokens out, so that changes to comments also count as
    formatting. Both hashes come from one walk of the tree. Parse text with
    normalized line endings (normalize_line_endings), so that a change of
    line endings inside a string or comment is formatting too.

    Args:
        root: The root node of a parsed tree.
        data: The bytes that were parsed.

    Returns:
        (hash with comments, hash without comments), 32 hexadecimal characters each.
    """
    with_comments, without_comments = hashlib.blake2b(digest_size=16), hashlib.blake2b(digest_size=16)
    for kind, text, depth in tree_tokens(root, data):
        is_comment = kind in COMMENT_TYPES
        if is_comment:
            text = _TRAILING_SPACE.sub(b"", text)
        item = kind.encode("utf-8") + b"\x00" + text + b"\x00" + str(depth).encode("ascii") + b"\x01"
        with_comments.update(item)
        if not is_comment:
            without_comments.update(item)
    return with_comments.hexdigest(), without_comments.hexdigest()

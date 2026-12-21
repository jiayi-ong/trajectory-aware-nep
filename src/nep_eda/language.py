"""Language family of a snapshot (Python or JS/TS) from tree-sitter parse errors, and the vote of a stream.

DECODE has no file name or language column. The method is that of data-engineering notebook 02, written again here:
parse the text with each grammar and keep the language whose grammar leaves the least broken text. A snapshot that
is broken mid-edit can mislead one parse, so a stream takes the majority of several of its snapshots.
"""
import numpy as np
import pandas as pd
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

_PARSERS = {
    "python": Parser(Language(tree_sitter_python.language())),
    "javascript": Parser(Language(tree_sitter_javascript.language())),
    "typescript": Parser(Language(tree_sitter_typescript.language_typescript())),
}



def parse(text: str, grammar: str) -> Node:
    """Parses a text with one grammar and returns the root node of its syntax tree.

    Args:
        text: The code text.
        grammar: "python", "javascript" or "typescript".

    Returns:
        The root node. Byte offsets in the tree refer to the text's UTF-8 encoding.
    """
    return _PARSERS[grammar].parse(text.encode("utf-8")).root_node

def error_key(text: str, grammar: str) -> tuple[float, int]:
    """Measures how badly one grammar fails on a text.

    Args:
        text: The code text.
        grammar: "python", "javascript" or "typescript".

    Returns:
        (error-byte share, error nodes). The error-byte share is the number of bytes inside outermost ERROR nodes,
        divided by the text's UTF-8 length. Error nodes counts every ERROR node, nested ones included, plus every
        MISSING node (a token the parser had to invent, which covers no bytes). (0.0, 0) means the text parses.
    """
    data = text.encode("utf-8")
    root = _PARSERS[grammar].parse(data).root_node
    if not root.has_error:
        return 0.0, 0
    error_bytes, error_nodes = 0, 0
    stack: list[tuple[Node, bool]] = [(root, False)]
    while stack:
        node, inside_error = stack.pop()
        if node.is_missing:
            error_nodes += 1
            continue
        if node.is_error:
            error_nodes += 1
            if not inside_error:
                error_bytes += node.end_byte - node.start_byte
            inside_error = True
        # Only subtrees that contain an error are visited.
        stack.extend((child, inside_error) for child in node.children if child.has_error)
    return error_bytes / max(len(data), 1), error_nodes


def snapshot_family(text: str) -> str:
    """Names the language family of one text: "python", "js_ts" or "tie".

    The Python key is compared with the smaller of the JavaScript and TypeScript keys. Keys compare as tuples, so
    the error-byte share decides first and the number of error nodes breaks ties (data-engineering notebook 02 found
    that the count of error nodes resolves most cases where the whole file is one error). Equal keys give "tie",
    for example a text that parses in both languages.
    """
    python = error_key(text, "python")
    js_ts = error_key(text, "javascript")
    if js_ts != (0.0, 0):  # (0, 0) is the best possible key, so TypeScript is parsed only if JavaScript failed
        js_ts = min(js_ts, error_key(text, "typescript"))
    if python < js_ts:
        return "python"
    if js_ts < python:
        return "js_ts"
    return "tie"


def even_sample(snapshots: pd.DataFrame, per_stream: int) -> pd.DataFrame:
    """Keeps at most `per_stream` evenly spaced snapshots of each stream.

    The kept positions are round(linspace(0, n - 1, k)) with k = min(n, per_stream), for a stream of n snapshots,
    so the first and the last snapshot are always kept.

    Args:
        snapshots: Rows with `stream_id` and `stream_pos` (0 .. n-1 inside each stream).
        per_stream: The most snapshots kept per stream.

    Returns:
        The kept rows, sorted by (`stream_id`, `stream_pos`).
    """
    sizes = snapshots.groupby("stream_id")["stream_pos"].transform("size")
    keep = np.zeros(len(snapshots), dtype=bool)
    for n in sorted(sizes.unique()):
        positions = np.unique(np.linspace(0, n - 1, min(n, per_stream)).round().astype(int))
        keep |= (sizes.to_numpy() == n) & np.isin(snapshots["stream_pos"].to_numpy(), positions)
    return snapshots[keep].sort_values(["stream_id", "stream_pos"]).reset_index(drop=True)


def vote_family(families: pd.DataFrame) -> pd.DataFrame:
    """The family of each stream: the majority of its snapshots' families, ignoring ties.

    Args:
        families: Rows with `stream_id` and `family` ("python", "js_ts" or "tie").

    Returns:
        One row per stream: `stream_id`, `n_python`, `n_js_ts`, `n_tie` and `family`. The family is "python" or
        "js_ts" when one has more votes, and "unknown" when they have equally many (including none).
    """
    counts = pd.crosstab(families["stream_id"], families["family"])
    votes = pd.DataFrame({
        "stream_id": counts.index,
        "n_python": counts.get("python", 0),
        "n_js_ts": counts.get("js_ts", 0),
        "n_tie": counts.get("tie", 0),
    }).reset_index(drop=True)
    votes["family"] = np.select([votes["n_python"] > votes["n_js_ts"], votes["n_js_ts"] > votes["n_python"]],
                                ["python", "js_ts"], "unknown")
    return votes

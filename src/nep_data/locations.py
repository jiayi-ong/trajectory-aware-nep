"""Structural locations of edits: which units of a file each step of a clean stream touches.

A location is a named unit of the file, found with tree-sitter. Two granularities are measured
(data_engineering/notebooks/02_locations.ipynb):
- "top": each top-level function, class or other named definition is one unit. The other top-level statements
  (imports, assignments, calls, comments) form module-level blocks: each maximal run of them between two
  definitions is one block.
- "member": as "top", but each method of a top-level class is a unit of its own. The rest of the class (its header
  and fields) stays the class's unit.

A unit is identified by its kind and name, never by its line numbers, so lines added above a function do not
change the function's ID. A block is identified by the definition it follows ("block:start" before the first one).
The same name defined twice gets "#2", "#3" in order.

A step touches the units that hold its changed lines: removed lines are looked up in the state before the step,
added lines in the state after it. The line alignment is that of the diff the labelling prompt shows. A changed
line that is blank is ignored. A changed line inside a top-level ERROR node (code that tree-sitter cannot parse
at the top level, such as a definition whose header is half-typed), or outside every unit, has no reliable unit.

The location-switch rule (design of trajectory_v3, from the review of run_0003): a substantive step switches
location when its set of touched units and that of the previous substantive step of the stream are both reliable,
both nonempty and disjoint. Overlapping sets are no switch. Steps that are not substantive keep the previous set.
A step whose units are not reliable, and the next substantive step after it, are "unclear".
"""
from difflib import SequenceMatcher

import pandas as pd
from tree_sitter import Node

from nep_eda.language import error_key, parse
from nep_eval.diffs import split_lines

LEVELS = ("top", "member")
ERROR_LINE = "!error"  # marks a line inside a top-level ERROR node

PYTHON_DEFINITIONS = {"function_definition": "def", "class_definition": "class"}
JS_DEFINITIONS = {"function_declaration": "def", "generator_function_declaration": "def",
                  "class_declaration": "class", "abstract_class_declaration": "class",
                  "interface_declaration": "type", "type_alias_declaration": "type", "enum_declaration": "type"}
JS_FUNCTION_VALUES = ("arrow_function", "function_expression", "function", "generator_function", "class")
JS_MEMBERS = ("method_definition", "abstract_method_signature", "method_signature")


def grammar_for(text: str, family: str) -> str | None:
    """The tree-sitter grammar to parse a state with, or None for the "unknown" family.

    For "js_ts", the grammar that leaves less broken text wins, as in EDA notebook 08; ties go to JavaScript.
    """
    if family == "python":
        return "python"
    if family != "js_ts":
        return None
    javascript = error_key(text, "javascript")
    if javascript == (0.0, 0):
        return "javascript"
    return "javascript" if javascript <= error_key(text, "typescript") else "typescript"


def _last_row(node: Node) -> int:
    """The last line a node covers: a node that ends at column 0 ends on the line before."""
    row, column = node.end_point
    return row - 1 if column == 0 and row > node.start_point[0] else row


def _name(node: Node | None, source: bytes) -> str | None:
    """The text of a node's "name" field, or None."""
    name = node.child_by_field_name("name") if node is not None else None
    return source[name.start_byte:name.end_byte].decode("utf-8", "replace") if name is not None else None


def _definition(node: Node, grammar: str, source: bytes) -> tuple[str, str, Node] | None:
    """(kind, name, node with the class body) if a top-level node is a named definition, else None."""
    if grammar == "python":
        inner = node.child_by_field_name("definition") if node.type == "decorated_definition" else node
        if inner is not None and inner.type in PYTHON_DEFINITIONS and _name(inner, source):
            return PYTHON_DEFINITIONS[inner.type], _name(inner, source), inner
        return None
    inner = node.child_by_field_name("declaration") if node.type == "export_statement" else node
    if inner is None:
        return None
    if inner.type in JS_DEFINITIONS and _name(inner, source):
        return JS_DEFINITIONS[inner.type], _name(inner, source), inner
    if inner.type in ("lexical_declaration", "variable_declaration"):
        # `const f = () => ...` defines a function; a declaration of several names is left as a statement.
        declarators = [c for c in inner.named_children if c.type == "variable_declarator"]
        if len(declarators) == 1:
            value = declarators[0].child_by_field_name("value")
            if value is not None and value.type in JS_FUNCTION_VALUES and _name(declarators[0], source):
                return "def", _name(declarators[0], source), value
    return None


def _members(class_node: Node, grammar: str, source: bytes) -> list[tuple[str, Node]]:
    """(name, node) of each method in a class body."""
    body = class_node.child_by_field_name("body")
    if body is None:
        return []
    members = []
    for child in body.named_children:
        inner = child.child_by_field_name("definition") if child.type == "decorated_definition" else child
        is_method = (inner is not None and inner.type == "function_definition") if grammar == "python" \
            else child.type in JS_MEMBERS
        if is_method and _name(inner, source):
            members.append((_name(inner, source), child))
    return members


def unit_lines(text: str, family: str) -> dict[str, list[str | None]] | None:
    """The unit of every line of a state, at each level.

    Args:
        text: The state's text.
        family: The stream's language family: "python", "js_ts" or "unknown".

    Returns:
        {level: one entry per line of split_lines(text)}. An entry is a unit key such as "def:load",
        "class:Store", "def:Store.save" (member level only), "block:start" or "block:after:def:load"; ERROR_LINE
        inside a top-level ERROR node; or None outside every top-level node (a blank line between two of them).
        None for the "unknown" family, which has no grammar.
    """
    grammar = grammar_for(text, family)
    if grammar is None:
        return None
    source = text.encode("utf-8")
    n_lines = len(split_lines(text))
    lines = {level: [None] * n_lines for level in LEVELS}
    seen: dict[str, int] = {}

    def unique(key: str) -> str:
        seen[key] = seen.get(key, 0) + 1
        return key if seen[key] == 1 else f"{key}#{seen[key]}"

    def assign(level: str, first: int, last: int, key: str) -> None:
        for row in range(first, min(last, n_lines - 1) + 1):
            lines[level][row] = key

    block_key = "block:start"
    for node in parse(text, grammar).children:
        first, last = node.start_point[0], _last_row(node)
        if node.type == "ERROR":
            for level in LEVELS:
                assign(level, first, last, ERROR_LINE)
            continue
        definition = _definition(node, grammar, source)
        if definition is None:
            for level in LEVELS:
                assign(level, first, last, block_key)
            continue
        kind, name, inner = definition
        key = unique(f"{kind}:{name}")
        for level in LEVELS:
            assign(level, first, last, key)
        if kind == "class":
            for member_name, member in _members(inner, grammar, source):
                assign("member", member.start_point[0], _last_row(member), unique(f"def:{name}.{member_name}"))
        block_key = f"block:after:{key}"
    return lines


def changed_lines(old_text: str, new_text: str) -> tuple[list[int], list[int]]:
    """The changed non-blank lines of one step: removed lines (in the old state) and added lines (in the new one).

    The alignment is difflib's default matcher, as in nep_eval.diffs.unified_diff_text, so these are the changed
    lines of the diff the labelling prompt shows. Blank lines are left out.

    Args:
        old_text: The state before the step.
        new_text: The state after the step.

    Returns:
        (indices into split_lines(old_text), indices into split_lines(new_text)).
    """
    old_lines, new_lines = split_lines(old_text), split_lines(new_text)
    removed, added = [], []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, old_lines, new_lines).get_opcodes():
        if tag != "equal":
            removed += [k for k in range(i1, i2) if old_lines[k].strip()]
            added += [k for k in range(j1, j2) if new_lines[k].strip()]
    return removed, added


def touched_units(changed: tuple[list[int], list[int]], old_units: list[str | None],
                  new_units: list[str | None]) -> tuple[frozenset[str], int, int]:
    """The units one step touches, at one level.

    Args:
        changed: changed_lines(old_text, new_text).
        old_units: unit_lines(old_text, ...)[level].
        new_units: unit_lines(new_text, ...)[level].

    Returns:
        (the touched unit keys, changed lines inside a top-level ERROR node, changed lines outside every unit).
        The last count should be about zero: every non-blank line belongs to some top-level node.
    """
    removed, added = changed
    keys = [old_units[k] for k in removed] + [new_units[k] for k in added]
    touched = frozenset(key for key in keys if key is not None and key != ERROR_LINE)
    return touched, sum(key == ERROR_LINE for key in keys), sum(key is None for key in keys)


def substantive(steps: pd.DataFrame) -> pd.Series:
    """Whether each clean step changes more than whitespace and anonymization.

    Args:
        steps: Rows of the clean steps table (`changed`, `whitespace_only`, `redaction_class`).

    Returns:
        A boolean Series aligned with `steps`.
    """
    return steps["changed"] & ~steps["whitespace_only"] & (steps["redaction_class"] != "flip only")


def location_status(touched: frozenset[str] | None, unreliable: int) -> str:
    """"mapped" when every changed non-blank line has a unit and there is at least one; "no_units" when the family
    has no grammar (touched is None); otherwise "unreliable". `unreliable` counts the changed lines without a
    reliable unit (the two counts of touched_units added together)."""
    if touched is None:
        return "no_units"
    return "mapped" if touched and unreliable == 0 else "unreliable"


def location_switches(stream_steps: pd.DataFrame) -> list[str]:
    """Applies the location-switch rule to the steps of one stream.

    Args:
        stream_steps: One stream's steps in order of `pos`, with `substantive` (bool), `status` (location_status)
            and `touched` (frozenset, or None).

    Returns:
        One of "yes", "no", "unclear" or "excluded" (not substantive) per step, in order.
    """
    out = []
    reference: frozenset[str] | None = None
    for step in stream_steps.to_dict("records"):
        if not step["substantive"]:
            out.append("excluded")  # keeps the reference
            continue
        if step["status"] != "mapped":
            out.append("unclear")
            reference = None
            continue
        out.append("unclear" if reference is None else ("yes" if reference.isdisjoint(step["touched"]) else "no"))
        reference = step["touched"]
    return out

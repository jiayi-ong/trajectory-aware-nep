"""The named functions and classes that enclose a line of code, read from a tree-sitter tree.

run_0002 section 5.4 proposes a change of the enclosing function or class as
a boundary signal. Its regex version (the top-level `def` or `class` above
the largest changed block) was weak; this reads real scopes from the syntax
tree, including nested ones and JavaScript functions stored in variables.
"""
from tree_sitter import Node

__all__ = ["BINDING_TYPES", "FUNCTION_VALUES", "SCOPE_TYPES", "enclosing_scope"]

# Function and class definitions that carry a `name` field (Python, JavaScript, TypeScript).
SCOPE_TYPES = frozenset({
    "function_definition", "class_definition",
    "function_declaration", "generator_function_declaration", "class_declaration",
    "abstract_class_declaration", "method_definition", "function_expression", "class",
})
# Nodes that bind a function to a name, as in `const f = () => {...}` or a class field `f = () => {...}`.
BINDING_TYPES = frozenset({"variable_declarator", "field_definition", "public_field_definition"})
FUNCTION_VALUES = frozenset({"arrow_function", "function_expression", "function"})


def _name(node: Node, data: bytes) -> str:
    """The node's name, or "" when it is anonymous."""
    name = node.child_by_field_name("name") or node.child_by_field_name("property")
    return data[name.start_byte:name.end_byte].decode("utf-8", errors="replace") if name else ""


def enclosing_scope(root: Node, data: bytes, line: int) -> str:
    """Returns the names of the named functions and classes around a line, outermost first.

    The innermost node at the start of the line is found, and its ancestors
    are read upwards. A definition counts when it has a name; a binding
    counts when its value is a function. Anonymous functions are skipped,
    so all code in one named function shares one scope.

    Args:
        root: The root node of a parsed tree.
        data: The bytes that were parsed.
        line: A 0-based line number; lines past the end are clipped to the last line.

    Returns:
        The names joined by "/", for example "A/f"; "" at module level.
    """
    line = min(line, root.end_point[0])
    node = root.descendant_for_point_range((line, 0), (line, 0))
    names = []
    while node is not None:
        if node.type in SCOPE_TYPES:
            name = _name(node, data)
        elif node.type in BINDING_TYPES:
            value = node.child_by_field_name("value")
            name = _name(node, data) if value is not None and value.type in FUNCTION_VALUES else ""
        else:
            name = ""
        if name:
            names.append(name)
        node = node.parent
    return "/".join(reversed(names))

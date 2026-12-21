"""Tests for nep_data.locations: units of a state, the units a step touches, and the location-switch rule."""
import pandas as pd

from nep_data.locations import (ERROR_LINE, changed_lines, location_status, location_switches, substantive,
                                touched_units, unit_lines)

PY = ("import os\n"            # 0
      "\n"                     # 1
      "X = 1\n"                # 2
      "\n"                     # 3
      "@dec\n"                 # 4
      "def load(path):\n"      # 5
      "    return path\n"      # 6
      "\n"                     # 7
      "class Store:\n"         # 8
      "    size = 1\n"         # 9
      "    def save(self):\n"  # 10
      "        pass\n"         # 11
      "\n"                     # 12
      "print(load('a'))\n")    # 13

JS = ("import x from 'y';\n"   # 0
      "const h = () => 1;\n"   # 1
      "class A {\n"            # 2
      "  m() {\n"              # 3
      "    return 1;\n"        # 4
      "  }\n"                  # 5
      "}\n"                    # 6
      "app.get('/', h);\n")    # 7


def test_python_units_at_both_levels():
    units = unit_lines(PY, "python")
    assert units["top"] == ["block:start", None, "block:start", None, "def:load", "def:load", "def:load", None,
                            "class:Store", "class:Store", "class:Store", "class:Store", None,
                            "block:after:class:Store"]
    # At member level, the method is its own unit; the class keeps its header and fields.
    assert units["member"][8:12] == ["class:Store", "class:Store", "def:Store.save", "def:Store.save"]


def test_javascript_units_include_arrow_functions_and_methods():
    units = unit_lines(JS, "js_ts")
    assert units["top"] == ["block:start", "def:h"] + ["class:A"] * 5 + ["block:after:class:A"]
    assert units["member"][2:7] == ["class:A", "def:A.m", "def:A.m", "def:A.m", "class:A"]


def test_unknown_family_has_no_units():
    assert unit_lines("anything at all\n", "unknown") is None


def test_same_name_twice_gets_a_number():
    units = unit_lines("def f():\n    pass\ndef f():\n    pass\n", "python")
    assert units["top"] == ["def:f", "def:f", "def:f#2", "def:f#2"]


def test_lines_added_above_a_function_do_not_change_its_unit():
    old = "def f():\n    return 1\n\ndef g():\n    return 2\n"
    new = "import os\n\ndef f():\n    return 1\n\ndef g():\n    return 3\n"
    touched, in_error, outside = touched_units(changed_lines(old, new), unit_lines(old, "python")["top"],
                                               unit_lines(new, "python")["top"])
    assert touched == {"block:start", "def:g"}
    assert (in_error, outside) == (0, 0)


def test_a_half_typed_top_level_header_has_no_reliable_unit():
    old = "def f():\n    return 1\n"
    new = old + "def broken(\n"
    new_units = unit_lines(new, "python")["top"]
    assert new_units[-1] == ERROR_LINE
    touched, in_error, outside = touched_units(changed_lines(old, new), unit_lines(old, "python")["top"], new_units)
    assert touched == frozenset() and (in_error, outside) == (1, 0)
    assert location_status(touched, in_error + outside) == "unreliable"


def test_blank_changed_lines_are_ignored():
    old = "def f():\n    return 1\n"
    new = "def f():\n    return 1\n\n\n"
    assert changed_lines(old, new) == ([], [])


def test_location_status():
    assert location_status(None, 0) == "no_units"
    assert location_status(frozenset({"def:f"}), 0) == "mapped"
    assert location_status(frozenset({"def:f"}), 2) == "unreliable"
    assert location_status(frozenset(), 0) == "unreliable"


def test_substantive_excludes_whitespace_and_flip_only_steps():
    steps = pd.DataFrame({"changed": [True, False, True, True], "whitespace_only": [False, False, True, False],
                          "redaction_class": ["no tag in changed lines", "no change", "no tag in changed lines",
                                              "flip only"]})
    assert substantive(steps).tolist() == [True, False, False, False]


def test_location_switch_rule():
    a, b, c, d = (frozenset({k}) for k in "abcd")
    rows = [  # (substantive, status, touched)
        (True, "mapped", a),            # first substantive step: no reference
        (True, "mapped", a | b),        # overlaps {a}
        (False, "mapped", frozenset()),  # not substantive: keeps the reference {a, b}
        (True, "mapped", b),            # overlaps {a, b}
        (True, "mapped", c),            # disjoint from {b}
        (True, "unreliable", c),        # no reliable units
        (True, "mapped", c),            # the reference was lost
        (True, "mapped", d),            # disjoint from {c}
    ]
    steps = pd.DataFrame(rows, columns=["substantive", "status", "touched"])
    assert location_switches(steps) == ["unclear", "no", "excluded", "no", "yes", "unclear", "unclear", "yes"]

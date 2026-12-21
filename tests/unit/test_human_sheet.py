"""Tests for nep_traj_analysis.human.sheet: the form fields, the window view, the rules text and the page."""
import json
import re

import pandas as pd
import pytest

from nep_eval.diffs import unified_diff_text
from nep_traj_analysis.human.sheet import (changed_lines, form_fields, labelling_rules, make_sheet_id, markdown_html,
                                           render_sheet, window_inputs, window_view)
from nep_traj_analysis.prompts import load_prompt
from nep_traj_analysis.windows.render import StepView, render_window

DEV = StepView("developer step", 0, "no tag in changed lines")
AI = StepView("AI insertion seen", 0, "no tag in changed lines")
FIELDS = [{"name": "intent_change", "options": ["yes", "no", "unclear"]}]


def page_data(page: str) -> dict:
    payload = re.search(r'<script type="application/json" id="sheet-data">(.*?)</script>', page, re.S).group(1)
    assert "<script" not in payload
    return json.loads(payload)


def test_form_fields_are_the_enum_fields_of_the_step_schema() -> None:
    assert form_fields(load_prompt("trajectory_v3").schema) == [
        {"name": "edit_kind", "options": ["substantive", "presentation_only", "anonymization_only", "no_text_change",
                                          "unclear"]},
        {"name": "file_identity", "options": ["same_file", "different_file", "unclear"]},
        {"name": "intent_change", "options": ["yes", "no", "unclear"]},
        {"name": "confidence", "options": ["high", "medium", "low", "unknown"]}]
    # trajectory_v2: its free-text rationale and its tag array are left out.
    assert [f["name"] for f in form_fields(load_prompt("trajectory_v2").schema)] == \
        ["file_identity", "boundary", "confidence"]


def test_window_inputs_take_the_states_and_the_step_views() -> None:
    texts = pd.Series({4: "a\n", 5: "b\n", 6: "c\n", 7: "d\n"})
    steps = pd.DataFrame({"t": [2, 1], "step_label": ["AI insertion seen", "developer step"], "flip_pairs": [0, 0],
                          "redaction_class": ["no tag in changed lines"] * 2})
    states, views = window_inputs(texts, 5, 7, steps)
    assert states == ["b\n", "c\n", "d\n"] and views == [DEV, AI]


def test_changed_lines_are_the_diff_lines() -> None:
    before, after = "a\nb\nc\nd\n", "a\nB\nc\nd\ne\n"
    removed, added = changed_lines(before, after)
    assert (removed, added) == ([1], [1, 4])
    body = unified_diff_text(before, after).splitlines()[2:]
    assert len(removed) == sum(line.startswith("-") for line in body)
    assert len(added) == sum(line.startswith("+") for line in body)


def test_window_view_holds_the_prompt_parts_and_only_the_needed_states() -> None:
    texts = ["x = 1\n", "x = 1\ny = 2\n", "x = 1\ny = 2\n", "x = 3\ny = 2\n"]
    views = [DEV, AI, DEV]
    view = window_view(texts, views, targets=[3, 1], family="python")
    prompt = render_window(load_prompt("trajectory_v3"), texts, views)
    assert view["s0"] in prompt and view["n_steps"] == 3
    for step in view["steps"]:
        assert step["diff"] in prompt if step["diff"] else "(no textual change)" in prompt
        assert all(fact in prompt for fact in step["facts"])
    assert view["steps"][1]["facts"] and view["steps"][1]["diff"] == ""
    assert view["states"] == {"0": texts[0], "1": texts[1], "2": texts[2], "3": texts[3]}
    assert view["marks"] == {"1": {"removed": [], "added": [1]}, "3": {"removed": [0], "added": [0]}}
    assert set(window_view(texts, views, targets=[3], family="python")["states"]) == {"2", "3"}


def test_labelling_rules_drop_the_output_part() -> None:
    rules = labelling_rules(load_prompt("trajectory_v3").system)
    assert rules.startswith("# Task") and "# Labelling rules" in rules and "# Confidence" in rules
    assert "# Output" not in rules and "JSON object" not in rules


def test_markdown_html_nests_bullets_and_escapes() -> None:
    text = "# Head\n\nSome **bold** and `code` with <PRIVATE_PERSON>.\n\n- one\n  - inner\n- two\n"
    assert markdown_html(text) == (
        "<h2>Head</h2>\n<p>Some <strong>bold</strong> and <code>code</code> with &lt;PRIVATE_PERSON&gt;.</p>\n"
        "<ul><li>\none\n<ul><li>\ninner\n</li></ul>\n</li><li>\ntwo\n</li></ul>")


def test_markdown_html_converts_the_whole_rules_text() -> None:
    rules = labelling_rules(load_prompt("trajectory_v3").system)
    page = markdown_html(rules)
    assert page.count("<h2>") == sum(line.startswith("# ") for line in rules.splitlines())
    assert page.count("<ul>") == page.count("</ul>") and page.count("<li>") == page.count("</li>")
    assert "**" not in page and "`" not in page


def test_sheet_id_follows_the_items_the_prompt_and_the_assignment() -> None:
    key, assignment = "item_id,window_id\nH01,w0\n", "labeller,item_id\nL1,H01\n"
    a = make_sheet_id("b1", key, "sha1", assignment)
    assert a.startswith("b1-") and len(a) == len("b1-") + 8
    assert a == make_sheet_id("b1", key, "sha1", assignment)
    assert a != make_sheet_id("b1", "item_id,window_id\nH01,w1\n", "sha1", assignment)
    assert a != make_sheet_id("b1", key, "sha2", assignment)
    assert a != make_sheet_id("b1", key, "sha1", "labeller,item_id\nL2,H01\n")


ITEMS = [{"item_id": "H01", "window": "W01", "target": 1}, {"item_id": "H02", "window": "W02", "target": 1}]


def test_render_sheet_is_deterministic_and_keeps_hostile_text_inside_the_data() -> None:
    texts = ["</script><script>alert(1)</script>\n", "<!-- x <script>\n"]
    windows = {"W01": window_view(texts, [DEV], targets=[1], family="js_ts")}
    page = render_sheet("b1-00000000", "L1", FIELDS, windows, ITEMS[:1], "# Rules\n")
    assert page == render_sheet("b1-00000000", "L1", FIELDS, windows, ITEMS[:1], "# Rules\n")
    assert page.count("</script>") == 2  # the data element and the page script, nothing from the data
    data = page_data(page)
    assert data["sheet_id"] == "b1-00000000" and data["labeller"] == "L1"
    assert data["fields"] == FIELDS and data["items"] == ITEMS[:1]
    assert data["windows"]["W01"]["s0"] == texts[0]


def test_a_page_holds_only_the_windows_of_its_items() -> None:
    windows = {w: window_view([f"{w}\n", "b\n"], [DEV], targets=[1], family="python") for w in ("W01", "W02", "W03")}
    assert set(page_data(render_sheet("s", "L1", FIELDS, windows, ITEMS[1:], "# Rules\n"))["windows"]) == {"W02"}
    with pytest.raises(AssertionError, match="target of a window"):
        render_sheet("s", "L1", FIELDS, windows, [{"item_id": "H09", "window": "W09", "target": 1}], "# Rules\n")


def test_window_view_names_the_language_family() -> None:
    texts = ["a\n", "b\n"]
    assert window_view(texts, [DEV], targets=[1], family="python")["language"] == "Python"
    assert window_view(texts, [DEV], targets=[1], family="js_ts")["language"] == "JavaScript / TypeScript"
    assert window_view(texts, [DEV], targets=[1], family="unknown")["language"] == "unknown language"
    with pytest.raises(AssertionError, match="language family"):
        window_view(texts, [DEV], targets=[1], family="java")

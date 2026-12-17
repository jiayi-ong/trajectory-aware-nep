"""Builds a blind labelling sheet: one self-contained HTML page on which a person labels chosen steps of windows
(human labelling design, section 3).

The page follows from the prompt version; nothing in it is written for one version:
- **Input.** Each window is shown as the prompt shows it: S0 in full, then every step's facts lines and diff, built
  with the functions that render_window uses. The sheet notebook checks that these parts rebuild the saved prompt
  byte for byte.
- **One addition.** For each step to label, the page also shows the full file before and after it, with the changed
  lines marked. The prompt asks the model to rebuild intermediate states from S0 and the diffs; a person cannot do
  that by eye. The states follow from the same input, so they add no information.
- **Language.** Each window is tagged with its stream's language family (Python, JavaScript / TypeScript or
  unknown), so that a labeller knows which language they read before reading it. The family is the clean streams'
  vote over the stream's snapshots (decision D10), the same value that stratified the window draw. The prompt does not
  state it, but the model reads the same code, so the tag only names what the code already shows.
- **Rules.** The prompt's system text before its Output section, word for word.
- **Form.** One fixed choice per enum field of the prompt's step schema, with the schema's options, plus one checkbox:
  the written rules do not settle this step. There is no free text, so every answer can be read by a program.
- **Assignments (optional).** Each labeller code's item IDs. A labeller enters their code, and the page lists only
  their items. Item IDs reveal no label.

The page holds no label of any run, no strata and no window IDs: windows get neutral IDs (W01, ...) and items get
item IDs (H01, ...). The key that maps them back is written apart from the page.
"""
import difflib
import hashlib
import html
import json
import re
from pathlib import Path

import pandas as pd

from nep_eval.diffs import split_lines, unified_diff_text
from nep_traj_analysis.windows.render import StepView, step_facts

TEMPLATE = Path(__file__).with_name("sheet_template.html")
# The clean streams' language families (decision D10), as the page names them.
LANGUAGE_NAMES = {"python": "Python", "js_ts": "JavaScript / TypeScript", "unknown": "unknown language"}
JSON_SENTENCE = 'Reply with a single JSON object that has the fields listed under "Output", and nothing else.\n'


def form_fields(schema: dict) -> list[dict]:
    """The form's fields: every string property with an enum in the schema's step object, in schema order.

    Free-text properties (evidence, goals, uncertainty) and arrays (such as trajectory_v2's tags) are left out.

    Args:
        schema: A window prompt's output schema, whose step object sits at properties.transitions.items.

    Returns:
        One {"name", "options"} dict per field.
    """
    step = schema["properties"]["transitions"]["items"]["properties"]
    return [{"name": name, "options": list(prop["enum"])} for name, prop in step.items()
            if prop.get("type") == "string" and "enum" in prop]


def window_inputs(texts_by_pos: pd.Series, first_pos: int, last_pos: int,
                  window_steps: pd.DataFrame) -> tuple[list[str], list[StepView]]:
    """The states and step views of one window, as stage prepare rendered them.

    Args:
        texts_by_pos: The texts of the window's stream, indexed by pos.
        first_pos: The pos of the window's S0.
        last_pos: The pos of its last state.
        window_steps: The window's rows of the run's steps.csv.

    Returns:
        The states S0 .. Sn, and the views of the steps T1 .. Tn.
    """
    texts = texts_by_pos.loc[first_pos: last_pos].tolist()
    views = [StepView(r["step_label"], int(r["flip_pairs"]), r["redaction_class"])
             for r in window_steps.sort_values("t").to_dict("records")]
    assert len(texts) == len(views) + 1, "a window has one more state than steps"
    return texts, views


def changed_lines(before: str, after: str) -> tuple[list[int], list[int]]:
    """The lines that a step removes from `before` and adds to `after`, as 0-based line numbers.

    The lines are matched with difflib's default matcher, the one behind unified_diff_text, so the marked lines are
    exactly the "-" and "+" lines of the step's diff.

    Args:
        before: The state before the step.
        after: The state after the step.

    Returns:
        The removed line numbers of `before`, and the added line numbers of `after`.
    """
    removed, added = [], []
    matcher = difflib.SequenceMatcher(None, split_lines(before), split_lines(after))
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op in ("replace", "delete"):
            removed.extend(range(i1, i2))
        if op in ("replace", "insert"):
            added.extend(range(j1, j2))
    return removed, added


def window_view(texts: list[str], views: list[StepView], targets: list[int], family: str) -> dict:
    """What the page holds for one window: the window as the prompt shows it, and the states around its targets.

    A window is stored once however many of its steps are items, and only the states its targets need are kept.

    Args:
        texts: The window's states S0 .. Sn, in order.
        views: The window's steps T1 .. Tn, in order.
        targets: The steps t to label (1 for T1).
        family: The window's language family, from the run's windows.csv: a key of LANGUAGE_NAMES.

    Returns:
        A dict for the page. A step's diff is "" when the two states are identical. "states" and "marks" are keyed by
        the state number and the step number, as text. "language" is the family's name on the page.
    """
    assert targets and all(1 <= t <= len(views) for t in targets), "every target must be a step of the window"
    assert family in LANGUAGE_NAMES, f"unknown language family {family!r}; known: {sorted(LANGUAGE_NAMES)}"
    steps = [{"t": i, "facts": step_facts(i, view), "diff": unified_diff_text(a, b)}
             for i, (a, b, view) in enumerate(zip(texts, texts[1:], views), start=1)]
    marks = {}
    for t in sorted(targets):
        removed, added = changed_lines(texts[t - 1], texts[t])
        marks[str(t)] = {"removed": removed, "added": added}
    needed = sorted({i for t in targets for i in (t - 1, t)})
    return {"n_steps": len(views), "language": LANGUAGE_NAMES[family], "s0": texts[0], "steps": steps,
            "states": {str(i): texts[i] for i in needed}, "marks": marks}


def labelling_rules(system_text: str) -> str:
    """The part of a window system prompt that a person needs: every section before "# Output", without the sentence
    that asks for a JSON reply. The page's form takes the place of the Output section.

    Args:
        system_text: The system prompt, as PromptSpec.system holds it.

    Returns:
        The rules, in the prompt's Markdown.
    """
    head, found, _ = system_text.partition("\n# Output")
    assert found, "the system prompt has no Output section"
    assert head.count(JSON_SENTENCE) == 1, "the sentence that asks for JSON is missing or repeated"
    return head.replace(JSON_SENTENCE, "").strip() + "\n"


def _inline(text: str) -> str:
    """Escapes text for HTML, then turns `code` and **bold** into tags."""
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)


def markdown_html(text: str) -> str:
    """Converts the small Markdown subset that the prompts use into HTML.

    The subset: "#" headings (shifted down one level, below the page title), "-" bullets nested by two spaces,
    paragraphs separated by blank lines, **bold** and `code`. All text is escaped, so tags such as
    <PRIVATE_PERSON> show as written.

    Args:
        text: Markdown in that subset.

    Returns:
        An HTML fragment.
    """
    out: list[str] = []
    paragraph: list[str] = []
    open_lists = 0

    def flush_paragraph() -> None:
        if paragraph:
            out.append("<p>" + _inline(" ".join(paragraph)) + "</p>")
            paragraph.clear()

    def close_lists(depth: int) -> None:
        nonlocal open_lists
        while open_lists > depth:
            out.append("</li></ul>")
            open_lists -= 1

    for line in text.splitlines():
        bullet = re.match(r"^( *)- (.*)$", line)
        if line.startswith("#"):
            flush_paragraph()
            close_lists(0)
            level = len(line) - len(line.lstrip("#"))
            out.append(f"<h{level + 1}>{_inline(line[level:].strip())}</h{level + 1}>")
        elif bullet:
            flush_paragraph()
            depth = len(bullet.group(1)) // 2 + 1
            if depth > open_lists:
                while open_lists < depth:
                    out.append("<ul><li>")
                    open_lists += 1
            else:
                close_lists(depth)
                out.append("</li><li>")
            out.append(_inline(bullet.group(2)))
        elif not line.strip():
            flush_paragraph()
            close_lists(0)
        elif open_lists:
            out.append(_inline(" " + line.strip()))  # a bullet that runs on over several lines
        else:
            paragraph.append(line.strip())
    flush_paragraph()
    close_lists(0)
    return "\n".join(out)


def make_sheet_id(sheet_name: str, key_csv: str, prompt_sha: str, assignment_csv: str | None) -> str:
    """Names one build of a sheet: the sheet name and a hash of its items, its prompt and its assignment.

    The page stores labels and names its exports after the sheet_id, and the review reads only exports with the
    same sheet_id. Any change to the items, the prompt or the assignment gives a new sheet_id, so labels made under
    one assignment are never read as answers to another. The hash does not reveal the windows.

    Args:
        sheet_name: The config's sheet_name.
        key_csv: The text of key/items.csv.
        prompt_sha: The hash of the runs' prompt.
        assignment_csv: The text of key/assignment.csv, or None for a sheet without an assignment. None hashes as
            before assignments existed, so the sheet_id of such a sheet does not change.
    """
    text = key_csv + "\0" + prompt_sha
    if assignment_csv is not None:
        text += "\0" + assignment_csv
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"{sheet_name}-{digest[:8]}"


def render_sheet(sheet_id: str, fields: list[dict], windows: dict[str, dict], items: list[dict],
                 rules_markdown: str, assignments: dict[str, list[str]] | None) -> str:
    """Fills the page template. The page holds no timestamp, so the same input gives the same bytes.

    Args:
        sheet_id: From make_sheet_id.
        fields: From form_fields.
        windows: window_view dicts, by neutral window ID (W01, ...).
        items: {"item_id", "window", "target"} dicts, in the order the page lists them.
        rules_markdown: The rules from labelling_rules.
        assignments: Each labeller code's item IDs (assign.items_by_labeller), or None. With assignments, the page
            shows a labeller only the items of the code they enter. Without, it shows every item to everyone.

    Returns:
        The complete HTML page.
    """
    assert all(item["window"] in windows and str(item["target"]) in windows[item["window"]]["marks"]
               for item in items), "every item must point to a target of a window"
    if assignments is not None:
        known = {item["item_id"] for item in items}
        assert all(set(ids) <= known for ids in assignments.values()), "every assigned item must be on the sheet"
    data = {"sheet_id": sheet_id, "fields": fields, "windows": windows, "items": items,
            "rules_html": markdown_html(rules_markdown), "assignments": assignments}
    # "<" is written as <, so no text in the data can close or alter the script element that holds it.
    payload = json.dumps(data, ensure_ascii=True).replace("<", "\\u003c")
    template = TEMPLATE.read_text(encoding="utf-8")
    assert template.count("__SHEET_DATA__") == 1, "the template must hold exactly one data placeholder"
    return template.replace("__SHEET_DATA__", payload)

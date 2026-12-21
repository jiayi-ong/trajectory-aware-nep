# 05 · Syntax and mid-edit states: findings

Date: 2026-12-14. Notebook: [`notebooks/05_syntax_and_mid_edit.ipynb`](../notebooks/05_syntax_and_mid_edit.ipynb).
Tables: `results/05_syntax_and_mid_edit_*.csv`. Code: `src/nep_data/syntax.py`, tested in
`tests/unit/data_engineering/test_data_syntax.py`. Rule: [`protocol.md`](../protocol.md) DR-05.

## 1. Question

How often is a recorded state not valid code? How often does a step leave a syntax error near what it changed
(`mid_edit`)?
- Do tree-sitter and Python's own parser agree?
- How does `mid_edit` vary by family, file size, edit size and step type?
- How much of it is typing in progress, and how much is a file that never parses?

**Why it matters.** Half-typed code is part of what the evaluation must describe. It may make the next state
harder, or easier, to predict, so it is an attribute and a detector feature. It is never a filter
([`docs/data-engineering.md`](../../../../docs/data-engineering.md) §7).

## 2. Data read

- **Distinct states and steps** of notebook 04: 40,541 and 37,277.
- **Member-level step locations** of notebook 02, used for comparison.
- **Parsing.**
  - tree-sitter parses each state in its stream's family, after redaction tags are replaced by identifiers of the
    same length.
  - For JS/TS, the grammar is chosen per state.
  - Python states are also checked with `ast.parse`.
- **Setting:** `MID_EDIT_WINDOW_LINES` = 2.

## 3. Observations

**A third of states have a syntax error, usually a small one:**

| Family | Grammar | States | With an error | Median broken share, when broken |
|---|---|---:|---:|---:|
| js_ts | javascript | 6,775 | 33.4 % | 2.8 % |
| js_ts | typescript | 3,569 | 35.5 % | 2.4 % |
| python | python | 30,114 | 33.2 % | 0.9 % |

**tree-sitter's errors are a subset of `ast`'s.**
- `ast` rejects 10,009 of the 10,010 Python states that tree-sitter calls broken.
- It also rejects 2,644 states that tree-sitter accepts.
- In all, `ast` fails on 42 % of Python states.

**26.0 % of steps are `mid_edit`. The rate rises with file size and edit size:**

| Group | Steps | mid_edit | error elsewhere |
|---|---:|---:|---:|
| js_ts, < 10k chars | 8,040 | 24.1 % | 4.3 % |
| js_ts, ≥ 10k chars | 1,425 | 49.1 % | 2.8 % |
| python, < 10k chars | 22,980 | 23.6 % | 6.2 % |
| python, ≥ 10k chars | 4,776 | 33.9 % | 8.2 % |
| target of 1 line | 979 | 17.5 % | 9.6 % |
| target of > 100 lines | 2,740 | 40.1 % | 2.1 % |
| AI insertion seen | 2,189 | 43.5 % | 8.3 % |
| developer step | 34,353 | 24.9 % | 5.7 % |

**About half of `mid_edit` is persistent breakage.** Of the 9,685 `mid_edit` steps:
- 4,484 (46 %) start from a state that parses: fresh breaks.
- 5,201 (54 %) start from a state that was already broken.

The rate also depends on how often the stream is broken:

| Stream's share of broken states | Streams | Steps | mid_edit |
|---|---:|---:|---:|
| 0 | 728 | 2,113 | 0 % |
| above 0, below 0.5 | 1,415 | 27,628 | 21.2 % |
| 0.5 to below 0.9 | 675 | 5,135 | 49.5 % |
| 0.9 and above | 369 | 2,345 | 55.1 % |

**`mid_edit` overlaps notebook 02's unreliable locations, but differs from them.**
- 68 % of unreliable steps are `mid_edit` (2,590 of 3,789).
- 22 % of mapped steps are `mid_edit` too (6,933 of 32,089).

## 4. Interpretation

1. **Broken states are common and mostly local.** A third of states have an error, but the error usually covers
   1–3 % of the file. This is consistent with typing in progress, and with occasional constructs the grammar does
   not cover. Confidence high for the counts; the mechanism is a reading.
2. **`mid_edit` mixes two things.**
   - **Fresh breaks:** a step that leaves half-typed code.
   - **Persistent breakage:** edits near a region that never parses, such as code in a language variant the
     grammar does not handle.
   They are roughly equal in size. Confidence medium:
   - the source-parses split is exact;
   - the reading of nearly always broken streams as grammar gaps is a hypothesis. It is not checked against
     the files' real dialects.
3. **Large files and AI insertions leave errors more often.** Both are plausible:
   - a large edit is more likely to be unfinished at capture time;
   - an AI insertion often completes code mid-line.
   These are observed associations, not causes.

## 5. Implications

1. **Keep `mid_edit` as declared, a feature and an attribute.** Changing it now would change a pre-registered rule.
2. **Add the source-parses split when stratifying by `mid_edit`.** "Fresh break" (`source_parses` and not
   `target_parses`) is the cleaner measure of typing in progress. A later protocol version could use it as the
   attribute.
3. **Expect `mid_edit` to carry stream-level information.** In nearly always broken streams it is mostly a property
   of the file. A detector that uses it partly learns which files those are.

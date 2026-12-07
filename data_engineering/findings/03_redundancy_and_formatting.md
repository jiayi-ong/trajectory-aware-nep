# 03 · Redundancy and formatting: findings

Date: 2026-12-07. Notebook: [`notebooks/03_redundancy_and_formatting.ipynb`](../notebooks/03_redundancy_and_formatting.ipynb). Tables: `results/03_redundancy_and_formatting_*.csv`.

Numbers without a mark come from the notebook. **[P]** marks a published DECODE statistic from [`eda/findings/decode_prior_knowledge.md`](../../eda/findings/decode_prior_knowledge.md). **run_0002** refers to [`llm-trajectory-analysis/findings/run_0002.md`](../../llm-trajectory-analysis/findings/run_0002.md). Audit verdicts were recorded by **an AI assistant, not a human**.

## 1. Question

Inside a stream, which snapshots repeat the previous one exactly, and which differ from it only in how the code looks? Which formatting rule matches the LLM's `formatting_only` tag, per language family, and is that rule right when it disagrees? And how can such snapshots be merged into **states** without erasing a developer's reversal (run_0002 §5.3, steps 3–4)?

## 2. Data read

- Notebook 01: 37,740 snapshots in 3,546 streams and 5,776 sessions, with the group map and the exploration subset (200 train streams).
- Notebook 02: `parse_flags.parquet` (stream language family and the grammar used to parse each snapshot).
- The LLM labels of `run_0001` and `run_0002`, pooled: 549 transitions in 79 groups. 537 have different texts; 2 groups were labelled by both runs, and both labels are kept.
- Config: `data_engineering/configs/notebooks.yaml`, section `formatting` (`collapse_rule: fmt_tokens`, `audit_diff_lines: 30`); `audit_seed` 20261209, `bootstrap_seed` 20261210 (2,000 stream resamples).
- Software: tree-sitter 0.27 with the Python 0.25, JavaScript 0.25 and TypeScript 0.23 grammars; rapidfuzz 3.14 for the near-return margin.
- **Splits.** Nothing is fitted. All rules are fixed and act within one stream. The rule chosen for collapsing (`fmt_tokens`) was fixed from train + validation labels and from the audit of train + validation cases. The 6 test streams were scored once and printed beside the others.

## 3. Observations

**Exact repeats** (stream transitions, by gap to the previous snapshot)

| Gap | Transitions | Exact repeats | Share |
|---|---:|---:|---:|
| tie (0 s) | 1,366 | 1,264 | 92.5 % |
| 1–9 s | 608 | 27 | 4.4 % |
| ≥ 10 s | 32,220 | 63 | 0.2 % |

- 1,354 of 34,194 transitions (4.0 %) are exact repeats. None crosses a session cut.
- 55 transitions in 34 streams return exactly to an earlier text (A → … → B → A). run_0002 found none inside groups (§3.5).

**Three formatting rules** (`nep_data.formatting`)
- `fmt_layout`: line endings to LF, trailing whitespace removed, blank-line runs collapsed, indentation kept for Python and removed for JS/TS (run_0002's specification).
- `fmt_tokens`: the syntax tree read in pre-order (internal node types and depths) and its tokens. Whole string literals are single tokens. Any text between tokens inside error regions is kept. Trailing spaces in comments and line-ending bytes count as formatting. Comments count as content.
- `fmt_tokens_no_comments`: the same without comment tokens.
- Coverage check: on all 4,202 subset snapshots, no non-whitespace character falls outside the tokens. 45 snapshots have text inside error regions that belongs to no leaf; it is kept as tokens.
- Cost for all snapshots: 97–366 s across development runs (the final one-walk version 179 s, predicted 175 s). The subset's prediction was off by a factor between 0.4 and 1.9 because the laptop's load varied. The near-return margins took 13–17 s.

**How often** (32,840 stream transitions whose texts differ)

| Family | `fmt_layout` | `fmt_tokens` | `fmt_tokens_no_comments` |
|---|---:|---:|---:|
| Python (24,582) | 1.31 % | 2.51 % | 4.47 % |
| JS/TS (8,258) | 1.61 % | 3.48 % | 4.86 % |

- Of all 34,194 transitions: 31,341 change content (91.7 %), 1,354 are identical (4.0 %), 905 change only whitespace or layout (2.6 %) and 594 change only comments (1.7 %).
- Of 454 transitions equal under `fmt_layout`, 446 are equal under `fmt_tokens`. The other 8 change whitespace inside string literals (6 Python, 2 JS template strings).
- `fmt_layout` misses 459 transitions that `fmt_tokens` calls formatting-only, because it keeps single blank lines and line breaks.

**Agreement with the LLM's `formatting_only`** (train + validation: 481 changed transitions, 71 streams, 35 tagged)

| Rule | Says formatting | Precision | Recall | κ [95 % CI, stream bootstrap] |
|---|---:|---:|---:|---|
| `fmt_layout` | 7 | 1.00 | 0.20 | 0.32 [0.12, 0.51] |
| `fmt_tokens` | 21 | 1.00 | 0.60 | 0.74 [0.58, 0.86] |
| `fmt_tokens_no_comments` | 30 | 1.00 | 0.86 | 0.92 [0.82, 0.98] |

- The LLM's labels are consistent with the texts: all 12 identical pairs are `no_change`, and no changed pair is.
- In JS/TS the two token rules coincide (κ 0.86 [0.65, 1.00]), and `fmt_layout` finds none of the 13 tags. In Python, ignoring comments lifts recall from 0.50 to 0.91 (κ 0.65 → 0.95).
- Test (6 streams, 56 changed transitions, 3 tags): `fmt_tokens` finds 0 of the 3, `fmt_tokens_no_comments` 1. The sample is too small to judge.

**Audit of the 28 disputed train + validation transitions** (read by an AI assistant; rule and tag answers hidden)

| Verdict | Cases | `fmt_layout` says formatting | `fmt_tokens` | `fmt_tokens_no_comments` | LLM |
|---|---:|---:|---:|---:|---:|
| whitespace or layout | 14 | 0 | 14 | 14 | 14 |
| comments only | 10 | 0 | 0 | 9 | 10 |
| content | 4 | 0 | 0 | 0 | 4 |
| **right** | | 14 / 28 | **28 / 28** | 27 / 28 | 14 / 28 |

- `fmt_tokens_no_comments` misses one comment change: a JSX comment `{/* … */}`, whose braces stay behind as tokens.
- The 4 content cases the LLM calls formatting are an added semicolon, a trailing comma (both behaviour-preserving in JavaScript), a changed import block and deleted code lines.

**Three faults found and fixed during the notebook.** Each fix changed `nep_data.formatting` and has a unit test.
- *Strings.* tree-sitter-python keeps a string's text outside any leaf when the string contains an escape sequence. The leaf-only first version therefore lost text in 847 of 4,202 subset snapshots and called 75 string edits formatting-only or comment-only. One of them was wrong in the first audit; that case is no longer disputed. The other verdicts were carried over unchanged, matched by their diff text.
- *Comments and line endings.* Comment tokens include trailing spaces. 12 trailing-space edits on comment lines had counted as comment changes.
- *Tree structure.* Comparing tokens and depths alone cannot tell `return x` from `return` followed by `x` on the next line. Adding the tree structure changed none of the counts: the fix closes a gap that does not occur in DECODE.

**States** (inside sessions; a formatting run is kept split at the exact level if any of its snapshots has a positive near-return margin)

| Level | Python | JS/TS | All | Change |
|---|---:|---:|---:|---:|
| snapshots | 28,151 | 9,589 | 37,740 | |
| exact states | 27,197 | 9,189 | 36,386 | −3.6 % |
| formatting states (`fmt_tokens`) | 26,635 | 8,958 | 35,593 | −5.7 % |

- 896 snapshots are formatting-only relative to their predecessor. 753 have a computable margin, and 64 have a positive one: they are closer to an earlier snapshot of the session than to the previous one. Their 50 formatting runs (161 snapshots) stay split.
- Merged ties: 1,278 of 1,366 (1,264 exact, 14 formatting). The 88 others change content in an order that is not observed (notebook 01 orders ties by edit ID).
- Off-protocol 1–9 s gaps: 98 of 608 are merged; 510 stay as content changes.
- Sessions with at least two units: Python 2,876 → 2,842, JS/TS 1,030 → 1,009; 55 sessions become a single state. Median session length stays at 4 units; mean 9.2 → 8.6, 99th percentile 73 → 64, maximum 385 → 310.

## 4. Interpretation

1. **Exact repeats are a capture artefact, concentrated at ties.** Confidence: high. A 0 s gap is a repeated record in 92.5 % of cases; at 10 s or more, repeats are almost absent.
2. **Formatting-only changes are rare; how rare depends on whether comments count.** Confidence: high. 2.6 % of transitions are whitespace or layout only, and 1.7 % more are comment only. run_0002's 3–7 % (§4.6) is consistent with this once comments are included.
3. **`fmt_layout` is not worth keeping.** Confidence: high. Almost everything it catches, `fmt_tokens` also catches. It misses single blank lines and line wrapping, and it is right on only 14 of the 28 disputed cases.
4. **`fmt_tokens` is right on its own definition; its gap from the LLM is a gap in definitions.** Confidence: medium-high (28 cases, one reader who also wrote the rules). The LLM's `formatting_only` behaves like "the program does the same thing": it includes comments and behaviour-preserving punctuation. It also makes two plain errors, a changed import block and deleted code lines.
5. **Collapsing keeps the trajectories' shape and removes trivial targets.** Confidence: high. 5.7 % of snapshots merge, but almost no session disappears. The merged targets are exact repeats and pure whitespace changes, which a "no change" or formatter baseline would predict for free.
6. **Reversals are kept.** Confidence: high for content reversals: merging joins only consecutive snapshots with the same content. Confidence medium for formatting reversals: the near-return margin is a similarity heuristic (run_0002 §3.5), and it flags 64 cases.

## 5. Implications for data engineering

- **Use `collapse_map.parquet`** (`outputs/data_engineering/03_redundancy_and_formatting/`). It has one row per snapshot with `change_kind`, the three `*_equal` flags, `state_exact`, `state_format` (`fmt_tokens`, near-return runs split) and `format_reversal`. Both state levels nest inside sessions; this is asserted.
- **Drop `fmt_layout`** (my call), as run_0002 proposed for `fmt_intraline`.
- **Formatting states use `fmt_tokens`: comments are content** (my call). A model predicting the next state must predict comment text. This choice also loses nothing, because `fmt_tokens_no_comments_equal` stays in the map.
- **No `fmt_layout` fallback for broken code.** Notebook 02 suggested one. It is not needed: the token rule covers every non-whitespace character of broken files, and a whitespace edit that changes error recovery changes the tree, so it counts as content (the safe direction).
- **Notebook 04** should compute boundary features on states. It must choose which snapshot represents a merged state (first or last) and keep the 88 content-changing ties in mind.
- **Notebook 05** still owns the 510 off-protocol 1–9 s content changes (run_0002 §5.3, step 3).
- **Open decisions for the researcher**
  - Should comment-only changes also collapse? That is 594 more transitions (1.7 %). The LLM's labels say yes; the prediction task suggests no.
  - Should behaviour-preserving punctuation (semicolons, trailing commas) count as formatting? It would need a language-aware rule beyond tokens. Only 2 such cases appear among the 28 disputed ones.

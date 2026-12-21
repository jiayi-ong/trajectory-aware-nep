# 02 · Parsing, language family and mid-edit states: findings

Date: 2026-12-07. Notebook: [`notebooks/02_parsing_and_mid_edit_states.ipynb`](../notebooks/02_parsing_and_mid_edit_states.ipynb). Tables: `results/02_parsing_and_mid_edit_states_*.csv`.

Numbers without a mark come from the notebook. **[P]** marks a published DECODE statistic from [`eda/findings/decode_prior_knowledge.md`](../../../../eda/findings/decode_prior_knowledge.md). **run_0002** refers to [`llm-trajectory-analysis/findings/run_0002.md`](../../../../llm-trajectory-analysis/findings/run_0002.md). Audit verdicts come from one reading, with no second rater.

## 1. Question

For every snapshot: which language family is it, is its syntax broken, and if so, is the break at the place just edited (a pause mid-edit) or somewhere else (old breakage or a capture fault)? Is the error-tolerant parser tree-sitter worth adding as a dependency (run_0002 §5.9, decision 2)? And do the LLM's `suspected_truncation` flags point at real capture faults (run_0002 §5.3, step 6)?

## 2. Data read

- Notebook 01's interim tables: 37,740 snapshots in 3,546 streams, the group map, the exploration subset (200 train streams).
- The labels of LLM runs `run_0001` and `run_0002`: 549 labelled transitions in 79 groups (10 transitions in 2 groups are labelled by both runs; both labels are kept), and the group-level quality flags.
- Config: `data_engineering/configs/notebooks.yaml`, section `parsing`; `audit_seed` 20261209, `bootstrap_seed` 20261210 (2,000 stream resamples).
- Parsers: tree-sitter 0.27 with the Python 0.25, JavaScript 0.25 and TypeScript 0.23 grammars; Python 3.11 `ast`.
- **Splits.** Nothing is fitted. Language rules, the mid-edit window (2 lines, fixed before looking at labels) and the cut-tail rule are fixed rules applied to all splits. Two design changes were made after looking at train + validation data: adding `ast` for Python (prompted by the train subset, checked on train + validation labels) and the language tie-break (prompted by the train-only audit). The first run had already printed test agreement for the tree-sitter-only flag, so the test rows are not an untouched hold-out for the `ast` choice.

## 3. Observations

**Cost**
- Three grammars on all 229 M characters: 210–410 s across runs on the same laptop, against a subset-based prediction of 230–270 s (actual/predicted 0.8–1.7, depending on the machine's other load); `ast` on Python snapshots 24–38 s; line diffs 13–30 s. Peak working set under 2.8 GB.

**Language family** (a snapshot takes the family whose grammar leaves the smaller error-byte share; a stream takes the majority of its snapshots)

| | Snapshots | Streams | Share of raw rows | Published [P §1] |
|---|---:|---:|---:|---:|
| Python | 28,151 | 2,615 | 74.8 % | 75.3 % |
| JS/TS | 9,589 | 931 | 25.2 % | 24.7 % |

- 622 snapshots tie (median error-byte share 1.0 for both families: the whole file is one ERROR node). Against the untied snapshots of the same stream, "Python on a tie" is right 15.8 % of the time; the count of nested error nodes is right 88.9 % (40 stay tied).
- 762 snapshots are overruled by their stream's majority; their median error-byte share is 0.314 (0.0 for the rest).
- JavaScript vs TypeScript: a stream is TypeScript if most of its snapshots use TypeScript-only syntax → 37.0 % of JS/TS rows (published 39.6 %); "any snapshot" → 64.9 %.
- Audit (50 train streams, detection hidden): random draw 25 / 25 agree. Closest calls (all exact ties): 7 / 25 agreed before the tie-break fix, 22 / 25 after (2 unreadable, 1 wrong).

**Broken code**
- tree-sitter errors: 32.0 % of JS/TS and 32.3 % of Python snapshots. `ast` rejects 40.8 % of Python snapshots (41.7 % on the weighted subset, matching run_0002's ≈ 41 % of rows). Redaction tags alone break 194 snapshots.
- The parsers disagree in one direction: on the Python subset, 1 snapshot is flagged only by tree-sitter and 280 only by `ast`. Over all Python, 2,379 are rejected only by `ast`, mostly for indentation ("expected an indented block after …" 945, "unexpected indent" 406, "unindent does not match" 156).

**Where the error is**
- 61.3 % of edits change two or more line blocks (median 2, p90 7); a first-to-last span would be 62 lines wide at p75. Errors are located per block, ± 2 lines.
- Among snapshots with a changed line: Python 32.7 % mid-edit, 7.9 % broken only elsewhere, 59.4 % not broken; JS/TS 27.9 %, 3.6 %, 68.4 %.

**Agreement with the LLM's `incomplete_edit`** (train + validation: 491 transitions, 71 streams, 245 tagged)

| Flag | Precision | Recall | κ [95 % stream-bootstrap CI] |
|---|---:|---:|---|
| tree-sitter + `ast`, at the edit (the mid-edit flag) | 0.82 | 0.55 | 0.43 [0.32, 0.54] |
| tree-sitter + `ast`, anywhere | 0.77 | 0.61 | 0.43 [0.33, 0.52] |
| tree-sitter, at the edit | 0.81 | 0.46 | 0.35 [0.25, 0.46] |
| lexical, at the edit | 0.87 | 0.14 | 0.12 [0.08, 0.17] |
| lexical, anywhere | 0.67 | 0.22 | 0.11 [0.04, 0.19] |

- Python: κ 0.50 [0.40, 0.60], precision 0.93. JS/TS: κ 0.33 [0.13, 0.54], precision 0.71.
- 96 of the 245 tagged transitions (39 %) end in a snapshot with no syntax error at all.
- Test (6 streams, 58 transitions): κ 0.23 [0.01, 0.65].
- Mid-edit share by pause: Python 0.39–0.41 below 10 s, 0.31–0.33 from 10 s to 1 h, 0.41 above 6 h; JS/TS 0.25–0.31 throughout. Changed blocks per edit grow with the gap (median 1 → 7).

**Capture faults**
- Cut tails (the diff ends with a block that removes ≥ 5 end lines, and the next snapshot restores ≥ 90 % of them): **510 snapshots, 1.6 % of inner snapshots, in 220 streams (6.2 %)**; 410 / 60 / 40 in train / validation / test. Median 44 lines removed (p90 171); 74 % end in the middle of a removed line; 69 % also carry the mid-edit flag; median gaps 136 s before and 144 s after.
- A stricter first version (head of the file unchanged) found only 9.
- LLM flag: 2 of 57 flagged labelled groups contain a cut tail, 0 of 22 unflagged. Errors away from the edit: 0.51 flagged vs 0.55 unflagged.
- Hand check of 15 flagged train groups: 6 rationales concern only the outcome text (not checked), 6 the file, 3 both. Of the 9 with a file part: 0 cut-off captures, 0 garbled or fused lines, 4 ordinary unfinished or broken code, 5 nothing visible. In 2 cases the "missing tail" is a rewrite that the group's skipped snapshots hide.

## 4. Interpretation

1. **Language detection by tree-sitter works at the stream level.** Confidence: high for Python vs JS/TS (published mix within 0.5 points, 25 / 25 random audit streams). Snapshot-level detection fails on broken states; the stream majority repairs that.
2. **JavaScript and TypeScript stay merged.** Confidence: high. The majority rule is close to the published split, but plain JavaScript in a TypeScript file is invisible to any parser.
3. **A third of the states are syntactically unfinished at the edit, and this is a property of the data, not noise.** Confidence: high for the rate. Errors sit next to the change far more often than away from it, consistent with the capture rule saving pauses mid-statement (run_0002 §4.3).
4. **The mid-edit flag and the LLM's `incomplete_edit` measure different things.** Confidence: medium-high. When the flag fires, the LLM mostly agrees (0.82; 0.93 for Python); the LLM also calls 39 % of its tagged states unfinished although they parse. The flag is narrower and reproducible; the LLM tag includes semantic incompleteness.
5. **Pause length does not identify unfinished states.** Confidence: high. The share barely moves with the gap, and its rise at long gaps is partly a count-of-blocks effect.
6. **Cut tails are probably capture faults, and they are rare but not negligible.** Confidence: medium for the count, low for the mechanism. Ending mid-line in 3 of 4 cases favours a fault over a deliberate deletion; an undo after deleting to the end of the file cannot be excluded.
7. **The LLM's `suspected_truncation` flag carries little information about the files.** Confidence: medium (15 groups, one reader). It mostly concerns the outcome text or ordinary unfinished code, and run_0002's summary of the rationales ("mostly garbled or fused lines") is not borne out.

## 5. Implications for data engineering

- **Adopt tree-sitter** (my call) as the `parsing` extra, with Python's `ast` added for Python files. `nep_data.parsing` needs it, so CI now installs `--extra parsing`.
- **Use `parse_flags.parquet`** (`outputs/data_engineering/02_parsing_and_mid_edit_states/`): one row per snapshot with `family`, error counts, `ast_error_line`, `n_blocks`, `mid_edit`, `error_elsewhere`, `cut_tail`.
- **Strata use the stream family** (Python, JS/TS).
- **`mid_edit` is an attribute, never a filter.** Report next-state metrics separately for mid-edit and settled anchors (the paper reports that models fail mostly on unfinished states [P §5]). Keep the LLM tag as a separate, semantic attribute.
- **Formatting rules (notebook 03) must handle broken code:** a third of states have syntax errors, so `fmt_tokens` should compare token streams that tree-sitter produces even from broken trees, and fall back to `fmt_layout` where errors differ.
- **Do not use the LLM's quality flags as filters.**
- **Open decisions for the researcher**
  - Whether cut-tail snapshots are excluded as prediction targets (and windows that contain them as inputs). Notebook 08 will count what each choice costs.
  - Whether JS/TS should get a stricter second check comparable to `ast` (for example, the TypeScript compiler), which would need Node. Without it, Python and JS/TS mid-edit rates are not measured equally strictly.
  - Whether the 2 audit cases that are valid in both languages, and the 40 snapshots still tied, need a rule; they are a negligible share of rows.

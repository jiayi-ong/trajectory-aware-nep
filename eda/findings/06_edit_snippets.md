# 06 · The edit snippets: findings

Date: 2026-12-11. Notebook: [`notebooks/06_edit_snippets.ipynb`](../notebooks/06_edit_snippets.ipynb). Tables:
`results/06_edit_snippets_*.csv`. Assumptions: `results/06_edit_snippets_assumptions.csv`.

**ES** is `edit_snippet` and **EF** is `edit_full_snippet`. Own value, holder and copy are defined as in
[04](04_outcome_fields.md) and [05](05_cross_group_outcomes.md). **[P §n]** marks a published figure from
[`decode_prior_knowledge.md`](decode_prior_knowledge.md). Lead 6 is in `run_0001.md` §5 (branch
`feat/llm-trajectory-analysis`).

## 1. Question

What are ES and EF? Can they be recomputed from the file texts? Does a row's snippet belong to its group?

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all rows, **all developers** (including DE 01's test
  split).
- Sections 2–4 use **unshared rows of groups with an own value** (25,960 rows with both snippets), because shared rows
  carry other groups' snippets (section 5).
- `GIT_SAMPLE_SIZE` = 300 rows, drawn with `SEED`, are re-diffed with `git diff --histogram`.

## 3. Observations

**Missing and blank snippets cluster at the ends of groups.**

| Position | ES null or blank | EF null or blank |
|---|---:|---:|
| first row | 21.0 % | 10.3 % |
| inner rows | 7.2 % | 4.9 % |
| last row | 22.0 % | 17.8 % |
| one-row groups | 41.9 % | 28.7 % |

- No raw reading of "empty terminal snippet" gives the published 1,121 excluded trajectories [P §5]. The readings give
  1,047–1,481, the nearest being 1,144 (last EF null or blank).
- The paper's "4,710 kept" equals the number of rows with a null ES (4,710).

**Shape**
- EF is a block of whole lines of its snapshot in 97.7 % of rows, absent in 2.3 %, and cut inside a line once.
- ES is whole lines in 69.1 % of rows and not verbatim in 30.4 %. 92 % of the latter consist only of non-contiguous
  file lines.
- Every ES line is an EF line in 99.0 %.

**Lead 6.** "ES = the lines of EF changed relative to the own `outcome_snippet`":

| | Rows | Share |
|---|---:|---:|
| exact | 19,362 | **74.6 %** (first rows 88.2 %) |
| a subset of the changed hunks | 2,430 | 9.4 % |
| fewer changed lines, not whole hunks | 3,559 | 13.7 % |
| includes unchanged lines, or none changed | 609 | 2.3 % |

- On the 300-row sample, git's histogram diff matches 217 rows and difflib 216.
- When ES is null and EF is present (1,047 rows), only 34 have no changed line.

**EF as the tracked completion region** (18,809 testable rows)
- Carried from y₀ by a line alignment, the region equals EF in 64.2 % of rows.
- Carried from the previous snapshot's EF, it equals EF in 72.1 %.
- One of the two equals EF in 85.1 %.
- The usual miss is EF larger than the carried region.

**Shared rows** (two-holder snapshots where both expected regions differ)
- A copy's EF is its own holder's region on both copies (SS) for 518 snapshots, and the other holder's on both copies
  (XX) for 585. SX and XS together occur 68 times.
- ES lines are found only in the same copy's EF for 1,519 copies, and only in the other copy's EF for 1,530.

## 4. Interpretation

1. **EF is the accepted completion's region in the snapshot**: whole lines, tracked through the trajectory, closer to
   step-by-step tracking than to direct alignment with y₀. Confidence: high for the meaning. The exact tracking rule
   cannot be recovered (85 % at best).
2. **ES is the part of that region the developer changed relative to the completion.** Lead 6 holds in substance.
   In a quarter of rows, DECODE kept only some changed lines, probably through its relevance and CodeBERTScore
   filters [P §2]. The diff algorithm does not matter. Confidence: high.
3. **A null ES means "not extracted", not "unchanged".** Confidence: high. Why a snippet was not extracted is not
   recorded.
4. **On shared rows, both snippets are dealt among the holders at random, independently of each other and of the
   outcome fields.** This is the same mechanism as in notebook 05. A shared row's snippets usually describe another
   group's completion region. Confidence: high.
5. **The published modelling subset cannot be rebuilt from the raw snippets.** Its 1,121 / 4,710 split matches no raw
   reading. Confidence: high for the mismatch. Its cause, possibly the 10-minute truncation or a reporting slip, is
   untested.

## 5. Implications for data engineering

- **Do not use raw ES/EF on shared rows** (46 % of rows). The options, in order of fidelity:
  1. assign each shared copy's snippet to the holder whose tracked region it matches (section 5's letters), then
     re-attach it;
  2. recompute EF and ES for every (group, snapshot) from y₀ and the file texts, accepting about 15–25 % disagreement
     with the raw values where both exist;
  3. drop the snippets and work from full files, as DE's current design does.
- **If snippets are kept on unshared rows,** treat null ES as "missing", not "no change". Store ES as a list of lines,
  not a substring: 30 % of values are not contiguous in the file.
- **Do not reuse the paper's "terminal snippet" subset definition** without stating that it cannot be reproduced
  exactly. Define our own empty-terminal rule and report its count (1,047–1,481 depending on the reading).
- **For a "completion region" feature** (where in the file the developer works on the AI code), recompute it with one
  documented rule: carrying from the previous snapshot is the better of the two tested. Do not mix it with raw EF.
- **Open question for the researcher:** does any planned analysis need the paper's snippet targets? If not, option 3
  (drop) is the simplest and avoids the shuffle entirely.

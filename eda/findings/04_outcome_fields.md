# 04 · The outcome fields, and whether the outcome is y₀: findings

Date: 2026-12-13. Notebook: [`notebooks/04_outcome_fields.ipynb`](../notebooks/04_outcome_fields.ipynb). Tables:
`results/04_outcome_fields_*.csv`. Assumptions: `results/04_outcome_fields_assumptions.csv`.

Numbers without a mark come from the notebook. **[P §n]** marks a published DECODE figure from
[`decode_prior_knowledge.md`](decode_prior_knowledge.md). **Lead 1** is in `llm-trajectory-analysis/findings/run_0001.md`
§5 (branch `feat/llm-trajectory-analysis`).

## 1. Question

What do `outcome`, `outcome_snippet`, `outcome_full_snippet` and `outcome_full_file` hold? Can a group's own values be
read reliably? Is `outcome_full_file` y₀, the file just after the developer accepted the completion? This is lead 1,
tests (a)–(c).

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all 53,614 rows, **all developers**; no split is applied.
- Thresholds, set in the parameters cell committed before the run: `SEAM_MIN_CHARS` = 3, and the gap ranges
  `GAP_EDGES_S` (10 s, 1 min, 10 min, 1 h).
- **Definitions.** A row is **unshared** when its snapshot appears in no other group. A group's **own** outcome is the
  tuple of the four fields on its unshared rows, when they agree (`nep_eda.outcomes.own_outcomes`). **y₀** is the own
  `outcome_full_file`. **P** is the last stream snapshot strictly before `outcome_timestamp`. **S** is the group's
  request snapshot, the snapshot whose ID is the group's ID (notebook 02, section 10). **S0** is the group's first
  snapshot. A y₀ is **stale** when S's stream records a different text after S and at or before the acceptance.

## 3. Observations

**The fields of one row agree only on unshared rows**

| Check | Unshared rows (28,694) | Shared rows (24,919) |
|---|---:|---:|
| `outcome` ⊂ `outcome_full_file` | 97.8 % | 42.6 % |
| `outcome` ⊂ `outcome_snippet` | 93.2 % | 35.5 % |
| `outcome_snippet` = `outcome_full_snippet` | 99.99 % | 36.6 % |
| `outcome_snippet` ⊂ `outcome_full_file` | 98.0 % | 38.7 % |

- Collapsing whitespace explains 1 of 619 unshared failures and 308 of 14,303 shared ones.
- On shared rows of groups with an own outcome, 38–39 % of rows carry the group's own value in each field.

**Own outcomes**
- 4,661 groups (79.9 %) have a unique own outcome. 1,144 (19.6 %) have none, because every row is shared. 26 (0.4 %)
  have two variants, which differ in 1 or 2 lines of the file.
- The two own snippets are always equal.
- `outcome` ⊂ snippet holds in 93.5 % and snippet ⊂ y₀ in 98.1 %. The snippet adds a median of 16 characters.
- The completion occurs once in y₀ for 88.8 % of groups, more than once for 9.1 %, and never for 2.2 % (101; only 1
  is explained by whitespace).

**The y₀ test** (1,089 groups with a previous stream snapshot P; median gap from P to the outcome 9 s; 3,572 groups
have none)

| Gap from P to the outcome | Groups | y₀ = P with the completion inserted |
|---|---:|---:|
| < 10 s | 550 | 515 (93.6 %) |
| 10–59 s | 337 | 259 (76.9 %) |
| 1–9 min | 113 | 35 (31.0 %) |
| ≥ 10 min | 89 | 2 (2.2 %) |
| all | 1,089 | **811 (74.5 %)** |

- Another 34 are one insertion and 194 one replacement that contain the completion. Replacements dominate beyond an
  hour.
- 50 (4.6 %) are changes without the whole completion. P never equals y₀.

**The y₀ test against the request snapshot S** (1,397 groups with a unique own outcome and an S; median latency from S
to the acceptance 7 s; S lies in the group's own stream for 886)

| Latency | Not stale | y₀ = S with the completion inserted (or S) |
|---|---:|---:|
| < 10 s | 836 | 809 (96.8 %) |
| 10–59 s | 428 | 408 (95.3 %) |
| 1–9 min | 76 | 73 (96.1 %) |
| ≥ 10 min | 8 | 7 |
| all | 1,348 | **1,297 (96.2 %)** |

- Of the other 51, 19 are one replacement that contains the completion and 32 are changes without the whole
  completion.
- **49 y₀ (3.5 %) are stale**: a changed snapshot lies between S and the acceptance. 44 of them are still S with the
  completion inserted.
- On the 906 groups that have both S and P, S is P for 803. y₀ is S with the completion inserted for 866 (95.6 %) and
  P with the completion inserted for 806 (89.0 %).

**Seams.** 11.6 % of groups whose completion occurs in y₀ (530 of 4,560) duplicate at least 3 non-blank characters at
a seam: 461 at the completion's start and 79 at its end. Among the exact insertions the share is 8.1 % (66 of 811).

**From y₀ to S0** (4,661 groups)
- S0 = y₀ in **2**.
- S0 is y₀ with exactly the completion removed in 138 (3.0 %), and a deletion containing it in 191 (4.1 %).
- Other pure deletions 541 (11.6 %), pure insertions 287 (6.2 %), replacements 3,502 (75.1 %).
- S0 still contains the completion verbatim in 27.6 %.
- S0 comes a median of 22 s after the outcome (90th percentile 1,457 s).

**Published medians** [P §3]
- "97 characters" is reproduced exactly by the median over the distinct `outcome` texts (own values: 99).
- "2,949 characters of context" is reproduced exactly by `len(outcome_full_file) − len(outcome)` on each group's last
  row (own values: 2,871).
- "9 lines" is matched only by the distinct `edit_full_snippet` texts, possibly by chance. The completion has a median
  of 3 lines.
- "Levenshtein 329" is reproduced by no candidate (112–635).

## 4. Interpretation

1. **y₀ is the request state S with the completion inserted**: the file just after the completion was accepted.
   Confidence: high. The match is 96.2 % and flat across latency, while the match against P falls with the gap, because
   P is only the last state that happened to be recorded. The remaining 3.8 % are replacements or partial insertions,
   which fit an editor that adjusts the completion as it inserts it. Groups without S, and groups whose stream starts
   at the completion, cannot be tested this way; nothing suggests that they differ.
2. **A stale y₀ is not a state of the file.** When the developer keeps typing while the completion is requested, the
   file at the acceptance holds those edits, but y₀ does not. Confidence: high for the fact (49 groups); the reading
   follows from 1.
3. **A group's outcome can be read only from its unshared rows.** On shared rows about 60 % of the values belong to
   another completion. Confidence: high. Notebook 05 identifies whose.
4. **The first snapshot is almost never y₀.** A trajectory that starts at S0 loses the developer's first edit to the
   completion. Confidence: high (2 of 4,661).
5. **Duplicated seams are part of the accepted state**, mostly a completion that rewrites the start of what was
   typed. They are not capture faults. Confidence: medium-high. The measure is exact, but a 3-character overlap can
   also occur by chance.
6. **`outcome_snippet` and `outcome_full_snippet` are one field** for own values. The snippet is the completion plus
   about a line's worth of surrounding text. Confidence: high.
7. **The paper probably computed its figures on rows as stored**, so its per-trajectory figures may include shuffled
   values. Confidence: low, from two exact matches.

## 5. Implications

- **y₀ is a state of the file.** Insert it into its stream at the acceptance (notebook 10 places it). Do not insert a
  stale y₀: it never existed as a state. The step from the state before the acceptance into y₀ is the AI's insertion;
  the step out of y₀ is the developer's first edit to the completion.
- **Take each group's outcome from its own (unshared) rows**, never from an arbitrary row such as the first or last.
  For the 1,144 groups without unshared rows, use the recovery rule of notebook 05, or mark the outcome unknown.
- **Locate the completion inside y₀ by text search.** It is unambiguous for 88.8 % of groups. Use the snippet for the
  9.1 % with repeats, and mark the 2.2 % where it is absent.
- **Do not repair duplicated seams in y₀.** They are what the developer accepted.
- **Keep one snippet field** (`outcome_snippet`).
- **Re-compute any published-style figure from own values**, and do not compare raw-row figures with the paper's
  without saying so.
- **Open decision for the researcher:** the prompt spec of run_0001 §6 item 1 ("say what the outcome is") can now
  cite this notebook. Should `trajectory_v2` show y₀ → S0 as transition T0?

# 05 · Outcome fields on shared snapshots, and what `is_outcome` marks: findings

Date: 2026-12-11. Notebook: [`notebooks/05_cross_group_outcomes.ipynb`](../notebooks/05_cross_group_outcomes.ipynb).
Tables: `results/05_cross_group_outcomes_*.csv`. Assumptions: `results/05_cross_group_outcomes_assumptions.csv`.

Leads 1 (d) and 5 are in `llm-trajectory-analysis/findings/run_0001.md` §5 (branch `feat/llm-trajectory-analysis`).
"Own value", "holder" and "copy" are defined as in [04](04_outcome_fields.md).

## 1. Question

Whose completion do the outcome fields of a shared row describe? Can a group's own outcome be recovered when all of
its rows are shared? What does `is_outcome` mark?

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all 53,614 rows, **all developers** (including DE 01's
  test split).
- No tuned thresholds. `GAP_EDGES_S` (10 s, 1 min, 10 min, 1 h) only bins the timing table.
- Sections 2–5 count each (group, snapshot) pair once. Section 1 counts rows, as run_0001 did.

## 3. Observations

**The ‡ counts of run_0001 §3.6 reproduce exactly.** 2,486 multi-variant groups; 1,630 of 1,656; 7,011 of 10,349.

**The copies carry the holders' own values, permuted.** There are 9,057 shared snapshots, with 2 to 19 holders
(median 2).

| Class (per snapshot and field) | `outcome` | snippets | `outcome_full_file` |
|---|---:|---:|---:|
| all holders known: a permutation | 4,116 | 4,117 | 4,111 |
| all holders known: not a permutation | 1 | 0 | 6 |
| some known: all known values found | 4,613 | 4,614 | 4,593 |
| some known: a known value missing | 1 | 0 | 21 |
| no holder known | 326 | 326 | 326 |

- Every exception is a **one-line variant**: the missing own value has a copy value that differs from it in one
  replaced line (31 of 31 for the file, 2 of 2 for `outcome`).
- 14 of the 27 file exceptions are also among notebook 03's 83 snapshots whose `edit_full_file` differs between
  copies.

**The fields are shuffled independently, at random.**
- On 3,391 two-holder snapshots, all 16 own/swapped patterns of the four fields occur at 5.3–6.8 % each.
- "All four fields from one holder" occurs on 12.0 % of them: independence predicts 12.5 %, a joint shuffle 100 %.
- Each field is swapped on 48–51 % of these snapshots.
- For group pairs sharing several snapshots, the swap is the same on all of them for 126 of 494 pairs. A fresh coin
  per snapshot predicts 128.6.
- Copies carrying their own group's y₀: 4,105, against 4,115 expected under a random assignment.

**Sources of non-own values (lead 1 d).** Of the 10,349 shared copies whose y₀ is not their own:
- 7,011 carry another holder's y₀;
- 3,332 cannot be tested, because a holder lacks an own value;
- 6 are one-line variants;
- **0 come from a group that does not hold the snapshot.**

**Recovery by elimination.**
- On known values, the rule is right in 9,139 of 9,155 tests for y₀. The 16 failures are one-line variants. The rule
  is exact for the snippets.
- Of the 1,170 groups without an own value (1,144 undefined, 26 multiple):
  - `outcome` and the snippets are recovered for 919;
  - y₀ is recovered for 898, with 10 conflicts;
  - 262 stay unknown.
- All 3 recovered "multiple" groups get one of their own two variants.

**`is_outcome` (lead 5)**

| | Marked | Unmarked |
|---|---:|---:|
| Snapshots | 2,727 | 35,013 |
| With a later outcome event in the stream | 1,937 | 12,007 |
| Median time to it | **8 s** | 1,352 s |
| Event within 10 s | 1,077 (56 %) | 302 (2.5 %) |
| Equal to the next completion's y₀ without the completion (of those testable) | **839 of 1,012 (82.9 %)** | 84 of 8,006 (1.0 %) |
| Equal to the next completion's y₀ | 0 | 1 |

- Only 1 of the 2,727 marked snapshots equals any own y₀ in its stream.
- When y₀ is exactly the previous stream snapshot P with the completion inserted, **P is marked for 771 of 811
  completions (95.1 %)**. Otherwise P is marked for 103 of 278 (37.1 %).

## 4. Interpretation

1. **A shared snapshot's outcome fields are the holders' own values, dealt to the copies at random, field by field.**
   Confidence: high. The counts match a random assignment in every test, and the assignment does not repeat across
   snapshots of one group pair. One reading is a many-to-many join that paired copies and outcome values in arbitrary
   order. That is a hypothesis: the data cannot show how DECODE was built.
2. **A shared row's outcome fields carry no information about which completion that row belongs to.** Only the
   group's unshared rows do (notebook 04). In particular, the four fields of one shared row usually come from
   different completions. Confidence: high.
3. **Lead 1 (d) is answered.** Extra variants are the y₀ of the other groups that hold the same snapshot, never of
   other groups. Confidence: high.
4. **Own values can be recovered by elimination for most groups that lack them.** 898–919 of 1,170 are recovered,
   with a rule that is 99.8 % right on known values. Confidence: high. The remaining 262 groups (4.5 % of all) have no
   recoverable outcome.
5. **`is_outcome` marks the state an AI completion was inserted into**: the last snapshot before the acceptance. It
   does not mark the group's completion or anyone's y₀. Confidence: high. The 790 marked snapshots with no later event
   probably precede completions that are not in the released groups (untested). This explains why many groups carry
   the flag on their last snapshot, where the stream's next completion follows.
6. **One-line variants are a separate, small defect** of both outcome and edit file texts. They are the only
   exceptions to the permutation, and they also produced notebook 04's 26 "multiple" groups.

## 5. Implications for data engineering

- **Never read a group's outcome from an arbitrary row.** Take it from the unshared rows (`own_outcomes`). For groups
  without one, use elimination (section 5b). Flag the remaining 262 groups as having an unknown outcome.
- **Treat the outcome fields as group-level after this resolution.** Drop the per-row outcome columns from the
  observation table, or keep them only for audit. Keeping them invites a later join to re-introduce the shuffle.
- **Do not take the four fields of one row together** as "the" outcome tuple. They come from different completions on
  shared rows.
- **Reinterpret `is_outcome` as `is_pre_completion_state`**: the snapshot captured just before some completion was
  accepted. It is useful for placing other groups' y₀ events inside a stream:
  - y₀ can be placed right after a marked snapshot;
  - the step "marked snapshot → next snapshot" contains another completion's insertion, which is an AI edit, not the
    developer's.

  This matters for any "developer's next edit" target. Steps that contain an AI insertion should be excluded or
  labelled.
- **One-line variants** (here and in notebooks 03–04): pick a deterministic representative, for example the variant
  on the most rows and then the lexicographically first, and record that a variant existed.
- **Open questions for the researcher:**
  1. Should streams carry the other groups' y₀ as explicit events, giving merged trajectories with AI insertions
     marked?
  2. For the 262 groups with an unknown outcome, drop them from outcome-dependent analyses, or keep them with S0 as
     the first state?

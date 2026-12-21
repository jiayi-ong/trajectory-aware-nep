# 05 · Outcome fields on shared snapshots, and what `is_outcome` marks: findings

Date: 2026-12-13. Notebook: [`notebooks/05_cross_group_outcomes.ipynb`](../notebooks/05_cross_group_outcomes.ipynb).
Tables: `results/05_cross_group_outcomes_*.csv`. Assumptions: `results/05_cross_group_outcomes_assumptions.csv`.

Leads 1 (d) and 5 are in `llm-trajectory-analysis/findings/run_0001.md` §5 (branch `feat/llm-trajectory-analysis`).
"Own value", "holder" and "copy" are defined as in [04](04_outcome_fields.md).

## 1. Question

Whose completion do the outcome fields of a shared row describe? Can a group's own outcome be recovered when all of
its rows are shared? What does `is_outcome` mark?

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all 53,614 rows, **all developers**; no split is applied.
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
  - y₀ is recovered for 898, with 10 conflicts, in 7 rounds;
  - a **consistency pass** reads every shared snapshot again once all holders have a value, and contradicts 6
    recovered y₀ (no other field). **892 recovered y₀ are kept**;
  - y₀ stays unknown for 278 (262 never recovered, 10 conflicts, 6 contradicted).
- Support of the 892: 145 rest on one snapshot, 131 on two, 237 on 3–5, 379 on 6 or more.
- **Request check.** Recovered y₀ is the request snapshot S with the completion inserted for 743 of 766 (97.0 %); own
  y₀ for 1,341 of 1,397 (96.0 %). Elimination does not use S, so this is independent evidence.
- Both recovered "multiple" groups get one of their own two variants.

**`is_outcome` (lead 5)**

The direct test uses the request links of notebook 02: 2,270 snapshots whose ID is a group ID.

| | Request snapshot | Not a request | All |
|---|---:|---:|---:|
| Marked | **2,270** | 457 | 2,727 |
| Unmarked | **0** | 35,013 | 35,013 |

The supporting tests split marked snapshots into requests and others:

| | Marked, a request | Marked, not a request | Unmarked |
|---|---:|---:|---:|
| Snapshots | 2,270 | 457 | 35,013 |
| With a later outcome event in the stream | 1,787 | 150 | 12,007 |
| Median time to it | **7 s** | 255 s | 1,352 s |
| Event within 10 s | 1,076 | 1 | 302 |
| Equal to the next event's y₀ without the completion (of those testable) | **839 of 923** | 0 of 89 | 84 of 8,006 |

- 483 requests have no later event in their stream: their own group lies in another stream (notebook 10).
- Only 1 of the 2,727 marked snapshots equals any own y₀ in its stream.
- Only 2,270 of the 5,831 acceptances (38.9 %) have their request state in the data.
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
4. **Own values can be recovered by elimination for most groups that lack them.** 892 y₀ of 1,170 are recovered and
   kept, with a rule that is 99.8 % right on known values. The request snapshot confirms recovered values as often as
   own ones (97.0 % against 96.0 %). Confidence: high. The remaining 278 groups (4.8 % of all) have an unknown y₀.
5. **`is_outcome` marks the request state of an accepted completion**: the snapshot recorded when the completion was
   requested, which is the state it was inserted into. It does not mark the group's completion or anyone's y₀.
   Confidence: high: every linked request is marked and no unmarked snapshot is a request. The 457 marked snapshots
   that are no group's request probably precede completions whose groups are not in the released data (untested).
   This explains why many groups carry the flag on their last snapshot, where the stream's next completion follows.
6. **One-line variants are a separate, small defect** of both outcome and edit file texts. They are the only
   exceptions to the permutation, and they also produced notebook 04's 26 "multiple" groups.

## 5. Implications

- **Never read a group's outcome from an arbitrary row.** Take it from the unshared rows (`own_outcomes`). For groups
  without one, use elimination (section 5b) followed by the consistency pass (5c). Flag the remaining 278 groups as
  having an unknown y₀.
- **Treat the outcome fields as group-level after this resolution.** Drop the per-row outcome columns from the
  observation table, or keep them only for audit. Keeping them invites a later join to re-introduce the shuffle.
- **Do not take the four fields of one row together** as "the" outcome tuple. They come from different completions on
  shared rows.
- **Rename `is_outcome` to `is_accepted_request_state`**: the snapshot recorded when some completion was requested,
  which that completion was later inserted into. The step out of such a snapshot contains an AI insertion, not only
  the developer's edits. Notebook 10 places each acceptance after its request and labels the steps:
  - a step into a known y₀ holds a seen AI insertion;
  - a step across an acceptance whose y₀ is unknown or stale holds an unseen one;
  - a step out of a marked snapshot whose acceptance is not placed in the stream may hold one.

  This matters for any "developer's next edit" target.
- **One-line variants** (here and in notebooks 03–04): pick a deterministic representative, for example the variant
  on the most rows and then the lexicographically first, and record that a variant existed.
- **Stream forming:** a request whose group lies in another stream links the two streams (notebook 10).

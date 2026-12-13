# 10 · Accepted completions inside streams: findings

Date: 2026-12-13. Notebook: [`notebooks/10_completion_events.ipynb`](../notebooks/10_completion_events.ipynb).
Tables: `results/10_completion_events_*.csv`. Assumptions: `results/10_completion_events_assumptions.csv`.

"Own value", "holder" and "copy" are defined as in [04](04_outcome_fields.md) and [05](05_cross_group_outcomes.md).
**DE 01** is data-engineering notebook 01 (`data_engineering/findings/01_trajectory_units.md`, branch
`feat/jiayi/data-engineering`).

## 1. Question

Can each group's y₀ (`outcome_full_file`, the file just after the completion was accepted) be placed into its
**stream** as one more state? Does it fit there? Which stream steps contain an acceptance, so that part of their
change was made by the AI and not by the developer? This answers notebook 05's open questions 1 and 2, and notebook
04's open decision on y₀ as state 0.

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all 53,614 rows, **all developers** (including DE 01's
  test split).
- Settings fixed before the run:
  - `LOW_SIM` = 0.5 and `NEAR_SIM` = 0.9 (notebook 08);
  - `SESSION_CUT_H` = 6.95 (DE 01);
  - the gap ranges `GAP_EDGES_S` (1 min, 10 min, 1 h, 1 day), from notebook 08.
- **Definitions.**
  - An **event** is one group's acceptance at its `outcome_timestamp` t.
  - **P** is the last stream snapshot before t, and **N** the first at t or later (`nep_eda.events.place_events`).
  - y₀ is **resolved** when it is the group's own value, recovered by elimination (notebook 05), or the
    representative of its one-line variants: the variant on more unshared rows (`nep_eda.events.resolve_outcomes`).
- **Added after the first run:** the gap-matched comparison in section 4 (see section 3 below).

## 3. Observations

**Resolution** (5,831 groups)

| y₀ source | Groups | Share |
|---|---:|---:|
| own | 4,661 | 79.9 % |
| recovered by elimination | 898 | 15.4 % |
| representative of one-line variants | 23 | 0.4 % |
| conflict | 6 | 0.1 % |
| unknown | 243 | 4.2 % |

**Placement**
- 3,801 events come before every snapshot of their stream, so y₀ starts the stream. 2,030 fall between two
  snapshots.
- **For 604 groups (10.4 %), N is another group's snapshot.**
- 15 events tie N's timestamp.
- 557 events share their slot with another event, in 224 slots.
- The gap from the event to N has a median of 21 s (90th percentile 1,242 s). It reaches the 6.95 h session cut for
  **388 events (6.7 %)**.

**Fit.** Dissimilar steps, against the stream rate of the same gap range:

| Step | Steps | Dissimilar | Expected | Share |
|---|---:|---:|---:|---:|
| y₀ → N, all resolved | 5,582 | 152 | 159 | 2.7 % |
| y₀ → N, own | 4,661 | 139 | 136 | 3.0 % |
| y₀ → N, recovered | 898 | 12 | 19 | 1.3 % |
| P → y₀, all resolved | 1,920 | 29 | 29 | 1.5 % |

- 1 y₀ is excursion-like: far from both neighbours while they are nearly equal.
- 85 resolved y₀ differ from N in window start. 74 of them are own; notebook 07 found the same number against S0,
  which is N for most groups.

**Several events in one slot** (202 consecutive resolved pairs)
- No pair has identical y₀ or the same timestamp. The median gap between the two acceptances is 90.5 s.
- 11 pairs are dissimilar, against 13 expected at the gap-matched rate.
- The later y₀ contains the earlier completion verbatim in 98 pairs (48.5 %).

**Steps that contain an acceptance** (34,194 stream transitions)

| Class | Transitions | Share |
|---|---:|---:|
| event, last y₀ resolved | 1,864 | 5.5 % |
| event, last y₀ unresolved | 88 | 0.3 % |
| no event, from a marked snapshot | 700 | 2.0 % |
| no event, unmarked | 31,542 | 92.2 % |

- The pure-insertion share of changed steps is 8.8 % for AI steps (P → y₀), **9.9 % for marked steps without an
  event** and 5.2 % for unmarked ones.
- At the 90th percentile, marked steps add 52 lines, against 35 for unmarked steps and 19 for AI steps.

## 4. Interpretation

1. **y₀ can join the stream as a state.** It fits its place as well as an ordinary snapshot: its neighbours are as
   close to it as consecutive snapshots at the same gap (A10.2 holds). Only 1 y₀ looks like another file.
   Confidence: high.
2. **The elimination rule is confirmed independently.** Recovered y₀ fit their streams at least as well as own y₀
   (A10.3 holds). Notebook 05 checked the rule on known values; this is a second test on different evidence.
   Confidence: high.
3. **The step out of y₀ goes to N, not always to S0.** For a tenth of groups, the first state after the acceptance
   was recorded by another group. A group-level "y₀ → S0" step would skip those states. Confidence: high.
4. **Several acceptances in a row form a coherent chain.**
   - A10.4, as fixed before the run, fails: 5.4 % of the pairs are dissimilar, and it counts every one as an
     exception.
   - The gap-matched comparison, added after the first run, shows no excess (11 against 13).
   - Half of the earlier completions are already edited by the next acceptance, so a y₀ → y₀ step mixes developer
     edits with an AI insertion.

   Confidence: medium-high, from 202 pairs.
5. **About 8 % of stream transitions contain an AI insertion.**
   - For 5.5 %, placing y₀ separates it.
   - For 0.3 %, it cannot be separated, because the last y₀ is unknown.
   - The 2.0 % of steps that start at a marked snapshot without an event look more like AI steps than ordinary
     ones, by the rule fixed before the run (A10.6 fails). They probably hold acceptances of completions whose
     groups are not in the released data.

   Confidence: high for the 5.8 %, low-medium for the marked steps. Their test is weak, because pure insertions are
   rare in every kind of step. The decision also rests on notebook 05's reading of the mark.
6. **The session cut isolates some y₀.** 6.7 % of acceptances are followed by a pause of a session or more before
   the next snapshot (A10.5 fails). Confidence: high for the count.

## 5. Implications for data engineering

- **Insert every resolved y₀ (5,582 groups, 95.7 %) into its stream at `outcome_timestamp`, as an AI-insertion
  state.**
  - Order events in a slot by (time, group ID).
  - Put an event before a snapshot that ties its time (15 cases); the order of those is a convention.
- **Label the steps around y₀:**
  - P → y₀ and y₀ → y₀ are **AI steps**. They are never developer next-edit targets, but they stay in the history.
  - The step from the last y₀ of a slot to N is the **developer's step**: the first edit after the acceptance, the
    target that DECODE's own question is about.
- **Steps that are not developer targets:**
  - transitions whose last acceptance has an unresolved y₀ (88);
  - steps out of a marked snapshot with no event inside (700).

  `is_outcome` should be renamed `is_pre_completion_state`.
- **No y₀ state for the 249 groups in conflict or unknown.** Their acceptance still marks its transition as
  AI-contaminated, because `outcome_timestamp` is always known.
- **Apply the session cut uniformly**, including to y₀ → N. For 388 groups, y₀ then forms a one-state session and
  gives no target.
- **Exclude y₀ → N as a target for the 85 groups whose y₀ and N differ in window start** (notebook 07).
- **Open question for the researcher:** none left from notebooks 04 and 05 on y₀. Whether AI steps should be scored
  as a separate task (predicting the completion) is outside this EDA.

# Consolidated findings and decisions: is the raw DECODE data fit for next-edit prediction?

Date: 2026-12-13. Branch `analysis/eda`. Dataset version `881621221ba0…` (two Parquet files, 53,614 rows, 5,831
groups, 37,740 snapshots, 3,546 streams, 1,141 developers). **All developers were read**, including those that DE 01
puts in its test split. No rule in this document was tuned to a model score.

This document closes the EDA. It gives:
- the overall verdict on data quality;
- answers to the four questions asked;
- the decisions that data engineering (DE) should implement.

Nothing here is implemented in `nep_data`; that is DE's next step.

## 1. How to read this document

- **Sources.** Every claim points to its evidence:
  - a notebook (`NN`), meaning `notebooks/NN_<topic>.ipynb` with its findings `findings/NN_<topic>.md`;
  - an assumption ID (`ANN.k`) from [`raw_data_register.md`](raw_data_register.md) and
    `results/NN_<topic>_assumptions.csv`;
  - a data-engineering notebook (`DE NN`), on branch `feat/jiayi/data-engineering`.
- **Status of an assumption** (the same rule everywhere):
  - **holds**: no exception;
  - **holds with exceptions**: under 1 % of cases;
  - **fails**: 1 % or more.
- **Observation vs decision.**
  - Sections 3–6 give the verdicts and the evidence behind them.
  - Section 7 lists the committed decisions.
  - Section 8 shows what is left after applying them.
  - Section 9 states what is assumed rather than shown.
- **Words used.** They follow `docs/project-context.md` and the notebooks.

  | Term | Meaning |
  |---|---|
  | **row** | One line of the Parquet files. |
  | **group** | All rows with one `outcome_completion_id`: one accepted completion and the snapshots recorded after it. |
  | **snapshot** | One `edit_completion_id`. Its file text is `edit_full_file`. |
  | **shared snapshot** | A snapshot held by more than one group (9,057 snapshots). |
  | **stream** | A connected component of groups that share snapshots, ordered by time (DE 01). It is a developer's history of one file. |
  | **y₀** | `outcome_full_file`: the file just after the completion was accepted. |
  | **P and N** | The last stream snapshot before an acceptance, and the first at or after it. |
  | **state** | One file text in the cleaned history. Exact repeats are merged into one state. |
  | **session** | A run of states with no pause of 6.95 h or more (DE 01). |
  | **transition** | The step between two consecutive states of a session. |
  | **target** | A transition that is a developer's next edit and may be scored. |

## 2. Overall verdict

**Good to proceed with data engineering, after cleaning.** The cleaned data keeps:
- **84.2 % of the raw developer steps** as targets;
- **3,153 more targets** that the y₀ states add;
- **30,793 targets** in total, in 4,673 sessions, from 1,100 of the 1,141 developers (12).

No code text is imputed. Nothing found here prevents robust modelling. The limits are listed at the end of this
section.

**What is sound** (no repair needed):
- **The file text, timestamp, developer and order of each snapshot.**
  - Copies of a shared snapshot agree in timestamp, flag and developer (A02.8). Their text is identical except for
    83 one-line redaction differences (A02.7, A11.3).
  - The text is clean: LF line breaks only, and one byte-order mark (A02.12–A02.14).
- **Streams as units.** They never cross developers, and neither does identical text (A03.1, A03.7). Independent
  code reproduces DE 01 (03).
- **Raw counts** equal the published ones (A02.15).

**What must be repaired:**
- **The per-row outcome fields** (`outcome_full_file`, `outcome`, and the outcome snippets). On a shared row they are
  another group's values 61.7 % of the time (A05.2). They are dealt at random among the snapshot's holders (A05.1).
  The repair is per group: read y₀ from the group's unshared rows, and recover the rest by elimination (A05.5,
  A10.3). 95.7 % of groups get a y₀ (10).

**What must be dropped or flagged:**
- **The snippet columns.** They are dealt at random on shared rows, which are 46 % of rows (A06.7, A06.8). They are
  not needed to predict the full next state.
- **Capture defects:** windows, cut tails and cut heads, 2.5 % of snapshots (07, 12).
- **Steps that are not a developer's own edit, or not a whole one:** AI insertions, redaction flips, file switches
  and ties. Together they are 6.8 % of the final non-AI transitions (12).

**Limits that remain** (section 9):
- **Large files are under-represented.** Files of 10k characters or more keep 74.5 % of their steps, against
  86.4 % for smaller files (A12.3).
- **The AI-vs-developer split rests on a reading of `is_outcome`.** That reading holds for 83–95 % of testable cases
  (A05.8, A05.9), and its last step uses a weak test (A10.6).
- **The redaction flip count is an upper bound** (11).

## 3. Q1 · Should `outcome_full_file` (y₀) be part of each stream's chain of snapshots?

**Verdict: yes, for the 5,582 groups (95.7 %) whose y₀ is resolved.** Insert it at its `outcome_timestamp` as a
state of its own. Do not insert it for the 249 groups whose y₀ is in conflict (6) or unknown (243), or for the 59
resolved groups in window streams, which are dropped.

**Which y₀** (10 §1). Never read y₀ from an arbitrary row (A05.2).

| Source | Groups | How |
|---|---:|---|
| own | 4,661 | the value on the group's unshared rows |
| recovered | 898 | elimination on shared snapshots (05 §5): what is left after removing the other holders' own values |
| representative | 23 | the group's unshared rows hold two one-line variants; take the variant on more rows |
| conflict / unknown | 6 / 243 | no y₀ state |

**Where it goes** (10 §2):
- The event goes between P (the last snapshot before the acceptance) and N (the first at or after it).
- It does **not** always go just before the group's first snapshot S0: **for 604 groups (10.4 %), N is another
  group's snapshot**.
- Several acceptances in one slot are ordered by (time, group ID); there are 557 events in 224 slots.
- An event that ties a snapshot's timestamp goes before it. That is a convention (15 cases, A10.1).

**Why it is safe to insert:**
- **y₀ fits its place as well as an ordinary snapshot.** Its distance to N is the same as for consecutive snapshots
  at the same gap (A10.2: 152 dissimilar steps against 159 expected). Only 1 y₀ looks like another file.
- **Recovered y₀ fit as well as own ones** (A10.3: 1.3 % dissimilar, against 3.0 %). This confirms the elimination
  rule on evidence independent of notebook 05's.
- **y₀ is the state just after the acceptance** (A04.6, A04.8). It equals S0 in only 2 groups, so prepending it
  repeats nothing.

**How the steps around y₀ are labelled** (10 §5, 12 §3):
- **P → y₀, and y₀ → y₀ in a slot with several acceptances, are AI steps.** They hold the inserted completion. They
  stay in the history but are never developer targets (1,985 steps).
- **The step from a slot's last y₀ to N is the developer's first edit after the acceptance.** It is a target (4,849
  targets).
- **For 3,153 of these, only y₀ states come before them in their session.** The acceptance came before the stream's first snapshot, or after a
  long pause. These targets are new data, not a split of a raw step. They give 145 developers their only targets
  (12).

**Subsets that need extra care:**

| Subset | Count | Decision |
|---|---:|---|
| Acceptances followed by a pause of 6.95 h or more before N (all groups, notebook 10) | 388 | The cut applies to y₀ → N too (A10.5). The y₀ stays as a state that gives no target. |
| y₀ whose window start differs from N (notebook 10; fewer remain after D4) | 85 | y₀ → N is capture-flagged, so it is not a target (A07.6, 10 §3). |
| Steps that contain an acceptance whose y₀ is unresolved | 97 | AI-contaminated: not a target. |
| Steps out of a marked (`is_outcome`) snapshot with no acceptance in the data | 525 | AI-contaminated: not a target (A10.6). They probably hold acceptances of groups not in the released data. |

## 4. Q2 · Is the stream-forming procedure valid for all data?

**Verdict:**
- **As a unit for grouping, splitting and preventing leakage, the procedure is valid for all data.** No exception
  was found (A03.1, A03.7, A02.8).
- **As one file's history, it is valid for all but a small, identified set of steps.** Exclude those steps as
  targets.
- **Discard only the 41 window streams** (329 snapshots, 0.9 % of raw changed transitions). Their "full file" is a
  moving window into a larger file (A07.1, A07.2).
- **Do not discard whole streams for any other reason.** Losses are spread over many small streams. Dropping the
  233 streams that lose most would remove 434 more targets and gain nothing (A12.4, 12 §4).

**The procedure** (committed; the decision numbers refer to section 7):

1. **Rows.** Deduplicate on (group, snapshot) (D1).
2. **Snapshots.** Keep one row per snapshot, with one text (D2).
3. **Streams.**
   - Join groups that share a snapshot into connected components (DE 01, `nep_eda.streams.build_streams`).
   - Order each stream by (`edit_timestamp`, `edit_completion_id`).
4. **Capture defects.** Drop the window streams and the defective snapshots (D4, section 5).
5. **y₀ states.** Insert the resolved ones (D5, section 3).
6. **Sessions.** Cut at every gap of 6.95 h or more between consecutive items (D7).
7. **States.** Collapse exact repeats and flip-only steps (D8).
8. **Targets.** Label each transition, and mark the steps that are not targets (D6, D9).

**Steps that do not belong to one file's history.** They are kept in the history, but they are not targets.

| Steps | Count in the final chain | Evidence |
|---|---:|---|
| Merge-created dissimilar steps: no group holds the two snapshots as consecutive rows, and they share less than half their text | 182 | A08.1 |
| A-B-A excursions: a dissimilar step out, and the later step back to the earlier file | 302 | A08.3, A08.4 |
| Content ties: two snapshots with the same timestamp and different text, so their order is unknown | 266 | A03.4 |

**Why the rest is trusted:**
- **Consecutive snapshots rarely jump to an unrelated file.** In 98.6 % of steps where both snapshots have top-level names, they share at least one (A08.2).
- **Groups almost never hold a foreign snapshot inside their own run** (A08.5: 62 of 36,678).
- **The y₀ states explain many merge points.** Of 312 merge-created dissimilar raw steps, 182 remain once each
  acceptance sits between the two groups (12 §3).

**What the procedure does not give:**
- **A group is not a session, and not a complete record of its file.** 20 % of group steps skip stream states
  (A03.5). A quarter of groups span a gap of more than a day (A03.6). Use streams cut into sessions, never groups,
  as trajectories.

## 5. Q3 · Can `edit_full_file` be used as the snapshot?

**Verdict: yes, for 36,794 of 37,740 snapshots (97.5 %).** For these, it is the whole file at the snapshot's time.
Drop the other 946, and do not reconstruct them.

| Subset to drop | Snapshots | Why | Evidence |
|---|---:|---|---|
| Window streams | 329 (41 streams) | The text is a window into a larger file, and its start moves: it starts mid-line in most snapshots. | A07.1, A07.2 |
| Other snapshots that start mid-line | 76 | The same defect, in a single snapshot. | A07.1 |
| Cut tails | 539 | The end of the file is missing, and the next snapshot restores it. | A07.3 (DE 02's rule) |
| Cut heads | 2 | The start is missing, and the next snapshot restores it. | A07.7 |

- **The window test misses at most 2 streams** (A07.8).
- **The step that bridges a dropped snapshot is kept and flagged** (427 targets). It holds two edits, but both are
  real.

**Use as is, with these repairs:**
- **One text per snapshot.** The 83 snapshots whose copies differ do so by one redaction flip only (A11.3). Keep the
  more redacted copy.
- **Strip the one byte-order mark** (A02.14).
- **Redaction:** a fifth of snapshots hold a tag such as `<SECRET>`.
  - Tags flip to their literal value and back between snapshots (11).
  - **Collapse flip-only steps** as no edit (11 steps, A11.1).
  - **Exclude steps with a flip and a real change as targets** (1,087 in the final chain, A11.2), but keep them in
    the history.
- **Do not use `edit_snippet` or `edit_full_snippet`**, the snippet fields (A06.7, A06.8).

## 6. Q4 · Other key questions

| Question | Verdict | Evidence | Decision |
|---|---|---|---|
| What identifies a row? | (group, snapshot), after removing one group's 11 repeated pairs. | A02.5 | D1 |
| Which outcome belongs to which group? | Own value from unshared rows, else elimination. Never an arbitrary row. | A05.2, A05.5, A10.3 | D5, D10 |
| Is the completion text (`outcome`) usable? | Yes, resolved per group like y₀. It is found verbatim in y₀ on 97.8 % of unshared rows. | A04.1, A04.5 | D10 |
| What does `is_outcome` mean? | The state just before some acceptance, not the group's own completion. Rename it `is_pre_completion_state`. | A02.10, A05.7–A05.9 | D6 |
| Are the snippet columns usable? | No. They are shuffled on shared rows. | A06.7, A06.8 | D10 |
| Is the order within a stream reliable? | Yes, except for 102 ties with different text. Gaps under 10 s are real small edits. | A03.3, A03.4 | D3 |
| Where are sessions cut? | At 6.95 h (DE 01's valley), applied to every step including y₀ → N. It is the largest single cost (7.4 %), but a choice of unit, not a defect. | A10.5, A12.1 | D7 |
| Do streams interleave files? | Rarely: merge points and A-B-A excursions. Exclude those steps as targets. | A08.1–A08.5 | D9 |
| Is redaction consistent? | No. Flips occur in 3.6 % of changed steps, and DE's tag list misses two tags. | A11.1–A11.3 | D8, D9, D12 |
| What are "returns"? | A mix: capture faults, excursions, pauses, and possibly reverts. Apply D4 and D9 before reading a return as a revert. | A09.1–A09.5 | D9 |
| Which language strata? | The stream's 5-snapshot vote, with "unknown" as its own stratum. Cleaning keeps the language mix. | A03.9–A03.11, A12.2 | D11 |
| Which file-size strata? | Below or at least 10k characters. Large files lose 12 points more, so report by size band. | A12.3 | D13 |
| Can developers leak across splits? | Not through streams or identical text. `user_id` is an opaque key with 4 formats. | A03.1, A03.7, A02.2 | — |
| Do the published figures reproduce? | Counts do. One of four medians and the 1,121 empty terminal snippets do not; recompute them. | A02.15, A04.9, A06.9 | — |
| Is anything imputed? | No code text. Only observed y₀ texts are assigned to groups by elimination. | A05.5 | — |

## 7. Committed decisions for data engineering

They are listed in the order they apply. The counts are from notebook 12 unless stated otherwise.

| # | Decision | Rule | Subset affected | Justification | Evidence |
|---|---|---|---|---|---|
| D1 | Deduplicate rows | One row per (group, snapshot). Take the earliest `outcome_timestamp` of the repeat group. | 1 group, 11 rows | The repeats differ only in `outcome_timestamp`. | A02.4, A02.5 |
| D2 | One observation per snapshot | One row per `edit_completion_id`. For the 83 snapshots with two texts, keep the more redacted. Strip the one BOM. | 83 snapshots; 1 row | Copies agree in every other field; the text conflicts are redaction flips. | A02.7, A02.8, A02.14, A11.3 |
| D3 | Streams | Connected components of groups that share a snapshot, ordered by (`edit_timestamp`, `edit_completion_id`). Steps that touch a tie with different text are not targets. | 266 transitions | No stream crosses developers. The order of a tie is arbitrary. | A03.1, A03.4, A03.7 |
| D4 | Drop capture defects; impute nothing | Drop window streams, other snapshots that start mid-line, cut tails and cut heads. Flag the step that bridges a dropped snapshot. | 946 snapshots (2.5 %), 41 streams; 427 bridging targets | The text is not the whole file. Reconstructing it would be invented data. | A07.1–A07.8 |
| D5 | Insert y₀ states | Add each resolved y₀ (own, recovered or representative) at `outcome_timestamp`. Events in one slot are ordered by (time, group ID) and placed before tied snapshots. P → y₀ and y₀ → y₀ are AI steps; the last y₀ → N is a developer target. | 5,523 states; 1,985 AI steps; 4,849 targets | y₀ fits like a snapshot; recovery is confirmed. | A10.1–A10.4 |
| D6 | AI-contaminated steps are not targets | Steps that span an unresolved acceptance, and steps out of a marked snapshot with no acceptance inside. Rename `is_outcome` to `is_pre_completion_state`. | 97 + 525 transitions | Part of the change was made by the AI. | A05.8, A05.9, A10.6 |
| D7 | Sessions | Cut at gaps of 6.95 h or more between consecutive items, including y₀ → N. | 2,427 transitions | DE 01's unit. | DE 01, A10.5 |
| D8 | States | Collapse exact repeats, and steps whose only change is a redaction flip. Then apply DE 03's formatting-state rule (not measured here). | 1,328 + 15 transitions | These steps hold no edit. | A03.3, A11.1, DE 03 |
| D9 | Other steps that are not targets | Capture-flagged steps (the window start moved), A-B-A out and back steps, merge-created dissimilar steps, and steps with a flip and a real change. Kept dissimilar steps stay targets with a flag. | 54 + 302 + 182 + 1,087 transitions (some overlap); 328 flagged | They are not one developer edit of one file, or they hold a change the developer did not make. | A07.5, A08.1, A08.3, A11.2 |
| D10 | Columns | Replace the per-row outcome fields by the per-group resolved y₀ and completion, with their source (own, recovered, representative). Drop `edit_snippet`, `edit_full_snippet` and the per-row outcome snippets. | all rows | The fields are shuffled on shared rows. | A05.1–A05.6, A06.7, A06.8 |
| D11 | Language family | The stream's 5-snapshot vote; "unknown" (28 streams) is its own stratum. | all streams | Fit for strata; reproduces the published mix. | A03.9–A03.11, A12.2 |
| D12 | Redaction tags | Add `<PRIVATE_PHONE>` and `<PRIVATE_EMAIL>` to `redaction_placeholders` in `data_engineering/configs/notebooks.yaml`. | 264 snapshots | DE's list misses them. | 11 §1 |
| D13 | Reporting | Report results by size band (below or at least 10k characters). | 545 large-file streams | Cleaning under-represents large files. | A12.3 |

**Targets after all decisions:** 30,793 of 35,042 final transitions.

## 8. Data adequacy

From notebook 12. Retention is the share of raw changed stream transitions whose edit is still a target. Added
targets (y₀ → N with only y₀ states before it in its session) are counted apart.

| | Raw changed transitions | Targets | Added | Retention |
|---|---:|---:|---:|---:|
| all | 32,840 | 30,793 | 3,153 | 84.2 % |
| Python | 24,412 | 22,809 | 2,297 | 84.0 % |
| JS/TS | 8,393 | 7,942 | 834 | 84.7 % |
| below 10k characters | 26,662 | 25,779 | 2,744 | 86.4 % |
| 10k characters or more | 6,178 | 5,014 | 409 | 74.5 % |

- **No cleaning rule costs more than 3.3 %** of raw changed transitions. The session cut costs 7.4 %; it is DE 01's
  unit (A12.1).
- **The language mix is kept** (A12.2). **Large files lose 12 points more** (A12.3), from window streams, cut tails,
  longer pauses and more redaction. They hold 18.8 % of raw steps and 16.7 % of kept targets.
- **Developers:**
  - 1,100 have targets;
  - the top developer holds 4.2 % of them;
  - the median developer keeps 90.3 %.
- **Streams:** 233 small streams lose more than half (A12.4). Flagging transitions keeps 434 targets that dropping
  those streams would lose.
- **Imputed data: none.** The y₀ states are observed texts, not artificial ones.

The retention measure was changed after notebook 12's first run, because the first measure counted the added targets
as kept. Under the first measure, overall retention is 93.8 %, and A12.2–A12.4 have the same statuses (12 §2).

## 9. Assumptions, imputation and known limits

**Assumptions that cannot be shown for all data:**

| Assumption | Where it matters | Support | If wrong |
|---|---|---|---|
| `is_outcome` marks the state before an acceptance, including acceptances not in the released data | D6 (525 steps not targets) | A05.8 (82.9 %), A05.9 (95.1 %); the pure-insertion profile (A10.6) is a weak test | 525 developer steps are excluded for nothing (1.6 %) |
| A step with a tag-to-literal flip holds a change the developer did not make | D9 (1,087 steps) | A tag can hide any text, so a real edit of a hidden value also counts | Up to 1,087 good targets excluded (3.3 %) |
| A `user_id` is one developer | Splits, developer strata | Opaque key in 4 formats (A02.2); cannot be checked | Leakage across splits through one person with two IDs |
| The timestamp order is the true order | Every step | Ties are rare (A03.4, A10.1) | 266 + 15 steps are already handled by convention or exclusion |
| The representative y₀ of 23 groups is their own | D5 | The two variants differ by one line | One line wrong in 23 y₀ states |

**Imputation.** No code text is imputed or reconstructed. Dropped snapshots stay dropped. The only inference is
assigning observed y₀ texts to their groups by elimination (898 groups). The rule returns the known value for 99.8 %
of tests (A05.5: 16 misses in 9,155), and the recovered y₀ fit their streams as well as own ones (A10.3).

**Known limits and work left out:**
- **No scan for unredacted personal data.** Tag-to-literal flips show that redaction missed some values (11). This
  is a privacy review, not a data-engineering blocker.
- **Questions that need reading code:**
  - whether a return is a deliberate revert or retyping;
  - whether a dissimilar step is a sibling file or one rewritten file (08, 09).
- **The meaning of `edit_completion_id`** beyond being a snapshot key.
- **The redaction part of returns.** DE 04's near-return margin should skip steps with a flip (11 §5).
- **DE 03's formatting states** are part of D8 but were not applied in notebook 12. Their effect on the counts is not
  measured here.
- **Not covered:** DE's own choices of split, estimand and context length, and the LLM labels (leads 8–9).
- **This EDA does not re-run DE's notebooks.** DE should re-run DE 01–08 with these decisions.

## 10. Index of notebooks

| Notebook | One line | Key assumptions |
|---|---|---|
| [02 Schema and keys](02_schema_and_keys.md) | Columns, keys, entities, encoding, published counts | A02.1–A02.15 |
| [03 Groups and streams](03_groups_and_streams.md) | Overlap, streams, order, gaps, ties, language family; reproduces DE 01 | A03.1–A03.11 |
| [04 Outcome fields](04_outcome_fields.md) | y₀ is the file just after acceptance; own outcome per group | A04.1–A04.9 |
| [05 Cross-group outcomes](05_cross_group_outcomes.md) | Outcome fields are a random permutation on shared rows; recovery by elimination; `is_outcome` | A05.1–A05.9 |
| [06 Edit snippets](06_edit_snippets.md) | What the snippets are; shuffled on shared rows | A06.1–A06.9 |
| [07 Full-file windows](07_full_file_windows.md) | Windows, cut tails, cut heads, missed windows | A07.1–A07.8 |
| [08 File identity](08_file_identity.md) | Merge points, signatures, A-B-A returns, the y₀ witness | A08.1–A08.6 |
| [09 Returns](09_returns.md) | What clear returns are | A09.1–A09.5 |
| [10 Completion events](10_completion_events.md) | Where y₀ goes in a stream; which steps hold an AI insertion | A10.1–A10.6 |
| [11 Redaction](11_redaction.md) | Redaction flips between snapshots | A11.1–A11.3 |
| [12 Cleaning funnel](12_cleaning_funnel.md) | All rules together: what is left, and is it lost evenly? | A12.1–A12.4 |
| DE 01 Trajectory units | Snapshots, streams, developer split, the 6.95 h session cut | — |
| DE 02 Parsing and mid-edit states | Language family, broken syntax, the cut-tail rule | — |
| DE 03 Redundancy and formatting | Exact repeats and formatting-only states | — |
| DE 08 Distributions and adequacy | Data per study part after DE's own pipeline | — |

The DE notebooks are on branch `feat/jiayi/data-engineering`, in `data_engineering/findings/`.

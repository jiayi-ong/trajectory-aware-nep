# Consolidated findings and decisions: is the raw DECODE data fit for next-edit prediction?

Date: 2026-12-13. Branch `analysis/eda`. Dataset version `881621221ba0…` (two Parquet files, 53,614 rows, 5,831
groups, 37,740 snapshots, 1,141 developers). **All developers were read**; no split is applied. No rule in this
document was tuned to a model score.

This document closes the EDA. It gives:
- the overall verdict on data quality;
- answers to the four questions asked;
- the data-level decisions the EDA commits to (section 7);
- the facts and flags it hands to data engineering (DE) for the choices that are DE's (section 8);
- how much data the decisions leave, and how large each flag is (section 9).

Nothing here is implemented in `nep_data`; that is DE's next step.

## 1. How to read this document

- **Sources.** Every claim rests on an EDA notebook of this branch:
  - a notebook (`NN`), meaning `notebooks/NN_<topic>.ipynb` with its findings `findings/NN_<topic>.md`;
  - an assumption ID (`ANN.k`) from [`raw_data_register.md`](raw_data_register.md) and
    `results/NN_<topic>_assumptions.csv`.

  Some hypotheses came from an earlier, exploratory round of data engineering, or from the review of LLM runs
  (run_0001). They are credited as **leads** where they came from (list in section 11) and never used as evidence.
- **The split of work.** The EDA decides what each field means, which observations are invalid and dropped, what is
  imputed, how streams are formed, and how each step is labelled. DE decides sessions, cuts by edit distance,
  collapsing of states, targets and splits; for these the EDA gives facts and flags with their sizes.
- **Status of an assumption** (the same rule everywhere): **holds** with no exception; **holds with exceptions** under
  1 % of cases; **fails** at 1 % or more.
- **Words used.**

  | Term | Meaning |
  |---|---|
  | **row** | One line of the Parquet files. |
  | **group** | All rows with one `outcome_completion_id`: one accepted completion and the snapshots recorded after it. |
  | **snapshot** | One `edit_completion_id`. Its file text is `edit_full_file`. |
  | **request snapshot S** | The snapshot whose ID is a group's ID: the file when that completion was requested (02, 05). |
  | **piece** | A connected set of groups that share snapshots, ordered by (`edit_timestamp`, `edit_completion_id`) (03). |
  | **stream** | A piece, or pieces joined by request links that are clean continuations (10). The unit taken as a developer's history of one file. |
  | **y₀** | A group's `outcome_full_file`, resolved per group: the request state S with the completion inserted (04). |
  | **P and N** | The last stream snapshot recorded at or before an acceptance, and the first recorded after it. |
  | **step** | The change between two consecutive states of a stream (snapshots and inserted y₀). |
  | **developer step** | A step that holds no AI insertion, seen, unseen or possible (10). |

## 2. Overall verdict

**Good to proceed to data engineering, after the EDA's cleaning.** The cleaned data keeps (12):
- **96.1 % of snapshots** (36,262) and every stream;
- **93.9 % of the raw changed steps** as changed developer steps, plus **3,157 added steps** out of y₀ states;
- changed developer steps from **1,130 of the 1,141 developers**.

No code text is imputed. If DE excluded every flagged step, 54.4 % would remain: a floor, not an estimate (section 9).

**What is sound** (no repair needed):
- **The file text, timestamp, developer and mark of each snapshot.**
  - Copies of a shared snapshot agree in timestamp, mark and developer (A02.8). Their texts differ for 83
    snapshots, and then only in the redaction of one line (A02.7, A11.3b).
  - The text is clean: LF line breaks only, and one byte-order mark (A02.12–A02.14).
- **Pieces as units.** They never cross developers, and neither does identical text (A03.1, A03.7).
- **Request links.** Every snapshot whose ID is a group's ID belongs to that group's developer and is recorded at or
  before its acceptance (A02.16).
- **Raw counts** equal the published ones (A02.15).

**What must be repaired:**
- **The per-row outcome fields** (`outcome_full_file`, `outcome`, and the outcome snippets). On a shared row they
  are another group's values 61.7 % of the time (A05.2), dealt at random among the snapshot's holders (A05.1).
  Resolve them per group: the group's unshared rows, else elimination with a consistency pass (A05.5, A05.14).
  95.6 % of groups get a y₀ (10).
- **Stream forming.** Request links join pieces that the shared snapshots keep apart. Stitch those that follow one
  another in time; keep the overlapping ones apart (A10.1, A10.2).

**What must be dropped:**
- **The snippet columns** (A06.7, A06.8).
- **Capture defects**: 3.9 % of snapshots (07, 12).
- **y₀ that are stale or show a capture defect** (A10.4, A10.6).

**What must be labelled:** steps that hold an AI insertion, seen, unseen or possible (7.5 % of steps, 12), and
redaction flips (11).

**Limits that remain** (section 10):
- **Large files keep 11.9 points less** than smaller files (A12.3).
- **The capture tests cannot reach** the ends of pieces, or cuts that are never restored.
- **"Possible AI insertion" rests on reading the mark as a request state.** That reading holds for every linked
  request (A05.10), but cannot be tested on the 457 marks that are no group's request.

## 3. Q1 · Should `outcome_full_file` (y₀) be part of each stream's chain of snapshots?

**Verdict: yes, as a state of its own, for every group whose y₀ is resolved, not stale and free of capture
defects: 5,377 of 5,831 groups** (12). It is placed by time and checked against the request.

**What y₀ is.** y₀ is the request snapshot S with the completion inserted: 1,297 of 1,348 testable groups (96.2 %),
flat across latency (A04.10). Against the last recorded state P the match is lower and falls with the gap, because P
is only the last state that happened to be recorded (A04.6). y₀ is never the group's first snapshot S0 (A04.8: 2 of
4,661), so a trajectory that starts at S0 loses the developer's first edit after the acceptance.

**Which y₀** (10 §2). Never read y₀ from an arbitrary row: on a shared row it belongs to another group 61.7 % of the
time (A05.2).

| Source | Groups | How |
|---|---:|---|
| own | 4,661 | the value on the group's unshared rows (04) |
| recovered | 892 | elimination on shared snapshots (05): 99.8 % right on known values (A05.5); the consistency pass sets aside 6 that a shared snapshot contradicts (A05.14), and one of these gets a representative |
| representative | 24 | the group's unshared rows hold one-line variants; the variant on more rows |
| conflict, contradicted, unknown | 6, 5, 243 | no y₀ state |

Recovered y₀ match S plus the completion as often as own ones (A05.13: 97.0 % against 96.0 %).

**Where it goes** (10 §3). At its `outcome_timestamp`, between P and N. When the stream holds S, S is P or followed
only by its repeats for 1,906 of 2,017 events: the placement by time agrees with the request. Ties are rare (15, A10.3),
and in 11 of them the tied snapshot is the request itself, so a tied snapshot goes before the acceptance.

**What is not inserted** (D7):
- **stale y₀** (111, of which 108 resolved; A10.4): the developer kept typing between request and acceptance, so y₀
  is a text the file never had;
- **unresolved y₀** (254);
- **y₀ with a capture defect** against P or N (92, A10.6), like notebook 07's defective snapshots.

The step across an acceptance that is not inserted holds an **unseen** AI insertion.

**Why it is safe to insert.** An inserted y₀ is no more dissimilar from N than a step a group keeps, at the same gap
(A10.5: excess 14 of 5,469). Several acceptances in one slot form a coherent chain (A10.7).

**How the steps around y₀ are labelled** (D8; 10 §6, 12 §2):

| Label | Steps | What it means |
|---|---:|---|
| AI insertion seen | 2,211 | the step into a y₀ (P → y₀, or y₀ → y₀) |
| AI insertion unseen | 220 | the step spans an acceptance that is not inserted |
| possible AI insertion | 463 | the step leaves a marked snapshot whose acceptance is not placed in the stream |
| developer step | 35,484 | none of these |

**The cost of the alternatives.**
- **No y₀ at all:** every acceptance would stay hidden inside a step, and the 5,147 changed developer steps out of
  a y₀ (the developer's first edit after an acceptance) would not exist. 3,157 of them start from a y₀ that
  precedes every snapshot of its stream; they are the only changed steps of 163 developers.
- **Own y₀ only:** the 851 recovered and representative y₀ that notebook 10 inserts would become unseen insertions.

## 4. Q2 · Is the stream-forming procedure valid for all data?

**Verdict: yes, with request links used only where the data proves them.**

**The procedure** (D4):
1. **Pieces.** Join groups that share a snapshot into connected components, ordered by (`edit_timestamp`,
   `edit_completion_id`) (`nep_eda.streams.build_streams`). No piece crosses developers (A03.1), and neither does
   identical text (A03.7).
2. **Stitching.** A request link ties the piece holding S to the piece holding the group's rows (A02.16: 2,270 links,
   all within one developer). 1,732 lie inside one piece. **285 join pieces whose time spans follow one another: these
   are stitched** (238 components, 519 pieces, 4,516 snapshots). **253 join pieces that overlap in time: these are kept
   apart** (159 components, 390 pieces, 9,501 snapshots). The 3,546 pieces become **3,265 streams**
   (`stitch_streams`).
3. **Order.** By time; a tie with different text has an unknown order and is flagged (A03.4: 102 ties).

**What is proven.** A stitched junction step is dissimilar as often as a step inside a piece (8 of 283, 2.8 %, against
2.8 %); in 253 of the 285 stitched links, S is the last snapshot of its piece (10 §1).

**What is kept apart.** Overlapping linked pieces, put in one order by time, jump between texts five times as often as
a piece does inside itself (A10.2: 15.2 % against 3.1 %). They may be one file recorded twice or two copies of it; the
data cannot tell. Identical text across streams of one developer (76 texts, A03.8) is reported, not used.

**What is flagged for DE** (section 8): merge-created steps, A-B-A returns, steps that cross a stitch, and steps whose
order is unknown.

**What the procedure does not give.** A group is not a session and not a complete record of its file: 20 % of group
steps skip stream states (A03.5), and a quarter of groups span a gap of more than a day (A03.6). Use streams.

## 5. Q3 · Can `edit_full_file` be used as the snapshot?

**Verdict: yes, for 36,262 of 37,740 snapshots (96.1 %).** For these, it is the whole file at
the snapshot's time, as far as the tests can see. Drop the rest, and do not reconstruct them (D5).

| Drop | Snapshots | Why | Evidence |
|---|---:|---|---|
| Start mid-line against a distinct neighbour | 291 | The text is a window that begins partway through a line. | A07.1 |
| Truncated at the end | 1,183 | The end of the file is missing for up to 7 states, then restored. | A07.3 |
| Truncated at the start | 29 | The mirror defect. | A07.6 |
| Any of these (25 are under two) | 1,478 | | 12 §1 |

**Blind spots, sized:**
- **Never-restored cuts** are invisible to the truncation rule. Of the 1,710 cuts of 5 or more lines at the end,
  1,049 are not restored within 7 states: real deletions, or cuts the rule cannot see (07 §4).
- **578 snapshots end mid-line against both neighbours** outside a truncation run (A07.5). 451 of them lack lines
  that follow in a neighbour, which fits a cut the rule does not catch but cannot be told from an edit. They are
  kept, and reported to DE.
- **The neighbour test misses at most 2 window streams** by each of two searches (A07.9).
- **Snapshots at the ends of a piece cannot be fully tested** (6,346 kept snapshots); steps touching them are
  flagged.
- **Window streams** (42 pieces, 07 §3) keep their snapshots that do not start mid-line; their files are large, so
  results should be shown with and without them.

**One text per snapshot** (D2). The 83 snapshots whose copies differ do so only in the redaction of one line
(A11.3b): 9 by a flip, 74 by redacting different spans. `choose_copy` keeps the copy that a neighbouring state agrees
with (57), else the one with more tags in its differing line (6), else the earliest (20). One row's outcome fields hold
a byte-order mark, which is removed (A02.14).

**Redaction** (D9). A fifth of snapshots hold a tag such as `<SECRET>`. Tags flip to their literal value and back
between snapshots: 3 steps are only a flip (A11.1) and 762 hold a flip and a real edit (A11.2). The ten tags used are
listed in notebook 11.

**Snippets** (D3). `edit_snippet` and `edit_full_snippet` are shuffled on shared rows like the outcome fields (A06.7,
A06.8) and follow no exact rule on unshared rows (A06.1–A06.6). They are not used.

## 6. Q4 · Other key questions

| Question | Answer | Evidence | Decision |
|---|---|---|---|
| What identifies a row? | (group, snapshot), after removing one group's 11 repeated pairs (one acceptance stored twice). | A02.4, A02.5 | D1 |
| Which outcome belongs to which group? | Own value from unshared rows, else elimination with the consistency pass. Never an arbitrary row. | A05.2, A05.5, A05.14 | D3, D6 |
| Is the completion text (`outcome`) usable? | Yes, resolved per group like y₀. | A04.1, A04.5 | D6 |
| What does `is_outcome` mean? | The request state of an accepted completion. Every request snapshot is marked, and 457 marks are no group's request. Rename it `is_accepted_request_state`. | A05.10, A05.11 | D8 |
| Are the snippet columns usable? | No. | A06.7, A06.8 | D3 |
| Is the order within a stream reliable? | Yes, except 102 ties with different text. Gaps under 10 s are real small edits. | A03.3, A03.4 | D4 |
| Where would sessions break? | At the gap valley, 7.15 h (6.10–8.11 h by smoothing); 6.5 % of transitions are at or above it. A DE choice. | 03 §8, A10.8 | — (flag) |
| Do streams interleave files? | Sometimes, at merge points: merge-created steps are dissimilar almost three times as often, and are undone more often the less similar they are. Flagged. | A08.1, A08.3, A08.4 | — (flag) |
| Is redaction consistent? | No. 2.3 % of changed steps hold a flip. | A11.1, A11.2 | D9 |
| What are "returns"? | A mix: capture defects undone (30 %), returns from a dissimilar text (27 %), returns across a long pause (16 %), quick corrections (3 %), unexplained (23 %). | A09.1–A09.5 | — (flag) |
| Which language strata? | The stream's 5-snapshot vote, with "unknown" as its own stratum. | A03.9–A03.11 | D10 |
| Can developers leak across splits? | Not through streams or identical text, but 84 developers in 30 clusters share file content (5 or more distinctive lines). | A03.1, A03.7, A03.12 | — (flag) |
| Do the published figures reproduce? | Counts do. One of four medians and the 1,121 empty terminal snippets do not. | A02.15, A04.9, A06.9 | — |
| Is anything imputed? | No code text. Observed y₀ texts are assigned to groups by elimination. | A05.5 | D6 |

## 7. Committed data-level decisions

They are listed in the order they apply. Notebook 12 applies D1–D10 together.

| # | Decision | Rule | Subset affected | Evidence |
|---|---|---|---|---|
| D1 | Rows | One row per (group, snapshot); the repeat group takes its earlier `outcome_timestamp`. | 1 group, 11 rows | A02.4, A02.5 |
| D2 | One text per snapshot | One row per `edit_completion_id`. For the 83 snapshots whose copies differ, the copy `choose_copy` picks. Remove the one byte-order mark. | 83 snapshots; 1 row | A02.7, A02.8, A02.14, A11.3b, A11.4 |
| D3 | Fields | Replace the per-row outcome fields by the per-group resolved y₀ and completion, with their source. Drop `edit_snippet`, `edit_full_snippet` and the per-row outcome snippets. | all rows | A05.1–A05.3, A06.7, A06.8 |
| D4 | Streams | Pieces of groups that share snapshots; stitch pieces whose request links are clean continuations; keep overlapping linked pieces apart. Order by time. | 285 links stitched, 253 kept apart; 3,265 streams | A02.16, A03.1, A10.1, A10.2 |
| D5 | Capture defects | Drop snapshots that start mid-line and snapshots truncated at their end or start (notebook 07's rules and settings). Impute nothing. | 1,478 snapshots | A07.1, A07.3, A07.6 |
| D6 | y₀ resolution | Own value; else elimination with the consistency pass; else the representative of one-line variants; else unresolved. | 4,661 / 892 / 24 / 254 | A05.5, A05.13, A05.14 |
| D7 | y₀ placement | Insert each resolved y₀ that is neither stale nor capture-defective at `outcome_timestamp`, after snapshots recorded at or before it; several in one slot by (time, group ID). | 5,377 states | A04.10, A10.3–A10.7 |
| D8 | Step labels | Label every step: AI insertion seen, AI insertion unseen, possible AI insertion, developer step (`label_steps`). Rename `is_outcome` to `is_accepted_request_state`. | all steps | A05.10, A05.11, A10.9–A10.11 |
| D9 | Redaction labels | Classify every step's change by `classify_change` with the ten tags of notebook 11 and `MIN_FIXED_CHARS` = 3. | all steps | A11.1, A11.2 |
| D10 | Language family | The stream's 5-snapshot vote; "unknown" is its own stratum. | all streams | A03.9–A03.11 |

## 8. Facts and flags for data engineering

The EDA keeps every step below and labels it; whether to exclude, split or model it is DE's choice. The sizes are
shares of the 34,234 changed developer steps of notebook 12, which also gives them by language family, size band and
window stream (12 §3).

| Flag or fact | What the EDA found | Size in notebook 12 | Evidence |
|---|---|---:|---|
| Untestable for capture | The capture tests need a distinct neighbour on each side; the ends of pieces have none. | 8,105 (23.7 %) | 12 §1 |
| From y₀ | The developer's first edit after an acceptance starts from a state the AI wrote. | 5,147 (15.0 %) | 10, 12 |
| Merge-created | Steps between snapshots that no group holds as consecutive rows are dissimilar almost three times as often (8.3 % against 3.0 %). | 2,484 (7.3 %) | A08.1 |
| Pause at or above the gap valley | The gap density has a valley at 7.15 h (6.10–8.11 h by smoothing); 6.5 % of piece transitions are at or above it. A session cut is DE's choice. | 2,252 (6.6 %) | 03 §8, A10.8, A09.4 |
| A-B-A excursions | 228 dissimilar steps are later undone. Kept steps return at about 15 % whatever their similarity, merge-created ones up to 35 %. The shape of the step out separates an undone block (deletion, insertion) from other text. | out steps 70 / 12 / 150 (deletion / insertion / other); return or inside 2,104 (6.1 %) | A08.3, A08.3b, A08.4 |
| Whitespace only | The texts are equal once all whitespace is removed. | 1,324 (3.9 %) | 12 §3 |
| Dissimilar | The dissimilar share rises with the gap, from under 1 % within a minute to a quarter or more beyond a day. `LOW_SIM` = 0.5 is a reference value. | 1,222 (3.6 %) below 0.5; 671 below 0.4; 1,746 below 0.6 | 08, 12 §3 |
| Redaction flip and real change | A tag and its literal value swap, next to a real edit. | 717 (2.1 %); 4 steps are only a flip | A11.1, A11.2 |
| Bridges a dropped snapshot | The step spans a dropped capture defect, so it holds two edits. | 713 (2.1 %) | 07, 12 §1 |
| Crosses a stitch | Junction steps fit like steps inside a piece. | 274 (0.8 %) | 10 §1 |
| Order unknown | Two snapshots with one timestamp and different texts. | 249 (0.7 %) | A03.4 |
| Ends mid-line | 578 snapshots end mid-line against both neighbours, outside truncation runs; 956 piece steps touch them. | — | A07.5 |
| Overlapping linked pieces | 253 request links join pieces that overlap in time; they are kept apart. | — | A10.1, A10.2 |
| Developer clusters | 84 developers in 30 clusters share 5 or more distinctive lines, with 22.5 % of rows. A developer split should keep each cluster on one side. | — | A03.12, 03 §9 |
| Size band | Large files keep 11.9 points less. Report results by size band, and with and without window streams. | — | A12.3 |

## 9. Data adequacy

From notebook 12. **Retention** is the share of raw changed steps that remain as changed developer steps. **Added**
steps, out of a y₀ that precedes every snapshot of its stream, have no raw counterpart and are counted apart. **The
bound** excludes every flagged step as well.

| Stratum | Raw changed steps | Developer steps (not added) | Added | Retention | Bound |
|---|---:|---:|---:|---:|---:|
| all | 33,108 | 31,077 | 3,157 | 93.9 % | 54.4 % |
| Python | 24,680 | 23,085 | 2,283 | 93.5 % | 55.3 % |
| JS/TS | 8,394 | 7,960 | 850 | 94.8 % | 51.7 % |
| below 10k characters | 26,863 | 25,816 | 2,721 | 96.1 % | 57.1 % |
| 10k characters or more | 6,245 | 5,261 | 436 | 84.2 % | 42.4 % |
| window streams | 290 | 61 | 11 | 21.0 % | 2.4 % |

- **The EDA drops 3.9 % of snapshots and no stream** (A12.1).
- **The language mix is kept** (A12.2: 1.3 points).
- **Large files keep 11.9 points less** (A12.3). Their steps bridge dropped snapshots six times as often, so capture
  defects cluster there. Window streams keep a fifth of their steps.
- **Developers:**
  - 8 of the 971 developers with a raw changed step keep none, apart from added steps (A12.4);
  - 163 developers with no raw changed step get added steps;
  - the median developer keeps 100 % (bound 40 %);
  - the top developer holds 4.5 % of raw changed steps.
- **Flags:** 47.4 % of changed developer steps carry at least one (sizes in section 8). The two largest,
  "untestable for capture" (23.7 %) and "from y₀" (15.0 %), mark the reach of a method, not a defect that was seen.
  Every other flag covers under 8 %.
- **Flags are spread over streams roughly in proportion to their size.** The 10 % of streams with the most flagged
  steps hold 52.8 % of flagged steps and 50.3 % of all changed developer steps.
- **Imputed data: none.** The y₀ states are observed texts.

## 10. Assumptions, imputation and known limits

**Assumptions that cannot be shown for all data:**

| Assumption | Where it matters | Support | If wrong |
|---|---|---|---|
| A mark (`is_outcome`) that is no group's request is the request state of an acceptance not in the data | "possible AI insertion" | Every linked request is marked (A05.10); steps out of these marks look like AI steps (A10.9) | some of the 463 "possible AI insertion" steps (1.2 % of steps) are developer steps |
| A step with a flip and a real change holds a line the developer did not edit | the redaction flag (717 steps) | A tag can hide any text, so a real edit of a hidden value also counts | the flag is an upper bound |
| A `user_id` is one developer | developer strata and splits | An opaque key in 4 formats (A02.2) | one person with two IDs; 84 developers in 30 clusters share content (A03.12) |
| The timestamp order is the true order | every step | Ties are rare (A03.4, A10.3) | 249 tie steps are flagged; 15 events are placed by convention |
| The representative y₀ of 24 groups is their own | y₀ placement | The variants differ by one line | one line wrong in 24 y₀ states |
| A snapshot that passes the capture tests is the whole file | every kept snapshot | The tests see windows and restored cuts | cuts never restored, and the 6,346 snapshots at the ends of pieces, are not tested |

**Imputation.** No code text is imputed or reconstructed. Dropped snapshots stay dropped. The only inference assigns
observed y₀ texts to their groups by elimination (892 groups). The rule returns the known value for 99.8 % of tests
(A05.5: 16 misses in 9,155), and recovered y₀ match S plus the completion as often as own ones (A05.13). y₀ is not
rebuilt from S and the completion for groups whose y₀ is unresolved: y₀ equals S plus the completion for 96.2 % of
testable groups, not all (A04.10), so that would be imputation.

**Known limits and work left out:**
- **Notebooks 03–09 and 11 study pieces; notebooks 10 and 12 stitch them.** Stitching adds 283 junction steps, which
  fit like steps inside a piece (10 §1), so the piece-level rates of 03–09 and 11 carry over.
- **No scan for unredacted personal data.** Tag-to-literal flips show that redaction missed some values (11). This
  is a privacy review, not a data-quality blocker.
- **Questions that need reading code:** whether a return is a deliberate revert or retyping; whether a dissimilar
  step is a sibling file or one rewritten file (08, 09).
- **The meaning of a snapshot ID that is not a group ID** beyond being a snapshot key.
- **Not covered:** DE's choices (sessions, cuts, collapsing, targets, splits) and the LLM labels (run_0001 leads
  8–9).

## 11. Index

| Notebook | One line | Key assumptions |
|---|---|---|
| [02 Schema and keys](02_schema_and_keys.md) | Columns, keys, entities, encoding, request links, published counts | A02.1–A02.16 |
| [03 Groups and streams](03_groups_and_streams.md) | Pieces, order, gaps and the gap valley, content shared across developers, language family | A03.1–A03.12 |
| [04 Outcome fields](04_outcome_fields.md) | y₀ is the request state with the completion inserted; own outcome per group | A04.1–A04.11 |
| [05 Cross-group outcomes](05_cross_group_outcomes.md) | Outcome fields are dealt at random on shared rows; recovery by elimination; `is_outcome` as the request state | A05.1–A05.14 |
| [06 Edit snippets](06_edit_snippets.md) | What the snippets are; shuffled on shared rows | A06.1–A06.9 |
| [07 Full-file windows](07_full_file_windows.md) | Windows, truncation at the end and start, sensitivity, missed windows | A07.1–A07.9 |
| [08 File identity](08_file_identity.md) | Merge points, signatures, A-B-A returns by shape, the y₀ witness | A08.1–A08.6 |
| [09 Returns](09_returns.md) | What clear returns are, with sensitivity | A09.1–A09.5 |
| [10 Completion events](10_completion_events.md) | Stitching, placement of y₀, step labels | A10.1–A10.11 |
| [11 Redaction](11_redaction.md) | Redaction flips; one text per snapshot | A11.1–A11.4 |
| [12 Cleaning funnel](12_cleaning_funnel.md) | The EDA's cleaning together; flag sizes by stratum | A12.1–A12.4 |

**Leads credited.** These ideas came from the exploratory round of data engineering, which is to be archived. The
EDA measured each from the raw data; none is used as evidence:
- joining groups that share snapshots into streams, and the excess of dissimilar steps where groups are joined;
- a session cut at a valley of the gap distribution;
- snapshots that lose their end and get it back;
- one-line copy variants read as redaction differences, and a list of eight redaction tags;
- formatting-only states, measured here as whitespace-only steps;
- a near-return margin to tag rollbacks, and a "return present" stratum;
- a similarity of 0.5 for a dissimilar step, and a margin of 0.05 for a clear return.

Leads 1–7 of `run_0001.md` §5 (branch `feat/llm-trajectory-analysis`) are credited in the notebooks that test them.

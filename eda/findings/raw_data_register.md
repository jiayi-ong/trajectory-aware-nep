# Raw data register: what data engineering must know about the raw DECODE data

Date: 2026-12-11. Dataset version `881621221ba0…` (two Parquet files, 53,614 rows). All developers were read,
including those that DE 01 puts in its test split. No rule in notebooks 02–09 was tuned to a score.

This register collects every assumption that notebooks 02–09 test. Each is tested in code and saved as
`results/NN_<topic>_assumptions.csv`. The register groups them by the data-engineering decision they inform, and adds
what DE should do. The numbers are copied from those tables. The notebook and its findings file hold the method and
the reasoning.

**Status rule** (`nep_eda.results.assumption_status`, the same in every notebook):
- **holds**: no exception;
- **holds with exceptions**: exceptions below 1 % of the cases;
- **fails**: 1 % or more;
- **cannot test**: no cases.

A comparison between two groups counts the excess over the reference rate as exceptions (notebook 08 §6).

## The ten things that matter most

1. **The outcome fields of a shared row belong to another group most of the time** (A05.2, 61.7 %). On a shared
   snapshot, each field's copies are the holders' own values, dealt at random and independently per field (A05.1,
   A05.3). Read a group's outcome only from its unshared rows (`nep_eda.outcomes.own_outcomes`), and recover the rest
   by elimination (notebook 05 §5).
2. **The edit snippets of a shared row are dealt the same way** (A06.7, A06.8). Do not use raw snippets on shared
   rows (46 % of rows).
3. **`outcome_full_file` is y₀, the file just after the completion was accepted**, and it is never the first snapshot
   (A04.8: S0 = y₀ in 2 of 4,661 groups). Prepend y₀ as state 0.
4. **`is_outcome` marks the state just before some completion was accepted**, not the group's completion (A02.10,
   A05.7–A05.9). Rename it and use it to place AI insertions inside streams.
5. **About 20 % of groups have no unshared row** (A04.4). Their outcome is recoverable for about 77 % of them (A05.6);
   262 groups (4.5 %) stay unknown.
6. **Some "full files" are windows** (A07.1, 290 snapshots in about 40 large-file streams), and **cut tails** are a
   separate defect (A07.3, A07.4). About 4 % of stream transitions show edits that never happened (A07.5 and
   notebook 07 §5).
7. **Merge points interleave files more often than group-kept steps** (A08.1, A08.4). A third of merge-created
   dissimilar steps return to the earlier file. Flag A-B-A excursions.
8. **Clear returns are a mix:** a quarter are capture faults, a quarter excursions to another text, a sixth cross a
   session, and at most a quarter can be reverts (A09.1–A09.4).
9. **A group is not a session and not a complete record of its file.** 20 % of group steps skip stream states
   (A03.5), and 24.6 % of groups span a gap of more than a day (A03.6).
10. **The capture rule (snapshots at least 10 s apart) was not applied everywhere** (A03.3, 5.8 % of transitions). 102
    ties with different text have an arbitrary order (A03.4).

## Register by decision

### Keys, IDs and text normalization (DE 01, normalization)

| ID | Assumption | Status | Measured | What DE should do |
|---|---|---|---|---|
| A02.1 | IDs are never null, blank or a missing-value string | holds | 0 / 160,842 | Nothing. |
| A02.2 | Every developer ID has one format | fails | 43 / 1,141 developers (4 formats) | Treat `user_id` as an opaque key; never parse it. |
| A02.5 | (group, snapshot) identifies a row | holds with exceptions | 1 group (11 repeated pairs) | Deduplicate on (group, snapshot); the repeats differ only in `outcome_timestamp`. |
| A02.6 | A group has one completion model | holds | 0 / 5,831 | Model is a group attribute. |
| A02.11 | The model column holds exactly the paper's 20 identifiers | holds | 20 / 20 | Nothing. |
| A02.12 | Code text uses LF line endings only | holds | 0 / 367,495 texts | No CRLF normalization needed. |
| A02.13 | LF is the only line break in code text | holds | 0 / 367,495 | `split_lines` and `splitlines` agree on this data. |
| A02.14 | Code text has no control characters or byte-order mark | holds with exceptions | 4 texts (one row's BOM) | Strip the BOM in that row. |
| A02.15 | Raw counts equal the published counts | holds | 7 / 7 | Nothing. |

### Groups, streams and ordering (DE 01, DE 03)

| ID | Assumption | Status | Measured | What DE should do |
|---|---|---|---|---|
| A02.3 | Every snapshot is recorded after its group's outcome | holds | 0 / 53,614 | Nothing. |
| A02.4 | `outcome_timestamp` is constant within a group | holds with exceptions | 1 / 5,831 | Take the earliest. |
| A02.7 | Copies of a shared snapshot carry the same file text | holds with exceptions | 83 / 9,057 | Keep one copy by a fixed rule (DE 01 does). |
| A02.8 | Copies agree in timestamp, flag and developer | holds | 0 / 27,171 | A shared ID is one observation. |
| A03.1 | Groups that share a snapshot belong to one developer | holds | 0 / 7,422 pairs | Streams are valid split units. |
| A03.2 | Every text conflict between copies is one changed line | holds | 83 / 83 | Treat as one-line variants (also A05.1's exceptions). |
| A03.3 | Consecutive stream snapshots are at least 10 s apart | fails | 1,974 / 34,194 | Collapse exact repeats; flag 1–9 s gaps. |
| A03.4 | A tie (0 s gap) repeats the previous snapshot exactly | fails | 102 / 1,366 | Treat the order of the 102 as unknown. |
| A03.5 | A group transition is one step of its stream | fails | 9,668 / 47,772 | Map group transitions to stream intervals. |
| A03.6 | No gap inside a group exceeds 24 h | fails | 2,667 / 47,772 transitions | Use DE 01's session cut; never treat a group as a session. |
| A03.7 | Identical file text never crosses developers | holds | 0 / 1,439 texts | No cross-developer leakage through text. |
| A03.8 | Identical file text never crosses streams | fails | 76 / 1,439 | Expect continuation links between streams of one developer. |

### Language family (DE 02, strata)

| ID | Assumption | Status | Measured | What DE should do |
|---|---|---|---|---|
| A03.9 | The 5-snapshot vote equals the all-snapshot vote | holds with exceptions | 6 / 3,546 streams | Use the cheap vote. |
| A03.10 | Python share within 1 point of the published 75.33 % | holds | 74.59 % | Family is fit for strata. |
| A03.11 | Every stream gets a family | holds with exceptions | 28 / 3,546 unknown | Keep "unknown" as its own stratum or drop it (72 rows). |

### Outcome fields and y₀ (DE 01, prompt)

| ID | Assumption | Status | Measured | What DE should do |
|---|---|---|---|---|
| A02.9 | Outcome fields are constant within a group | fails | 2,824 / 5,831 groups | Resolve the outcome per group (next rows). |
| A04.1 | On unshared rows, `outcome` lies inside `outcome_full_file` | fails | 619 / 28,694 | Mark the 2.2 % where the completion is not found verbatim. |
| A04.2 | On shared rows, `outcome` lies inside `outcome_full_file` | fails | 14,303 / 24,919 | Shared rows carry other groups' values (A05.2). |
| A04.3 | Own `outcome_snippet` equals `outcome_full_snippet` | holds with exceptions | 2 / 28,694 | Keep one snippet field. |
| A04.4 | Every group has a unique own outcome | fails | 1,170 / 5,831 | Recover by elimination (A05.5–A05.6), or mark unknown. |
| A04.5 | The completion text occurs exactly once in y₀ | fails | 524 / 4,661 | Use the snippet to locate it when it repeats (9.1 %); mark it absent (2.2 %). |
| A04.6 | y₀ is the previous state with the completion inserted | fails | 278 / 1,089 (exact in 93.6 % under 10 s) | y₀ is the post-acceptance state; the misses are edits between P and acceptance. |
| A04.7 | The change from the previous state to y₀ contains the completion | fails | 50 / 1,089 | As above. |
| A04.8 | The first snapshot S0 equals y₀ | fails | 4,659 / 4,661 | **Prepend y₀ as state 0.** |
| A05.1 | Copies of each field are a permutation of the holders' own values | holds with exceptions | 7 / 4,117 snapshots (one-line variants) | The basis of the recovery rule. |
| A05.2 | A shared row carries its own group's y₀ | fails | 10,349 / 16,772 | **Never read the outcome from an arbitrary row.** |
| A05.3 | A shared copy's four fields come from one holder | fails | 2,985 / 3,391 two-holder snapshots | Never take a shared row's fields as one tuple. |
| A05.4 | A non-own y₀ is another holder's own y₀ | holds with exceptions | 6 / 7,017 testable copies | Lead 1 (d) answered. |
| A05.5 | Elimination returns the hidden own y₀ | holds with exceptions | 16 / 9,155 | Use the rule. |
| A05.6 | Every group without an own y₀ can be recovered | fails | 272 / 1,170 | Mark 262 unknown and 10 conflicting. |

### `is_outcome` (DE 01)

| ID | Assumption | Status | Measured | What DE should do |
|---|---|---|---|---|
| A02.10 | Every group has a flagged snapshot | fails | 3,167 / 5,831 without one | Do not read it as the group's completion. |
| A05.7 | A marked snapshot equals another group's y₀ | fails | 2,726 / 2,727 | Lead 5's hypothesis fails as stated. |
| A05.8 | A marked snapshot is the next completion's y₀ without the completion | fails | 173 / 1,012 (82.9 % hold) | Read the flag as "pre-completion state". |
| A05.9 | The previous state of every exactly inserted completion is marked | fails | 40 / 811 (95.1 % marked) | The flag covers most completions in the data. |

### Edit snippets (DE 01, DE 03)

| ID | Assumption | Status | Measured | What DE should do |
|---|---|---|---|---|
| A06.1 | EF is a block of whole lines of its snapshot | fails | 593 / 25,960 (absent, not cut) | EF is a region, cut out verbatim. |
| A06.2 | ES is a verbatim substring of its snapshot | fails | 7,895 / 25,960 | Store ES as a list of lines. |
| A06.3 | Every ES line is an EF line | fails | 270 / 25,960 | Nearly holds (99.0 %). |
| A06.4 | ES is exactly the changed lines of EF vs the own `outcome_snippet` | fails | 6,598 / 25,960 (74.6 % exact) | ES can be recomputed for about 75 %. |
| A06.5 | ES is made of whole changed hunks | fails | 4,168 / 25,960 | DECODE kept some changed lines only. |
| A06.6 | EF is the completion region carried from y₀ or the previous snapshot | fails | 2,804 / 18,809 | EF can be recomputed for about 85 %. |
| A06.7 | A shared row's EF belongs to its own group | fails | 2,137 / 2,655 | **Do not use snippets on shared rows.** |
| A06.8 | A copy's ES goes with its own copy's EF | fails | 1,575 / 5,286 | ES and EF are dealt independently. |
| A06.9 | Some raw reading reproduces the published 1,121 empty terminal snippets | fails | 0 of 5 readings | Define and report our own rule. |

### Capture defects: windows and cut tails (DE 02, DE 03–05)

| ID | Assumption | Status | Measured | What DE should do |
|---|---|---|---|---|
| A07.1 | No snapshot starts mid-line relative to a neighbour | holds with exceptions | 290 / 37,740 | **Add a window flag** (`nep_eda.capture.starts_mid_line`). |
| A07.2 | Window streams vary in length like large ordinary files | fails | 40 / 41 steadier | Windows have a near-constant size per stream. |
| A07.3 | No inner snapshot is a cut tail | fails | 546 / 31,411 | Keep DE 02's cut-tail flag (reproduced to within 7 %). |
| A07.4 | Cut tails and windows are the same defect | fails | 0 overlap | Two rules, not one. |
| A07.5 | Every transition compares texts with the same window start | fails | 359 / 34,194 | Do not diff across a moved window. |
| A07.6 | y₀ and S0 have the same window start | fails | 74 / 4,661 | Exclude or trim y₀ → S0 for these groups. |

### File identity (DE 01, next-edit targets)

| ID | Assumption | Status | Measured | What DE should do |
|---|---|---|---|---|
| A08.1 | Merge-created transitions are no more dissimilar than kept ones | fails | excess 197 / 3,841 | Flag merge-created dissimilar steps. |
| A08.2 | Consecutive snapshots share a top-level name | fails | 451 / 31,968 | Do not use name signatures to detect switches. |
| A08.3 | A stream never returns to an earlier file after a dissimilar step | holds with exceptions | 242 / 32,761 | **Flag A-B-A excursions** and exclude their steps as targets. |
| A08.4 | Merge-created transitions have no more A-B-A returns | fails | excess 89 / 3,841 | As above. |
| A08.5 | No group holds a foreign snapshot between two of its own | holds with exceptions | 62 / 36,678 | Nothing beyond A08.3. |
| A08.6 | JS/TS steps are dissimilar more often than Python ones | fails | Python is higher | Lead 2 (d) rejected. |

### Returns (DE 04, DE 06, DE 07)

| ID | Assumption | Status | Measured | What DE should do |
|---|---|---|---|---|
| A09.1 | Clear returns are one kind of event | fails | 1,940 / 2,630 in classes 1–4 | Classify before using "return present" or a rollback tag. |
| A09.2 | No clear return comes from a capture fault | fails | 701 / 2,630 | Apply notebook 07's flags first. |
| A09.3 | A clear return stays within one file | fails | 707 / 2,630 | Apply notebook 08's A-B-A flag first. |
| A09.4 | A clear return stays within one session | fails | 446 / 2,630 | DE 04's within-session margin already excludes these. |
| A09.5 | A clear return restores an earlier state exactly | fails | 2,625 / 2,630 | The margin measures "closer to", not "back to". |

### Published figures (documentation)

| ID | Assumption | Status | Measured | What DE should do |
|---|---|---|---|---|
| A04.9 | Each published median is reproduced by a raw field | fails | 1 of 4 not reproduced (Levenshtein 329) | Re-compute figures from own values; cite the definition used. |

Also from notebook 04 §7: "97 characters" matches the median over distinct `outcome` texts, and "2,949" matches the
last-row file minus outcome. The paper probably computed these on rows as stored, which include shuffled values.

## Not covered here

- Redaction (lead 3), the LLM labels (leads 8–9), and DE's own design choices (split, session cut, collapse rules).
- Questions that need reading code text: design reverts against retyping, and sibling files against one rewritten
  file.
- The cause of the one-line variants (A02.7, A03.2, the exceptions in A05.1). DE 01 reads them as redaction
  differences.

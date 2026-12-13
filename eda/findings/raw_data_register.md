# Raw data register: what the EDA found about the raw DECODE data

Date: 2026-12-13. Dataset version `881621221ba0…` (two Parquet files, 53,614 rows). All developers were read; no split
is applied. No rule in notebooks 02–12 was tuned to a score.

This register collects every assumption that notebooks 02–12 test. Each is tested in code and saved as
`results/NN_<topic>_assumptions.csv`; the tables below are copied from those files. The register groups the
assumptions by topic and states what each implies: a data-level decision of the EDA (D1–D10), or a fact or flag for
data engineering (DE). The notebook and its findings file hold the method and the reasoning. The verdicts and the
decisions are in [`consolidated_findings_and_decisions.md`](consolidated_findings_and_decisions.md).

**Status rule** (`nep_eda.results.assumption_status`, the same in every notebook):
- **holds**: no exception;
- **holds with exceptions**: exceptions below 1 % of the cases;
- **fails**: 1 % or more;
- **cannot test**: no cases.

**Reading the counts.** "Exceptions / cases" is the count of cases that break the assumption over the cases tested.
A comparison between two groups counts the excess over the reference rate as exceptions (notebook 08 §6). An
assumption about one number (cases = 1) reads "within the limit" or "over the limit"; the number is in its notebook.

## The ten things that matter most

1. **The outcome fields of a shared row belong to another group most of the time** (A05.2, 61.7 %). On a shared
   snapshot, each field's copies are the holders' own values, dealt at random and independently per field (A05.1,
   A05.3). Read a group's y₀ from its unshared rows, and recover the rest by elimination (A05.5) with a consistency
   pass (A05.14). 95.6 % of groups get a y₀ (notebook 10).
2. **A snapshot whose ID is a group's ID is that completion's request state S** (A02.16, A05.10). y₀ is S with the
   completion inserted (A04.10). `is_outcome` marks request states: rename it `is_accepted_request_state`.
3. **y₀ is a state of its own, not the group's first snapshot** (A04.8): the file just after the acceptance, before
   the developer's next edit. Insert it at the acceptance, unless it is stale (A10.4) or differs in capture from a
   kept neighbour (notebook 12). It fits its place as well as an ordinary snapshot (A10.5).
4. **Request links join pieces.** Stitch the 285 whose pieces follow one another in time; keep the 253 whose pieces
   overlap apart (A10.1, A10.2).
5. **The edit snippets of a shared row are dealt the same way as the outcome fields** (A06.7, A06.8). Drop the
   snippet columns.
6. **Some "full files" are windows or truncated captures** (A07.1, A07.3, A07.6). Drop the snapshots that start
   mid-line, or are cut mid-line and restored; impute nothing. Cuts never restored, cuts at a line end and the ends of
   pieces stay blind spots.
7. **Redaction is inconsistent along a file's history.** A fifth of snapshots hold a tag, and 762 changed steps hold a
   flip between a tag and its literal value together with a real edit (A11.2). The copies of a snapshot differ only in
   one line's redaction (A11.3b).
8. **Streams are sound units** (A03.1, A03.7) **but not always one file.** Merge points add dissimilar steps (A08.1),
   A-B-A excursions exist (A08.3), and clear returns are a mix of events (A09.1). These are flagged for DE.
9. **A group is not a session and not a complete record of its file** (A03.5, A03.6). The gap density has a valley at
   7.15 h (notebook 03); where to cut sessions is DE's choice.
10. **84 developers in 30 clusters share file content** (A03.12). A developer split should keep each cluster on one
    side.

## Register by topic

### Keys, IDs and text

| ID | Assumption | Status | Exceptions / cases | Informs | Implication |
|---|---|---|---|---|---|
| A02.1 | IDs are never null, blank or a missing-value string | holds | 0 / 160,842 | all steps | Nothing. |
| A02.2 | All developer IDs share one format | fails | 43 / 1,141 | splits (for DE) | Treat `user_id` as an opaque key; do not read meaning into its format. |
| A02.3 | Every snapshot is recorded after its group's outcome | holds | 0 / 53,614 | ordering | Nothing. |
| A02.4 | outcome_timestamp is constant within a group | holds with exceptions | 1 / 5,831 | keys | One acceptance stored twice: take the earlier `outcome_timestamp` (D1). |
| A02.5 | (group, snapshot) identifies a row | holds with exceptions | 1 / 5,831 | keys | Deduplicate on (group, snapshot) (D1). |
| A02.6 | A group has one completion model | holds | 0 / 5,831 | keys | Nothing. |
| A02.7 | Copies of a shared snapshot carry the same file text | holds with exceptions | 83 / 9,057 | observation table | Keep one text per snapshot, chosen by `choose_copy` (D2). |
| A02.8 | Copies of a shared snapshot carry the same timestamp, flag and developer | holds | 0 / 27,171 | observation table | Keep one row per snapshot (D2). |
| A02.11 | The model column holds exactly the paper's 20 identifiers | holds | 0 / 20 | none | Nothing. |
| A02.12 | Code text uses LF line endings only | holds | 0 / 367,495 | normalization | Nothing. |
| A02.13 | LF is the only line break in code text | holds | 0 / 367,495 | diffs (split_lines vs splitlines) | Nothing. |
| A02.14 | Code text has no control characters or byte-order mark | holds with exceptions | 4 / 367,495 | normalization | Remove the one byte-order mark, in one row's outcome fields (D2). |
| A03.2 | Every text difference between copies of a snapshot is one changed line (two texts) | holds | 0 / 83 | copy choice (notebook 11) | The copies of a snapshot differ in one line (D2). |

### Groups, streams, ordering and gaps

| ID | Assumption | Status | Exceptions / cases | Informs | Implication |
|---|---|---|---|---|---|
| A02.16 | A snapshot whose ID is a group ID is that group's developer's, recorded at or before its acceptance | holds | 0 / 2,270 | stream forming; y0 | Request links are evidence for stream forming and for y₀ (D4, D7). |
| A03.1 | Groups that share a snapshot belong to one developer | holds | 0 / 7,422 | stream forming; splits (for DE) | Streams never cross developers: valid units. |
| A03.3 | Consecutive stream snapshots are at least 10 s apart (capture rule) | fails | 1,974 / 34,194 | capture defects; ordering | Gaps under 10 s are real small edits; keep them. |
| A03.4 | A tie (0 s gap) repeats the previous snapshot exactly | fails | 102 / 1,366 | ordering; repeats (for DE) | Flag steps whose order is unknown (ties with different text), for DE. |
| A03.5 | A group transition is one step of its stream | fails | 9,668 / 47,772 | group vs stream steps; targets (for DE) | Use stream steps, not group steps. |
| A03.6 | No gap inside a group exceeds 24 h | fails | 2,667 / 47,772 | sessions (for DE) | A group is not a session. Sessions are DE's choice; the gap valley (6–8 h) is where the data breaks. |
| A03.7 | Identical file text never crosses developers | holds | 0 / 1,439 | splits (for DE) | Nothing. |
| A03.8 | Identical file text never crosses streams | fails | 76 / 1,439 | stream forming | Report identical text across streams of one developer; do not join streams on it. |
| A03.12 | No two developers share 5 or more distinctive file lines | fails | 84 / 1,141 | splits (for DE) | For splits (DE): keep each developer cluster on one side (84 developers in 30 clusters). |
| A10.1 | Every request link across pieces joins pieces whose time spans do not overlap | fails | 253 / 538 | stream forming | Stitch only clean continuations (285 links); keep the 253 overlapping links apart (D4). |
| A10.2 | Joined by time, overlapping linked pieces give steps no more dissimilar than steps inside a piece | fails | 83 / 693 | stream forming (keep apart) | Overlapping linked pieces jump between texts five times as often: keep them apart (D4). |
| A10.3 | No acceptance shares its timestamp with a snapshot of its stream | holds with exceptions | 15 / 5,831 | ordering of y0 | Ties go before the acceptance; 11 of the 15 tied snapshots are the request itself (D7). |
| A10.8 | The gap from each acceptance to the next snapshot is below the gap valley (7.15 h) | fails | 385 / 5,831 | sessions (for DE) | For sessions (DE): 385 steps out of y₀ span the gap valley. |

### Language family

| ID | Assumption | Status | Exceptions / cases | Informs | Implication |
|---|---|---|---|---|---|
| A03.9 | The stream family from 5 evenly spaced snapshots equals the family from all | holds with exceptions | 6 / 3,546 | language strata | The 5-snapshot vote is a faithful stand-in (D10). |
| A03.10 | The Python share of rows is within 1 point of the published 75.33 % | holds | within the limit | language strata | Nothing. |
| A03.11 | Every stream gets a language family | holds with exceptions | 28 / 3,546 | language strata | The 28 "unknown" streams form their own stratum (D10). |

### Outcome fields and y₀

| ID | Assumption | Status | Exceptions / cases | Informs | Implication |
|---|---|---|---|---|---|
| A02.9 | The outcome fields are constant within a group | fails | 2,824 / 5,831 | outcome fields; lead 1 (notebooks 04-05) | Resolve the outcome fields per group (D3, D6). |
| A04.1 | On unshared rows, outcome lies inside outcome_full_file | fails | 619 / 28,694 | y0 | On unshared rows the completion is in y₀ almost always; resolve per group (D6). |
| A04.2 | On shared rows, outcome lies inside outcome_full_file | fails | 14,303 / 24,919 | outcome fields; notebook 05 | Shared rows' outcome fields belong to other groups (notebook 05). |
| A04.3 | On unshared rows, outcome_snippet equals outcome_full_snippet | holds with exceptions | 2 / 28,694 | outcome fields | Nothing. |
| A04.4 | Every group has a unique own outcome | fails | 1,170 / 5,831 | y0 (recovery, notebook 05) | 1,170 groups need recovery or a representative (D6). |
| A04.5 | The completion text occurs exactly once in y0 | fails | 524 / 4,661 | y0 (locating the completion) | Text search locates the completion in 88.8 % of y₀; use the snippet for repeats, and mark the absent ones. |
| A04.6 | y0 is the previous recorded state P with the completion inserted (or equal to it) | fails | 278 / 1,089 | y0 | Compare y₀ with the request snapshot S, not with P (A04.10). |
| A04.7 | The change from the previous recorded state to y0 contains the completion | fails | 50 / 1,089 | y0 | As A04.6. |
| A04.8 | The first snapshot S0 equals y0 | fails | 4,659 / 4,661 | y0 as state 0 | y₀ is not the group's first snapshot; insert it as a state of its own (D7). |
| A04.10 | Without a changed snapshot between S and the acceptance, y0 is S with the completion inserted (or S) | fails | 51 / 1,348 | y0 | y₀ is S with the completion inserted (96.2 %); this is what y₀ means. |
| A04.11 | No changed snapshot lies between S and the acceptance | fails | 49 / 1,397 | y0 (stale) | A stale y₀ is a text the file never had: do not insert it (D7). |
| A05.1 | On a shared snapshot whose holders all have an own value, each field's copies are a permutation of those values | holds with exceptions | 7 / 4,117 | outcome fields | Recover by elimination (D6). |
| A05.2 | A shared row carries its own group's outcome_full_file | fails | 10,349 / 16,772 | outcome fields | Never read y₀ from an arbitrary row (D3, D6). |
| A05.3 | The four outcome fields of a shared copy come from the same holder | fails | 2,985 / 3,391 | outcome fields | Recover each outcome field separately (D6). |
| A05.4 | A non-own y0 on a shared copy is the own y0 of another holder of the snapshot | holds with exceptions | 6 / 7,017 | lead 1 (d) | Nothing; supports elimination. |
| A05.5 | Elimination returns the hidden own y0 | holds with exceptions | 16 / 9,155 | y0 (recovery) | Elimination is reliable (D6). |
| A05.6 | Every group without an own y0 can be recovered by elimination | fails | 278 / 1,170 | y0 (unknown) | Groups left unknown get no y₀ state (D7). |
| A05.12 | Every acceptance has its request snapshot in the data | fails | 3,561 / 5,831 | y0; stream forming | Most acceptances have no request snapshot; their y₀ rests on own values and elimination. |
| A05.13 | A recovered y0 is its request snapshot S with the completion inserted (or S) | fails | 23 / 766 | y0 (recovery) | Recovered y₀ match S plus the completion about as often as own ones (D6). |
| A05.14 | No recovered y0 is contradicted by a shared snapshot | holds with exceptions | 6 / 898 | y0 (recovery) | The 6 contradicted recoveries are not used (D6). |
| A10.4 | The request state is unchanged until the acceptance (no stale y0) | fails | 111 / 2,017 | y0 (stale) | Do not insert stale y₀ (D7); the step across them is "AI insertion unseen" (D8). |
| A10.5 | y0 is no more dissimilar from the next snapshot N than kept steps of the same gap | holds with exceptions | 14 / 5,469 | y0 as a state | y₀ fits its place: insert it (D7). |
| A10.6 | An inserted y0 shows no capture difference against P and N | fails | 92 / 5,469 | capture defects (y0) | A capture difference does not say which side is defective; notebook 12 repeats the check against kept snapshots and does not insert the y₀ that still differ (D7). |
| A10.7 | Consecutive acceptances in one slot are no more dissimilar than kept steps of the same gap | holds | 0 / 192 | several y0 in a row | Several y₀ in one slot form a chain; y₀ → y₀ is "AI insertion seen" (D8). |

### `is_outcome` and step labels

| ID | Assumption | Status | Exceptions / cases | Informs | Implication |
|---|---|---|---|---|---|
| A02.10 | Every group has a snapshot flagged as the AI completion | fails | 3,167 / 5,831 | lead 5 (notebook 05) | The mark is not the group's own completion (A05.10). |
| A05.7 | A marked snapshot equals another group's y0 | fails | 2,726 / 2,727 | lead 5 | A mark is not another group's y₀. |
| A05.8 | A marked snapshot is the next completion's y0 without the completion | fails | 173 / 1,012 | lead 5 | Supporting test; the link test (A05.10, A05.11) is primary. |
| A05.9 | The previous state P of every exactly inserted completion is marked | fails | 40 / 811 | lead 5 | Supporting test; the link test (A05.10, A05.11) is primary. |
| A05.10 | Every request snapshot is marked | holds | 0 / 2,270 | step labels | The mark is the request state of an accepted completion: rename `is_outcome` to `is_accepted_request_state` (D8). |
| A05.11 | Every marked snapshot is a request snapshot | fails | 457 / 2,727 | step labels | Steps out of the 457 marks with no group are "possible AI insertion" (D8). |
| A10.9 | Steps out of a marked snapshot that is no group's request look like ordinary developer steps | fails | 22 / 260 | step labels | They hold more pure insertions than ordinary steps, but so do steps typed right after a request (A10.11): the label rests on the mark's meaning (A05.10), not on this profile (D8). |
| A10.10 | Steps out of a request whose acceptance lies in another stream look like ordinary developer steps | holds | 0 / 182 | step labels | The label of steps out of requests in overlapping pieces rests on the mark (D8). |
| A10.11 | Steps out of a request whose acceptance comes later in the same stream look like ordinary developer steps | fails | 7 / 98 | step labels | Steps typed while the request waited are small (median 1 line added); they are developer steps, since the acceptance is placed after them (D8). |

### Edit snippets

| ID | Assumption | Status | Exceptions / cases | Informs | Implication |
|---|---|---|---|---|---|
| A06.1 | EF is a block of whole lines of its snapshot (unshared rows) | fails | 593 / 25,960 | snippets (locating) | No exact rule locates the snippets: do not use them (D3). |
| A06.2 | ES is a verbatim substring of its snapshot (unshared rows) | fails | 7,895 / 25,960 | snippets (locating) | As A06.1. |
| A06.3 | Every line of ES is a line of EF (unshared rows) | fails | 270 / 25,960 | snippets | As A06.1. |
| A06.4 | ES is exactly the lines of EF changed relative to the own outcome_snippet | fails | 6,598 / 25,960 | lead 6; snippets (recomputing ES) | As A06.1. |
| A06.5 | ES is made of whole changed hunks of EF | fails | 4,168 / 25,960 | lead 6 | As A06.1. |
| A06.6 | EF is the completion region carried from y0 or from the previous snapshot | fails | 2,804 / 18,809 | snippets (recomputing EF) | As A06.1. |
| A06.7 | A shared row's EF belongs to its own group | fails | 2,137 / 2,655 | snippets on shared rows | Snippets are shuffled on shared rows: drop the snippet columns (D3). |
| A06.8 | A copy's ES lines are found in its own copy's EF rather than only in the other copy's | fails | 1,575 / 5,286 | snippets on shared rows | As A06.7. |

### Capture defects: windows and truncation

| ID | Assumption | Status | Exceptions / cases | Informs | Implication |
|---|---|---|---|---|---|
| A07.1 | edit_full_file is the whole file: no snapshot starts mid-line relative to a distinct neighbour | holds with exceptions | 291 / 37,740 | capture defects | Drop snapshots that start mid-line (D5). |
| A07.2 | Window streams vary in length as much as large ordinary streams | fails | 36 / 39 | documentation (window mechanism) | Documentation: a window keeps a nearly constant size. |
| A07.3 | No inner snapshot is truncated at its end and restored within 7 states | fails | 974 / 31,339 | capture defects | Drop snapshots cut mid-line and restored (D5); restored cuts at a line end stay as edits. |
| A07.4 | A snapshot truncated at its end also starts mid-line (one defect, not two) | fails | 969 / 974 | capture defects | Truncation and windows are separate defects; test both (D5). |
| A07.5 | No inner snapshot ends mid-line against both distinct neighbours outside a truncation run | fails | 598 / 31,339 | capture defects (flag for DE) | Flag the 598 snapshots that end mid-line against both neighbours, for DE. |
| A07.6 | No inner snapshot is truncated at its start and restored within 7 states | holds with exceptions | 9 / 31,339 | capture defects | Drop snapshots truncated at the start (D5). |
| A07.7 | Every stream step compares two texts with the same window start and no truncation | fails | 1,805 / 34,194 | diffs (for DE) | The drops of D5 remove these steps' false changes. |
| A07.8 | y0 and S0 have the same window start | fails | 74 / 4,661 | y0 | Either side may be the window; notebook 12 checks y₀ against kept snapshots (A10.6, D7). |
| A07.9 | The neighbour test finds every window stream: no other stream has most snapshots with an aligned start | holds with exceptions | 2 / 2,732 | capture defects (window streams) | The neighbour test misses at most 2 window streams. |

### File identity

| ID | Assumption | Status | Exceptions / cases | Informs | Implication |
|---|---|---|---|---|---|
| A08.1 | Merge-created transitions are dissimilar no more often than kept ones (clean transitions) | fails | 211 / 3,753 | stream forming (merge points) | Flag merge-created steps, for DE. |
| A08.2 | Consecutive stream snapshots share at least one top-level name | fails | 460 / 31,605 | documentation (weak evidence of identity) | Do not use top-level names as evidence of file identity. |
| A08.3 | A dissimilar step is never followed by a return to the text before it | fails | 278 / 1,269 | A-B-A (flag for DE) | Flag A-B-A returns with the shape of the step out, for DE. |
| A08.3b | A dissimilar step that is later undone is a deletion or an insertion (one file), not other text | fails | 191 / 278 | A-B-A (flag for DE) | Most merge-point returns follow a step of shape "other", which fits another text. |
| A08.4 | Merge-created transitions have no more A-B-A returns than kept ones | fails | 98 / 3,753 | stream forming (merge points) | As A08.1. |
| A08.5 | No group holds a snapshot of another file between two snapshots of its own file | holds with exceptions | 62 / 11,136 | documentation (groups as one file) | Nothing: groups rarely hold another text inside their own run. |
| A08.6 | Kept JS/TS transitions are dissimilar more often than kept Python ones (lead 2) | fails | over the limit | lead 2 (d) | Lead 2's JS/TS guess fails. |

### Returns

| ID | Assumption | Status | Exceptions / cases | Informs | Implication |
|---|---|---|---|---|---|
| A09.1 | Clear returns are one kind of event (none falls in classes 1-4) | fails | 1,939 / 2,630 | returns (for DE) | A rollback tag built on the margin mixes events (for DE). |
| A09.2 | No clear return undoes a capture fault | fails | 575 / 2,630 | capture defects; returns (for DE) | Drop capture defects before reading returns (D5). |
| A09.3 | A clear return's last step is not dissimilar | fails | 820 / 2,630 | A-B-A (for DE) | Flag returns from a dissimilar text, for DE. |
| A09.3b | A dissimilar return step undoes a block of one file (not other text) | fails | 595 / 820 | file identity | As A09.3. |
| A09.4 | A clear return spans no long pause | fails | 451 / 2,630 | sessions (for DE) | For sessions (DE): these returns span the gap valley. |
| A09.5 | A clear return restores an earlier state exactly | fails | 2,625 / 2,630 | documentation (approximate returns) | The margin measures "closer to", not "back to". |

### Redaction and copies

| ID | Assumption | Status | Exceptions / cases | Informs | Implication |
|---|---|---|---|---|---|
| A11.1 | No stream transition is only a redaction flip | holds with exceptions | 3 / 32,840 | redaction labels; states (for DE) | Flip-only steps show no edit; label them (D9). |
| A11.2 | No changed stream transition contains a redaction flip | fails | 765 / 32,840 | redaction labels; targets (for DE) | Flag steps with a flip and a real change, for DE (D9). |
| A11.3 | Every snapshot whose copies differ differs by a redaction flip only | fails | 74 / 83 | copies (one text per snapshot) | Strict flips explain 9 of the 83 copy differences. |
| A11.3b | Every snapshot whose copies differ differs only in the redaction of one line (a flip, or different spans) | holds | 0 / 83 | copies (one text per snapshot) | All 83 differ only in one line's redaction (D2). |
| A11.4 | A neighbouring state settles the choice of copy for every snapshot whose copies differ | fails | 26 / 83 | copies (one text per snapshot) | 26 copy choices are conventions (D2). |

### Adequacy

| ID | Assumption | Status | Exceptions / cases | Informs | Implication |
|---|---|---|---|---|---|
| A12.1 | The EDA's cleaning drops less than 5% of snapshots | holds | within the limit | data adequacy | The capture drops cost 3.3 % of snapshots (D5). |
| A12.2 | Python and JS/TS retention differ by at most 5 points | holds | within the limit | language strata | The language mix is kept (0.8 points). |
| A12.3 | Retention below and above 10,000 chars differs by at most 5 points | fails | over the limit | file-size strata | Large files keep 11.2 points less: report results by size band, and with and without window streams. |
| A12.4 | No developer with a raw changed step loses all of them to the EDA's cleaning | holds with exceptions | 8 / 971 | developer coverage | 8 developers keep none of their raw changed steps; 163 with none get added steps. |

### Published figures (documentation)

| ID | Assumption | Status | Exceptions / cases | Informs | Implication |
|---|---|---|---|---|---|
| A02.15 | Raw counts equal the published counts | holds | 0 / 7 | documentation | Nothing. |
| A04.9 | Each published median is reproduced by some raw field | fails | 1 / 4 | documentation | Recompute published figures from resolved values and cite the definition used (two other medians match only rows as stored, notebook 04 §8). |
| A06.9 | Some raw reading of 'empty terminal snippet' gives the published 1,121 | fails | over the limit | documentation | Define an own empty-terminal rule if one is needed. |

## Not covered here

- A scan for unredacted personal data (lead 3 (c)), the LLM labels (leads 8–9), and DE's own choices (sessions,
  cuts, collapsing, targets, splits).
- Questions that need reading code text: design reverts against retyping, and sibling files against one rewritten
  file.
- The meaning of a snapshot ID that is not a group ID, beyond being a snapshot key.

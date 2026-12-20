# 10 · Accepted completions inside streams: findings

Date: 2026-12-19. Notebook: [`notebooks/10_completion_events.ipynb`](../notebooks/10_completion_events.ipynb).
Tables: `results/10_completion_events_*.csv`. Assumptions: `results/10_completion_events_assumptions.csv`.

"Own value", "holder" and "copy" are defined as in [04](04_outcome_fields.md) and [05](05_cross_group_outcomes.md).

## 1. Question

- Request links (notebook 02) can join pieces that share no snapshot. Which of these joins does the data prove?
- Where does each acceptance fall in its stream, and does y₀ fit there as one more state?
- Which steps of a stream hold an AI insertion, so that part of their change was made by the AI and not by the
  developer?

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all 53,614 rows, **all developers**; no split is applied.
- Settings, in the parameters cell committed before the run:
  - `LOW_SIM` = 0.5, a reference value (notebook 08 reports 0.4 and 0.6), and `NEAR_SIM` = 0.9;
  - `GAP_VALLEY_H` = 7.15, notebook 03's gap valley, reported as a fact for sessions;
  - the gap ranges `GAP_EDGES_S` (1 min, 10 min, 1 h, 1 day);
  - notebook 07's truncation settings, applied to y₀ between its neighbours.
- **Definitions.**
  - A **piece** is a connected set of groups that share snapshots (notebook 03's stream). A **stream** here is a
    piece, or several pieces joined by request links (`nep_eda.streams.stitch_streams`). Pieces **follow one
    another** when each piece's last timestamp is at or before the next piece's first; spans that meet in one second
    count as following, and the order of that junction step is then a tie (notebook 12 flags ties).
  - An **event** is one group's acceptance at its `outcome_timestamp` t. **P** is the last snapshot of the stream
    recorded at or before t, and **N** the first recorded after t (`nep_eda.events.place_events`).
  - **S** is the group's request snapshot: the snapshot whose ID is the group's ID (notebook 02).
  - y₀ is **resolved** when it is the group's own value, recovered by elimination and not contradicted (notebook
    05), or the representative of its one-line variants (`nep_eda.events.resolve_outcomes`). It is **stale** when a
    snapshot with another text lies between S and the acceptance. A resolved, non-stale y₀ is **inserted** as a state.

## 3. Observations

**Request links across pieces** (2,270 links; 1,732 inside one piece)

| | Links | Components | Pieces | Snapshots | Dissimilar steps between pieces | Inside the pieces |
|---|---:|---:|---:|---:|---:|---:|
| **stitched** (spans follow one another) | 285 | 238 | 519 | 4,516 | 8 / 283 (2.8 %) | 2.8 % |
| **kept apart** (spans overlap) | 253 | 159 | 390 | 9,501 | 105 / 693 (15.2 %) | 3.1 % |

- The 3,546 pieces become **3,265 streams**.
- In 253 of the 285 stitched links, S is the last snapshot of its piece (47 of 253 overlapping links).

**Resolution** (5,831 groups)

| y₀ source | Groups | Share |
|---|---:|---:|
| own | 4,661 | 79.9 % |
| recovered by elimination | 892 | 15.3 % |
| representative of one-line variants | 24 | 0.4 % |
| conflict | 6 | 0.1 % |
| contradicted | 5 | 0.1 % |
| unknown | 243 | 4.2 % |

**Placement** (5,831 events)
- 3,500 events (60.0 %) come before every snapshot of their stream; 2,331 have a P.
- 2,017 have S in the stream at or before P: S is P for 1,810, only repeats of S lie between for 96, and **111 are
  stale** (43 of 1,162 own y₀, 65 of 758 recovered).
- 253 have S in another stream (kept apart); 3,561 have no S in the data.
- 15 events tie P's timestamp; in 11 the tied P is the group's own S.
- 547 events share their slot with another event.
- Gap from the event to N: median 21 s, 90th percentile 1,177 s; **385 (6.6 %) at or above the 7.15 h gap valley.**
- **5,469 y₀ are inserted**; 108 resolved y₀ are stale, and 254 are unresolved.

**Fit of y₀** (inserted y₀; the baseline is the 30,212 kept steps of the same gap range)

| y₀ | Step | Steps | Dissimilar | Expected | Excess |
|---|---|---:|---:|---:|---:|
| all | y₀ → N | 5,469 | 149 (2.7 %) | 135 | 14 |
| all | P → y₀ | 2,102 | 30 (1.4 %) | 25 | 5 |
| own | y₀ → N | 4,618 | 136 (2.9 %) | 117 | 19 |
| recovered | y₀ → N | 827 | 12 (1.5 %) | 17 | −5 |

- **92 inserted y₀ (1.7 %) show a capture difference** against P or N: 86 a moved window, 5 end mid-line against both,
  1 truncated, 1 excursion-like.

**Several acceptances in one slot:** 192 consecutive pairs; none identical; 11 dissimilar against 11 expected; the
later y₀ contains the earlier completion verbatim in 92 (47.9 %).

**Step labels** (39,944 steps in the stitched streams, with y₀ inserted)

| Label | Steps | Share |
|---|---:|---:|
| AI insertion seen | 2,238 | 5.6 % |
| AI insertion unseen | 204 | 0.5 % |
| possible AI insertion | 468 | 1.2 % |
| developer step | 37,034 | 92.7 % |

The 2,727 marked snapshots are 2,017 requests whose acceptance is in the same stream (b), 253 whose acceptance is in
another stream (a), and 457 that are no group's request (c).

| Changed steps | Steps | Pure insertions | Median lines added | 90th percentile |
|---|---:|---:|---:|---:|
| AI steps (P → y₀) | 2,040 | 9.7 % | 3 | 19 |
| (c) out of a marked snapshot that is no group's request | 260 | 13.5 % | 4 | 22 |
| (a) out of a request, acceptance in another stream | 182 | 2.7 % | 15 | 135 |
| (b) developer steps out of a request, before its acceptance | 98 | 12.2 % | 1 | 4 |
| ordinary developer steps | 30,386 | 5.2 % | 3 | 35 |

- **The AI steps pile up at 19 to 21 added lines** (136 of 2,040) and are rare beyond. Ordinary developer steps have no
  such edge. The (c) steps are too few there to show whether they share it.

## 4. Interpretation

1. **Stitching a clean continuation is proven by the data; joining overlapping pieces is not.** A stitched junction
   step looks like any other step. Overlapping linked pieces, put in one order by time, jump between texts five
   times as often as a piece does inside itself; whether they are one file recorded twice or two copies of it cannot
   be told. Confidence: high.
2. **Placing an acceptance by time agrees with its request** for 94.5 % of the events whose S is in the stream. The
   111 stale events show the developer typing between request and acceptance. Confidence: high.
3. **An inserted y₀ fits its place about as well as a step a group keeps** (excess 14 of 5,469). Recovered y₀ fit at
   least as well as own ones, which supports the elimination rule from a test it was not built on. Confidence: high.
   The 92 capture differences are mostly moved windows; they do not say whether y₀ or its neighbour is the window.
4. **Several acceptances in a row form a coherent chain**, but in half of them the developer edited the earlier
   completion before the next acceptance, so a y₀ → y₀ step mixes developer and AI edits. Confidence: high.
5. **About 6 % of steps hold an AI insertion that y₀ separates; 1.7 % hold one that cannot be separated.** The steps
   out of marked snapshots that are no group's request hold more pure insertions than ordinary steps, as AI steps
   do; but the developer's own steps right after a request hold about as many. So the profile does not tell an AI
   insertion from typing after a request, and the label of these steps rests on notebook 05's reading of the mark
   as a request state. The steps out of requests whose acceptance lies in an overlapping piece do not look like AI
   steps; their label rests on the mark too. Confidence: high for the labels' definitions, medium for the share of
   "possible" steps that truly hold an AI insertion.
6. **The edge at about 20 added lines fits a limit on the length of a completion.** This is a hypothesis: the notebook
   does not measure the completions themselves. It does not change point 5, because most AI steps are shorter
   (median 3 lines). Confidence: high for the edge, low for its cause.

## 5. Implications

- **Stream forming (EDA decision):** stitch the 238 link components whose pieces follow one another (3,265 streams);
  keep the 159 overlapping components apart.
- **y₀ (EDA decision):** insert the resolved, non-stale y₀ as states, placed by time. Do not insert the 108 stale
  and 254 unresolved y₀; the step across each of them is "AI insertion unseen".
- **Step labels (EDA decision):** every step carries one of the four labels. `is_outcome` is renamed
  `is_accepted_request_state`. Notebook 12 applies the labels.
- **Capture (EDA decision):** notebook 12 repeats these checks against the snapshots it keeps, and does not insert
  the y₀ that still differ in capture from a kept neighbour; the step across each of them is "AI insertion unseen".
  That leaves 5,355 y₀ states (notebook 12).
- **For targets (DE):** steps labelled AI insertion seen, unseen or possible are not developer edits. Whether to
  exclude them, or to model them, is DE's choice.
- **For sessions (DE):** for 385 events, the next snapshot after y₀ comes after notebook 03's gap valley.
- **Open question for the researcher:** do completions have a length limit? The lengths of the resolved `outcome` texts,
  by model, would show it. If they do, an AI insertion of about 20 lines may stop before its block is finished, and
  the developer's next edit may complete it rather than correct it.

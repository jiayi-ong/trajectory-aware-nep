# 03 · Groups, streams, ordering and language: findings

Date: 2026-12-19. Notebook: [`notebooks/03_groups_and_streams.ipynb`](../notebooks/03_groups_and_streams.ipynb).
Tables: `results/03_groups_and_streams_*.csv`. Assumptions: `results/03_groups_and_streams_assumptions.csv`.

Numbers without a mark come from the notebook. **[P §n]** marks a published DECODE figure from
[`decode_prior_knowledge.md`](decode_prior_knowledge.md). Joining groups that share snapshots into streams is a lead
from the exploratory data engineering; the streams here are built from the raw rows and checked.

## 1. Question

How do the raw groups fit together into streams, how are snapshots ordered and spaced in time, and which language is
each stream in? Where do the gaps between snapshots fall, and which developers share file content? This notebook also
checks the shared code that later notebooks rely on: `nep_eda.streams` and `nep_eda.language`. A **stream** here is a
connected set of groups that share snapshots; notebook 10 joins some streams further through request links.

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all 53,614 rows, **all developers**; no split is applied.
- Thresholds, set in the parameters cell committed before the run:
  - `CAPTURE_MIN_GAP_S` = 10, the published rule [P §2];
  - `GROUP_LONG_GAP_H` = 24;
  - `FAMILY_PER_STREAM` = 5;
  - `LANGUAGE_TOLERANCE_POINTS` = 1;
  - `GAP_BANDWIDTH_FACTORS` = 0.5, 1, 2 (times Scott's bandwidth);
  - distinctive lines: at least 40 characters, in at most 10 streams; developer links at 1, 5, 20 and 100 shared lines,
    with 5 for the clusters and the assumption.
- Parsers: tree-sitter 0.27 with the Python 0.25, JavaScript 0.25 and TypeScript 0.23 grammars. Most of the
  runtime is spent parsing all snapshots.

## 3. Observations

**Overlap and streams**
- 7,422 group pairs share a snapshot: 5,836 partially, 1,429 nested and 157 identical. **None crosses two
  developers.**
- 3,546 streams. 3,076 groups (52.8 %) share their stream with another group, and the largest stream joins 65 groups.
- Snapshots per stream: median 4, 90th percentile 22, 99th percentile 130, maximum 917. 763 streams (21.5 %) have one
  snapshot.
- The 83 snapshots whose copies differ in text all have **two texts that differ in exactly one line**.

**Gaps** (34,194 stream transitions; median gap 54 s)

| Gap | Share of transitions | Identical to previous |
|---|---:|---:|
| 0 s (tie) | 4.0 % (1,366) | 92.5 % |
| 1–9 s | 1.8 % (608) | 4.4 % |
| 10–59 s | 46.7 % | 0.3 % |
| 1–59 min | 37.5 % | 0.1 % or less |
| 1 h or more | 10.0 % | 0 |

- **5.8 % of transitions break the published 10 s capture rule.**

**Group transitions**
- There are 47,772 group transitions, after dropping the 11 repeated pairs of one group. **9,668 (20.2 %)** skip at
  least one snapshot that only other groups hold (median 2, 90th percentile 19, maximum 420).
- **2,667 group transitions in 1,435 groups (24.6 % of groups) have a gap longer than 24 h.** The longest gap inside a
  group is 223.1 days.

**Identical text under different IDs**
- 1,439 texts appear under 2,924 IDs. Of these texts, 1,363 stay inside one stream, 76 span streams of one developer,
  and **0 span developers**.

**Language family** (stream majority over all snapshots)

| Family | Streams | Snapshots | Share of rows | Published [P §1] |
|---|---:|---:|---:|---:|
| Python | 2,583 | 28,060 | 74.59 % | 75.33 % |
| JS/TS | 935 | 9,618 | 25.28 % | 24.67 % |
| unknown | 28 | 62 | 0.13 % | — |

- 50 snapshots tie between the families. 779 snapshots carry a family different from their stream's.
- A vote over 5 evenly spaced snapshots per stream agrees with the full vote on 3,540 of 3,546 streams.

**The gap valley** (density of log₁₀ gap over the 32,828 transitions with a positive gap)

| Bandwidth (× Scott) | Modes | Valley | Transitions at or above it |
|---|---:|---:|---:|
| 0.5 | 7 | 8.11 h | 2,179 (6.4 %) |
| 1 | 2 (30 s and 20.6 h) | **7.15 h** | 2,219 (6.5 %) |
| 2 | 2 | 6.10 h | 2,282 (6.7 %) |

- In the histogram, the upper mode is a peak near one day, followed by smaller peaks near two and three days.

**File content shared across developers** (185,463 distinctive lines)

| Shared distinctive lines | Developer pairs | Developers linked | Clusters (largest) | Rows of linked developers |
|---|---:|---:|---:|---:|
| ≥ 1 | 1,928 | 591 | 20 (551) | 42,389 |
| **≥ 5** | **93** | **84** | **30 (12)** | **12,050 (22.5 %)** |
| ≥ 20 | 45 | 45 | 18 (8) | 8,882 |
| ≥ 100 | 2 | 4 | 2 (2) | 115 |

- Only 1 of the 93 pairs at 5 lines has IDs of different shapes.
- **The pairs fall into two groups:** 1,875 share fewer than 10 lines and 49 share 18 or more. Only 4 lie between. Of
  the 93 pairs at 5 lines, 40 share 5 to 9.

## 4. Interpretation

1. **The stream construction is sound.** Overlap and identical text never cross developers, and shared snapshots
   agree in timestamp and developer (`build_streams` raises otherwise). Confidence: high.
2. **The capture rule was not applied everywhere.** Ties are mostly duplicate captures. The 102 ties with different
   text have an order that comes only from their edit IDs, which carry no time information, so that order is
   arbitrary. The 1–9 s gaps are real small edits. Confidence: high.
3. **A group is not one working session, and not a complete record of its file.** A fifth of group steps hide stream
   states, and a quarter of groups span a gap of more than a day, up to 223 days. Confidence: high for the facts.
   Whether the long gaps join different files is lead 2, tested in notebook 08.
4. **Working sittings are visible in the gaps.** Gaps cluster at tens of seconds and around a day, with a valley
   at 6–8 hours whose place barely depends on the smoothing. Confidence: high for the shape; it describes where a
   session cut would fall, not whether one is needed.
5. **84 developers in 30 clusters share file content** at 5 or more distinctive lines. Teammates, a common source and
   one person under several IDs all fit; the data cannot separate them. Confidence: medium that the links are not
   chance (a single shared line is often chance; five rarely are, but this is not tested). The level of 5 is a reference
   value: the pairs themselves break higher, between 10 and 17 lines, so the 40 pairs at 5 to 9 lines are the less
   certain links.
6. **The language family is fit for strata.** It is within 0.8 points of the published Python share, and the cheap
   5-per-stream vote is a faithful stand-in. Confidence: high. Snapshot-level families are unreliable on broken code
   and are not used alone.

## 5. Implications

- **Streams are the unit of the file's history** (joined further by request links in notebook 10).
- **For splits (DE):** keep each developer cluster of section 9 on one side of a developer-disjoint split. At 5 shared
  lines that is 84 developers in 30 clusters, a fifth of the rows. The level is DE's choice: at 1 shared line, 551
  developers fall into one cluster; at 20, above the break in the pairs, 45 developers form 18 clusters (8,882 rows).
  The lower level is the more cautious one for a split, because it keeps more linked developers together.
- **For sessions (DE):** if streams are cut into sessions, the gap valley at 6–8 h (7.15 h at Scott's bandwidth) is
  where the data puts the break.
- **Ties (for DE):** an exact repeat carries no edit; whether to collapse repeats is DE's choice. For the 102 tied
  pairs with different text, the order is arbitrary; notebook 12 flags their steps as "order unknown".
- **Do not treat a group transition as one edit.** Map it to its stream interval (20 % skip states). For time-based
  features, use stream gaps, not group gaps.
- **Do not treat a group as a session.** 24.6 % of groups contain a gap of more than 24 h. Any "trajectory-level"
  statistic over a group mixes sittings.
- **Use `nep_eda.language` for strata.** The 28 "unknown" streams (72 rows) can be kept as
  their own stratum or dropped. They are too few to matter.
- **Open question for the researcher:** do the long gaps inside groups come from DECODE's construction (a trajectory
  runs until the file is no longer edited, however long that takes), or are they another file entering the group?
  Notebook 08 measures the second.

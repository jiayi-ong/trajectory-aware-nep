# 03 · Groups, streams, ordering and language: findings

Date: 2026-12-11. Notebook: [`notebooks/03_groups_and_streams.ipynb`](../notebooks/03_groups_and_streams.ipynb).
Tables: `results/03_groups_and_streams_*.csv`. Assumptions: `results/03_groups_and_streams_assumptions.csv`.

Numbers without a mark come from the notebook. **[P §n]** marks a published DECODE figure from
[`decode_prior_knowledge.md`](decode_prior_knowledge.md). **DE 01** is data-engineering notebook 01
(`data_engineering/findings/01_trajectory_units.md`, branch `feat/jiayi/data-engineering`).

## 1. Question

How do the raw groups fit together into streams, how are snapshots ordered and spaced in time, and which language is
each stream in? This notebook also checks the shared code that notebooks 04–09 rely on: `nep_eda.streams` and
`nep_eda.language`.

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all 53,614 rows, **all developers** (including DE 01's
  test split).
- Thresholds fixed before the run:
  - `CAPTURE_MIN_GAP_S` = 10, the published rule [P §2];
  - `GROUP_LONG_GAP_H` = 24;
  - `FAMILY_PER_STREAM` = 5;
  - `LANGUAGE_TOLERANCE_POINTS` = 1.
- Parsers: tree-sitter 0.27 with the Python 0.25, JavaScript 0.25 and TypeScript 0.23 grammars. Runtime 4 to 6.5 min,
  most of it spent parsing all snapshots (379 s in the slowest run).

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

**Reproduction of DE 01:** 22 of 23 counts are equal. The exception is group transitions: DE 01 reports 47,783 and
this notebook 47,772, because DE 01 counts the 11 repeated pairs of the one repeat group as transitions.

## 4. Interpretation

1. **The stream construction is sound and reproducible.** Overlap and identical text never cross developers, and
   shared snapshots agree in timestamp and developer (`build_streams` raises otherwise). Independent code reproduces
   DE 01. Confidence: high.
2. **The capture rule was not applied everywhere.** Ties are mostly duplicate captures. The 102 ties with different
   text have an order that comes only from their edit IDs, which carry no time information, so that order is
   arbitrary. The 1–9 s gaps are real small edits. Confidence: high.
3. **A group is not one working session, and not a complete record of its file.** A fifth of group steps hide stream
   states, and a quarter of groups span a gap of more than a day, up to 223 days. Confidence: high for the facts.
   Whether the long gaps join different files is lead 2, tested in notebook 08.
4. **The language family is fit for strata.** It is within 0.8 points of the published Python share, and the cheap
   5-per-stream vote is a faithful stand-in. Confidence: high. Snapshot-level families are unreliable on broken code
   and are not used alone.

## 5. Implications for data engineering

- **Keep streams (or developers) as the unit** for splitting and resampling, as DE 01 does. This notebook confirms DE
  01's counts with independent code.
- **Ties:** collapse exact repeats. For the 102 tied pairs with different text, the order is arbitrary. Either keep
  both and flag them, or treat the pair as one step whose internal order is unknown.
- **Do not treat a group transition as one edit.** Map it to its stream interval (20 % skip states). For time-based
  features, use stream gaps, not group gaps.
- **Do not treat a group as a session.** 24.6 % of groups contain a gap of more than 24 h. Any "trajectory-level"
  statistic over a group mixes sessions; DE 01's session cut is needed.
- **Use `nep_eda.language` (or DE 02's equivalent) for strata.** The 28 "unknown" streams (72 rows) can be kept as
  their own stratum or dropped. They are too few to matter.
- **Open question for the researcher:** do the long gaps inside groups come from DECODE's construction (a trajectory
  runs until the file is no longer edited, however long that takes), or are they another file entering the group?
  Notebook 08 measures the second.

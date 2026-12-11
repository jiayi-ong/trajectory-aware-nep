# 08 · File identity in groups and streams: findings

Date: 2026-12-11. Notebook: [`notebooks/08_file_identity.ipynb`](../notebooks/08_file_identity.ipynb). Tables:
`results/08_file_identity_*.csv`. Assumptions: `results/08_file_identity_assumptions.csv`.

Lead 2 is in `run_0001.md` §5 (branch `feat/llm-trajectory-analysis`). **DE 01** is data-engineering notebook 01
(`data_engineering/findings/01_trajectory_units.md`, branch `feat/jiayi/data-engineering`). **[P §n]** marks a
published figure from [`decode_prior_knowledge.md`](decode_prior_knowledge.md).

## 1. Question

Is each stream one file's history, or do some groups and streams interleave files? Of DE 01's two explanations for
the dissimilar steps at merge points, (a) interleaved files or (b) one file changed a lot, which fits?

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all 37,740 snapshots and 34,194 stream transitions, **all
  developers** (including DE 01's test split).
- Thresholds fixed before the run:
  - `LOW_SIM` = 0.5 (DE 01's);
  - `RETURN_SIM` = 0.9;
  - the cut-tail settings of notebook 07;
  - language family by the 5-snapshot vote checked in notebook 03.
- **Similarity** is `fuzz.ratio / 100`, as in DE.
- The 1,433 **capture-flagged** transitions are set apart in sections 2–5. These are transitions that cross a moved
  window start or touch a cut tail (notebook 07).
- **Signature**: tree-sitter top-level names (definitions, top-level variables, import sources) and their Jaccard
  similarity.

## 3. Observations

**DE 01's merge-point gap reproduces and survives the capture flags.** Dissimilar share (similarity below 0.5):

| | All | Capture-flagged | Clean |
|---|---:|---:|---:|
| kept (28,920 clean) | 3.22 % | 8.3 % | **3.0 %** |
| merge-created (3,841 clean) | 8.61 % | 22.0 % | **8.1 %** |

**Signatures rarely break.** Among clean transitions with a defined Jaccard:
- 1.4 % share no top-level name (451), and most of those are similar steps between small files.
- Of the dissimilar steps, only 41 of 860 kept and 8 of 312 merge-created are breaks. Most share some names
  (0 < J ≤ 0.5).

**A-B-A returns are six times as common at merge points.**

| Clean transitions | Dissimilar steps | With a later return to the state before | Per clean transition |
|---|---:|---:|---:|
| kept | 867 | 135 (16 %) | 0.47 % |
| merge-created | 312 | 107 (34 %) | **2.79 %** |

- Returns come a median of 2 snapshots later (90th percentile 37).
- 8 of the 242 steps out are signature breaks.

**The y₀ witness.** 15.8 % of group snapshots (7,163) are far from their group's y₀. Only **62 in 54 groups** are
sandwiched between neighbours close to y₀: 0.17 % of inner group snapshots.

**By language family and gap** (clean transitions)

| | Dissimilar, kept | Dissimilar, merge-created | A-B-A, merge-created |
|---|---:|---:|---:|
| Python | 3.33 % | 9.51 % | 3.11 % |
| JS/TS | 2.05 % | 4.07 % | 1.83 % |

- The dissimilar share rises with the gap: from 0.5 % (kept) and 1.3 % (merge-created) under 1 minute, to 25.3 % and
  45.1 % at a day or more.
- Merge-created transitions are higher in every gap range.

## 4. Interpretation

1. **At merge points, explanation (a) fits better: many dissimilar steps are excursions to another text and back.**
   A rewrite of one file seldom returns to its previous state at 0.9 similarity within two snapshots. A third of
   merge-created dissimilar steps do. Confidence: medium-high. The pattern is strong, but an undo after a large edit
   also produces it, and this notebook cannot read code.
2. **The other text is usually a sibling, not an unrelated file.** The two sides share imports or definitions in most
   cases, which fits run_0001's "sibling files from one template". The signature cannot tell siblings from one heavily
   edited file. Confidence: medium.
3. **"A stream is one file" holds for about 97 % of clean transitions.** The exceptions concentrate at merge points
   and at long gaps. Groups themselves rarely hold a foreign snapshot between two of their own (62 sandwiched),
   although kept transitions also show some A-B-A returns (135). Confidence: high for the rates.
4. **Lead 2's JS/TS guess fails.** Python streams have more dissimilar steps and more A-B-A returns, at both kinds of
   transition. The looser JS/TS header threshold [P §2] does not show up as more interleaving. Confidence: high for
   the direction.
5. **Long gaps carry most dissimilar steps.** A quarter to half of the steps across a day or more are dissimilar,
   whether a group keeps them or not. Confidence: high.

## 5. Implications for data engineering

- **Flag A-B-A excursions** (section 3's rule) and **exclude their steps out and back as next-edit targets**. They
  are 242 clean transitions plus their returns. A model should not be scored on predicting a jump to a sibling file.
- **Treat merge-created dissimilar steps as suspect.** Either exclude merge-created transitions below 0.5 similarity
  (312 clean), or split the stream there. Splitting changes DE 01's units, so it is a design decision. The flag is
  cheaper and keeps the units.
- **Use the gap.** Steps across a day or more are dissimilar a quarter to half of the time. DE 01's session cut at
  6.95 h already removes most of them from within-session targets, and this notebook supports keeping it.
- **Do not rely on top-level names to detect file switches.** Signature breaks are rare and mostly noise from small
  files.
- **Open question for the researcher:** keep sibling-file excursions as a phenomenon worth modelling ("the developer
  switched files"), or remove them as noise? The answer decides between flagging and splitting.

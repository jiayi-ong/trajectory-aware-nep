# 08 · File identity in groups and streams: findings

Date: 2026-12-19. Notebook: [`notebooks/08_file_identity.ipynb`](../notebooks/08_file_identity.ipynb). Tables:
`results/08_file_identity_*.csv`. Assumptions: `results/08_file_identity_assumptions.csv`.

Lead 2 is in `run_0001.md` §5 (branch `feat/llm-trajectory-analysis`). That merge-created steps are dissimilar more
often than kept steps is a lead from the exploratory data engineering; this notebook measures it from the raw data.
**[P §n]** marks a published figure from [`decode_prior_knowledge.md`](decode_prior_knowledge.md).

## 1. Question

Is each stream one file's history, or do some groups and streams interleave files? For the dissimilar steps at merge
points, which explanation fits: (a) interleaved files, or (b) one file changed a lot between states no group saw
together?

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all 37,740 snapshots and 34,194 stream transitions, **all
  developers**; no split is applied. Streams are the shared-snapshot streams of notebook 03.
- Thresholds, set in the parameters cell committed before the run:
  - `LOW_SIM` = 0.5, a reference value; sections 1 and 3 also report 0.4 and 0.6;
  - `RETURN_SIM` = 0.9;
  - `SHAPE_CONTAINMENT` = 0.8, for the shape of a step (`change_shape`);
  - notebook 07's truncation settings;
  - language family by the 5-snapshot vote checked in notebook 03.
- **Similarity** is `rapidfuzz.fuzz.ratio / 100`.
- The 1,805 **capture-flagged** transitions are set apart in sections 2–5. One side starts mid-line relative to the
  other, or is truncated at its end or start (notebook 07).
- **Signature**: tree-sitter top-level names (definitions, top-level variables, import sources) and their Jaccard
  similarity.

## 3. Observations

**Merge-created steps are dissimilar almost three times as often, and capture defects do not explain it.**
Dissimilar share (similarity below 0.5):

| | All | Capture-flagged | Clean |
|---|---:|---:|---:|
| kept (28,636 clean) | 3.22 % | 2.47 % | **3.27 %** (935) |
| merge-created (3,753 clean) | 8.61 % | 3.93 % | **8.90 %** (334) |

At `LOW_SIM` 0.4 and 0.6 the clean shares are 1.86 % and 4.68 % (kept) against 4.98 % and 11.62 % (merge-created).
Capture-flagged transitions are dissimilar less often than clean ones.

In the histograms of the clean similarities, the share of kept steps is nearly flat from 0.4 to 0.65, with no gap at
`LOW_SIM`. Merge-created steps have a small second hump at 0.40 to 0.45 (2.5 % of them).

**Signatures rarely break.** Among the 31,605 clean transitions with a defined Jaccard:
- 1.5 % share no top-level name (460), and most of those are similar steps between small files.
- Of the dissimilar steps, only 45 of 928 kept and 8 of 334 merge-created are breaks. Most share some names
  (0 < J ≤ 0.5).

**A-B-A returns.** 278 of the 1,269 clean dissimilar steps (21.9 %) are followed by a return to the text before
them, a median of 2 snapshots later (90th percentile 31). 2,268 steps lie strictly inside these excursions.

| Clean dissimilar steps | Deletion | Insertion | Other | All |
|---|---:|---:|---:|---:|
| kept: with a return / steps | 57 / 148 | 6 / 118 | 96 / 669 | **159 / 935 (17.0 %)** |
| merge-created: with a return / steps | 19 / 33 | 5 / 26 | 95 / 275 | **119 / 334 (35.6 %)** |

Return share by similarity band of the step out (clean steps below 0.8):

| Band | 0–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.8 |
|---|---:|---:|---:|---:|
| kept | 17.5 % | 16.4 % | 17.5 % | 15.6 % |
| merge-created | 35.3 % | 36.1 % | 25.5 % | 20.5 % |

At `LOW_SIM` 0.4, 0.5 and 0.6 the share of dissimilar steps that return is 17.0–17.5 % (kept) and 33.3–35.6 %
(merge-created).

**The y₀ witness.** 7,163 of the 45,250 snapshots of groups with an own y₀ (15.8 %) are far from it. 11,136 inner
snapshots have both group neighbours close to y₀; **62 of them, in 54 groups, are sandwiched** (0.56 %).

**By language family and gap** (clean transitions)

| | Dissimilar, kept | Dissimilar, merge-created | A-B-A, merge-created |
|---|---:|---:|---:|
| Python | 3.67 % | 10.58 % | 3.63 % |
| JS/TS | 2.11 % | 4.11 % | 1.85 % |

- The dissimilar share rises with the gap: from 0.53 % (kept) and 1.4 % (merge-created) under 1 minute, to 26.0 %
  and 46.1 % at a day or more.
- Merge-created transitions are higher in every gap range.

## 4. Interpretation

1. **For kept steps, a return is part of ordinary editing.** Kept steps return at about the same rate (16–18 %) whatever
   their similarity below 0.8, so a return after a dissimilar kept step does not point to a second file.
   Confidence: high for the rates.
2. **At merge points, explanation (a) fits better.** The less similar a merge-created step, the more often it is
   undone (from 20 % to 36 %), which is the pattern of two texts taking turns. Most of these returns follow a step of
   shape "other" (95 of 119). Confidence: medium. The pattern is clear and does not depend on `LOW_SIM`, but this
   notebook cannot read code to tell a sibling file from a rewrite.
3. **More than a quarter of the returns undo a deletion** (76 of 278). This fits a removed block put back (or a cut of the file
   that notebook 07's rule does not catch) better than a second file. Confidence: medium.
4. **The other text is usually not unrelated.** The two sides of a dissimilar step share imports or definitions in
   most cases. Siblings from one template and one heavily edited file both fit; the signature is not used as evidence
   of identity. Confidence: medium.
5. **Groups rarely hold another text between two snapshots of their own file** (62 sandwiched of 11,136 testable).
   Confidence: high.
6. **Lead 2's JS/TS guess fails.** Python streams have more dissimilar steps and more A-B-A returns, at both kinds of
   transition. The looser JS/TS header threshold [P §2] does not show up as more interleaving. Confidence: high for
   the direction.
7. **Long gaps carry many dissimilar steps.** A quarter to half of the steps across a day or more are dissimilar,
   whether a group keeps them or not. Confidence: high.

## 5. Implications

- **For targets (DE):** flag A-B-A returns with the shape of the step out. Merge-created returns of shape "other"
  (95) are the cases that fit a jump to another text; returns after a deletion (76) fit an undo. The 2,268 steps
  inside excursions can be flagged too. The EDA flags them; DE decides what to exclude.
- **For targets (DE):** merge-created dissimilar steps (334 clean) are dissimilar almost three times as often as kept
  ones. Flag them; whether to split streams there is a DE decision.
- **For sessions (DE):** the dissimilar share depends strongly on the gap; notebook 03's gap valley (6–8 h) is where
  the data puts a break.
- **Do not use top-level names to detect file switches.** Signature breaks are rare, and most are noise from small
  files.
- **Open question for the researcher:** keep excursions to another text as a phenomenon worth modelling ("the
  developer switched files"), or remove them as noise?

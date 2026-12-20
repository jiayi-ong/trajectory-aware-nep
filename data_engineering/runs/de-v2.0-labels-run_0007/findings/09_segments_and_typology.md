# 09 · Segments and typology: findings

Date: 2026-12-14; interpretation of this run 2026-12-19. Notebook: [`notebooks/09_segments_and_typology.ipynb`](../notebooks/09_segments_and_typology.ipynb).
Tables: `results/09_segments_and_typology_*.csv`. Code: `src/nep_data/typology.py` (tested in
`tests/unit/data_engineering/test_data_typology.py`) and `src/nep_data/clustering.py`. Rule:
[`protocol.md`](../protocol.md) DR-09.

**Status: run `de-v2.0-labels-run_0007`** ([run note](../../../runs/de-v2.0-labels-run_0007/README.md)). The cuts come from a detector that cuts at pauses alone
(notebook 08), so segments and types describe stretches of work between pauses.

## 1. Question

What kinds of work stretches do the cuts delimit? Does a data-driven typology describe them better than a
transparent rule?

**Why it matters.** Segment types become strata of the evaluation
([`docs/data-engineering.md`](../../../../docs/data-engineering.md) §9, §13). Strata that depend on the cut threshold or on
descriptor weights would be artefacts. A typology more complex than a rule doing the same job would hide what the
strata mean.

## 2. Data read

- **Inputs.** All 37,277 distinct steps and 40,541 distinct states (notebook 04), with:
  - continuity (06);
  - `mid_edit` (05);
  - member-level units (02);
  - the three cut variants (08).
- **Segments.** A segment starts at each cut and at each continuity `ends` step.
- **Descriptors, declared in DR-09:**
  - length in substantive steps;
  - log line work;
  - log elapsed seconds inside the segment;
  - member units touched;
  - `mid_edit` share and AI-insertion share;
  - return present, and opener (stream start, or after a valley pause).
- **Clustering.** It used the 6,975 train segments of the primary variant, under these settings:
  - Gower distance on train percentile ranks;
  - CLARA: 5 samples of 2,000, seed 20261220;
  - K from 2 to 8;
  - silhouettes on a seeded sample of 2,000 segments;
  - 30 half-developer re-clusterings for stability, seed 20261221.

## 3. Observations

**Segments.**

| Variant | Cuts (of which `ends`) | Segments |
|---|---:|---:|
| primary (pause ≥ 13.8 min) | 5,496 (2) | 8,760 |
| sparse (≥ 17.2 min) | 5,071 (2) | 8,335 |
| dense (≥ 6.4 min) | 7,409 (2) | 10,673 |

- **Typical length:** a median of 2 substantive steps, with a mean of 4.1 and a maximum of 119.
- **No descriptor was dropped:** the largest |ρ| is 0.76, between length and elapsed time.

**Rule strata, train segments of the primary variant:** opener 63.0 %, multi 17.5 %, single 15.4 %,
multi + return 2.8 %, single + return 1.3 %. Test has fewer openers: 56 %.

**Clusters.**

| K | Silhouette | Shuffled | Smallest Jaccard | Smallest type | Qualifies |
|---|---:|---:|---:|---:|---|
| 2 | 0.36 | 0.36 | – | 37 % | no (shuffle guard) |
| 3 | 0.27 | 0.20 | 0.92 | 28 % | yes |
| 4 | 0.31 | 0.15 | 0.74 | 16 % | no (stability) |
| **5** | **0.33** | **0.14** | **0.86** | **14 %** | **yes, best** |
| 6 | 0.30 | 0.14 | 0.76 | 12 % | yes |
| 7, 8 | 0.29, 0.28 | 0.15, 0.14 | 0.52, 0.41 | 8 %, 9 % | no (stability) |

The adoption rule adopts K = 5. Its one-to-one agreement with the rule strata is 0.55, below 0.90. The types are
named by a fixed rule from their medoids:

| Type | Share of train | Medoid | Majority rule stratum |
|---|---:|---|---|
| T2 opener, several steps, medium work | 25.4 % | 5 steps, 2 units | opener (100 %) |
| T3 opener, 1 step, small work | 23.6 % | 1 step, 1 unit | opener (100 %) |
| T0 continuing, 1 step, medium work | 20.7 % | 1 step, 2 units | single (74 %) |
| T4 continuing, several steps, medium work | 16.3 % | 6 steps, 3 units | multi (84 %) |
| T1 opener, 1 step, large work | 14.0 % | 1 step, 7 units | opener (100 %) |

- **Nesting.** 92.1 % of train segments sit in their type's majority rule stratum.

**Consequence checks.**
- **Cut threshold.** A different variant changes the type of some distinct states:
  - sparse instead of primary: 4.0 % of states;
  - dense instead of primary: 14.7 %.
- **Family:** Cramér's V is 0.08.
- **Developer:** V is 0.42, against 0.36 with developers shuffled.
- **Teacher labels.** The 43 teacher "yes" labels that land on any step fall in every type. Most "yes" sit at a
  segment's first step, by construction.

## 4. Interpretation

1. **The clusters refine the rule rather than replace it.** Confidence high, on the 92 % nesting.
   - They split openers by size, and continuing work into one step against several.
   - They leave out the return flag, which marks 4 % of segments.
   - Size is real structure here: the shuffle guard gains 0.19.
   - The one-to-one agreement rule counts a refinement as disagreement, so it adopted the clusters.
2. **The types are stable to resampling developers, and moderately sensitive to the cut threshold.**
   - Stable to resampling: the smallest Jaccard is 0.86.
   - Sensitive to the threshold: under the dense variant, a seventh of states change type.
   Results by type should be reported under all three variants (protocol §1). Confidence medium: the variants
   differ only in the pause threshold.
3. **Types are not developer signatures.** The association with developer is barely above its shuffled baseline. The
   association with family is weak. Confidence medium: Cramér's V over 913 developers is inflated by table size,
   which is why the shuffled baseline is shown.
4. **Openers are most segments because the cuts are pauses.** Every stream start and every valley pause opens a
   segment, so "opener" partly restates the cut. Confidence high.
5. **Five is a workable number of types, not a fact about developers.** K = 3 and K = 6 also qualify, and a silhouette
   of 0.33 means that neighbouring types shade into one another. Confidence high.

## 5. Implications

1. **Notebook 10 stratifies by the adopted types (T0–T4) under each variant.** It keeps the rule strata beside them as
   the sensitivity stratification. The rule is the only one that shows returns.
2. **The adoption rule may need a nesting criterion.** This is a question for the research team.
   - As declared, a refinement of the rule is adopted as "different".
   - With a nesting criterion (for example, adopt the rule when ≥ 90 % of segments sit in their type's majority rule
     stratum), the rule would have been kept here.
   - The rule was not changed after seeing the data. A change now would be exploratory and must be recorded as such
     (protocol, decision records).
3. **With more labels, the types will be decided again.** If the detector then adopts more than the gap, segments will
   stop being pause-delimited, and openers will shrink. The K table and adoption will then be decided again.
4. **Report the teacher-yes-by-type table as coverage only.** It is not validation of the types.
5. **Report by type as description, never as intent.** A difference between types must hold under all three cut
   variants before it is reported.

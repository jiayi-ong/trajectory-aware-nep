# 08 · Distributions and adequacy: findings

Date: 2026-12-07. Notebook: [`notebooks/08_distributions_and_adequacy.ipynb`](../notebooks/08_distributions_and_adequacy.ipynb). Tables: `results/08_distributions_and_adequacy_*.csv`.

Sources:
- Numbers come from the notebook.
- Paper figures come from [`eda/findings/decode_prior_knowledge.md`](../../../../eda/findings/decode_prior_knowledge.md); (D) marks a value derived from them.

## 1. Question

After normalization, segmentation, typology and horizons, does each part of the study have enough data?
- **Training:** how many (N context states → state H ahead) windows exist, and do they fit a context length?
- **Evaluation:** how precise can a score be in each stratum × language cell of the test split?
- **Sparsity:** which cells are too thin?
- **Temporal metrics:** which cells have the follow-up these metrics need?

## 2. Data read

- **Inputs:** notebooks 01, 04, 05, 06 (the five types) and 07 (anchor horizons).
- **Config:** new section `adequacy` in `data_engineering/configs/notebooks.yaml`:
  - N, H ∈ {1, 2, 4, 8};
  - the paper's training pairs, 19,099 (80 % of 23,874, D);
  - an **assumed** 3.5 characters per token, with 3.0 as a sensitivity check;
  - token budgets of 4k–32k;
  - a target half-width of ±0.05;
  - a cap of 10 test anchors per developer.
- **New code:** `nep_data.precision`, with tests in `tests/unit/test_data_precision.py`. It holds the ANOVA intraclass correlation (now also used by notebook 07, which was re-run with identical results) and Kish's design effect for unequal clusters.
- **Reused:** `nep_eval.metrics.jaccard.line_jaccard` (metric 2).
- **Runtime:** about 15 seconds.

## 3. Observations

**The funnel**

| | Train | Validation | Test | All |
|---|---:|---:|---:|---:|
| raw rows | 44,373 | 4,139 | 5,102 | 53,614 |
| snapshots | 30,586 | 3,212 | 3,942 | 37,740 |
| developers | 913 | 114 | 114 | 1,141 |
| sessions with ≥ 1 edit | 3,057 | 360 | 434 | 3,851 |
| edits (anchors) | 24,110 | 2,561 | 3,146 | 29,817 |
| segments | 11,636 | 1,280 | 1,498 | 14,414 |

Edits per developer: median 8, mean 31, 90th percentile 76, maximum 1,317 (4.4 % of all edits).

**Cells (5 types × 2 language families)**
- Test anchors per cell: 17 to 961, from 8 to 53 developers.
- The three largest developers give **32–65 %** of each cell's test anchors.
- The burst types hold 61 % of train anchors.

**Training windows** (train split)
- 24,110 at N = H = 1, and 16,992 at N = 4, H = 1. For N, H ≤ 4 the counts range 13.3k–24.1k.
- Targets in the anchor's segment: 64 % of windows at N = H = 1, 30 % at N = H = 4, and 16 % at N = H = 8.
- Contributing developers: 766 at N = H = 1, against 202 at N = H = 8.

**Context length** (full-file windows; 3.5 characters per token, with 3.0 in brackets)

| N | Median tokens | Fits 4k | Fits 16k |
|---:|---:|---:|---:|
| 1 | 2.6k (3.1k) | 68 % (61 %) | 99 % (98 %) |
| 4 | 7.0k (8.1k) | 34 % (30 %) | 85 % (81 %) |
| 8 | 13.3k (15.6k) | 17 % (14 %) | 59 % (52 %) |

**Evaluation precision** (stand-in: the no-change baseline's line Jaccard; ρ between developers from train + validation)
- **The stand-in:** the no-change exact match is 0 for every anchor. Its Jaccard averages 0.87, and ρ is 0.07–0.29 per cell (0.14 overall).
- **All 3,146 test anchors:**
  - design effect **33.9**, so about **93 effective anchors**;
  - ±0.10 for a proportion overall, and ±0.08 to ±0.32 per cell.
- **At most 10 anchors per developer:**
  - 614 anchors, about **297 effective**;
  - ±0.057 overall, ±0.065 for Python, and per cell ±0.08 to ±0.32.

**Follow-up** (test split)
- Burst types: 91–96 % complete at h = 2, and 43–65 % at h = 8.
- Types 0, 3 and 4: 62–77 % at h = 2, and 13–47 % at h = 8.

## 4. Interpretation

1. **Evaluation precision is bounded by the number of developers, not anchors.** Confidence: high for the mechanism, medium for the size, because ρ comes from a stand-in.
   - Developers are very unequal, and anchors within a developer are correlated.
   - So an average over anchors is dominated by a few prolific developers.
   - More anchors from the same developers barely help.
2. **A developer-balanced score is more precise and cheaper.** Confidence: high. It has about 3× the effective size with 5× fewer inferences. But it answers a different question, the average developer rather than the average anchor.
3. **Stratum × language cells will be descriptive, not decisive.** Confidence: medium. No cell reaches ±0.05 on a score level. Paired model comparisons on the same anchors will do better by an amount not yet known.
4. **The training data matches the paper's scale for N, H ≤ 4, but not its context length.** Confidence: high for the counts, medium for tokens, which are assumed rather than measured. Full-file windows mostly exceed 4k tokens for N ≥ 2.
5. **Long-window temporal metrics mostly describe bursts.** Confidence: high. Other types are mostly censored at h = 8.

## 5. Implications for data engineering

- **My calls:**
  - **Strata.** An anchor takes the stratum of the segment holding the edit to be predicted.
  - **Windows** stay inside a session.
  - **Tokens** use the full-file representation and an assumed characters-per-token ratio.
  - **ρ** is estimated on train + validation and applied to the test developer sizes. Proportions assume the same ρ.
  - **The developer cap** is 10.
- **Open decisions for the researcher:**
  1. **The estimand.** Anchor-weighted or developer-balanced? **My lean:** developer-balanced as the primary result, anchor-weighted as secondary.
  2. **The level of claims.** Choose among:
     - claims at the pooled or per-language level, with cells as descriptive;
     - adding validation developers to the test set for arms that are not fine-tuned;
     - a re-split with more test developers, which departs from the paper's 80/10/10.
  3. **The context representation.** Use a diff-based context, or a context of 16k tokens or more; and measure tokens with the real tokenizer.
  4. **The primary (N, H).** N ≤ 4 and H ≤ 4.
- **Not done:**
  - **Tokens.** No tokenizer is installed. A Qwen2.5 tokenizer is cached locally, but it needs the `hf` extra.
  - **Diff-based context lengths.**
  - **Windows across sessions.** Windows that cross the overnight cut, at the stream level, were not counted.
  - **Paired-difference precision.** This needs two models' scores.
  - **The five-way flag rule of notebook 06 as strata.** It agrees with the types for 94 % of segments, so the counts would be similar.

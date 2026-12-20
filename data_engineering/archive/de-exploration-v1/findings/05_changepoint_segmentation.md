# 05 · Change-point segmentation: findings

Date: 2026-12-07. Notebook: [`notebooks/05_changepoint_segmentation.ipynb`](../notebooks/05_changepoint_segmentation.ipynb). Tables: `results/05_changepoint_segmentation_*.csv`.

Sources:
- Numbers come from the notebook.
- **run_0002** refers to [`llm-trajectory-analysis/findings/run_0002.md`](../../../../llm-trajectory-analysis/findings/run_0002.md).
- The LLM's labels are a reference, not the truth (run_0002 assumption C), so every score is **agreement with the LLM**.

## 1. Question

Can each session be cut into sub-segments of coherent work that agree with the LLM's boundary labels? Two sub-questions:
- Does modelling location as a property of a whole segment beat thresholding a score for each transition? This is the change-point model of run_0002 §5.4: $\lambda \sum_S C(S) - \sum_k s(\tau_k) + \beta K$, solved exactly by dynamic programming.
- How stable are the cuts when only the past is known (run_0002 rule 2)?

## 2. Data read

- **Inputs:**
  - notebook 01: observations;
  - notebook 04: `transition_features`, 29,817 edits in 3,851 sessions;
  - the LLM labels of `run_0001` and `run_0002`.
- **Config:** `data_engineering/configs/notebooks.yaml`, new section `segmentation`:
  - λ grid {0.001, …, 3};
  - β from −4 to 4 in steps of 0.25;
  - boundary tolerance 1;
  - matched-rate tolerance 0.03.
- **New code** (`nep_data.segmentation`, tested in `tests/unit/test_data_segmentation.py`):
  - the exact dynamic program, `optimal_partition`, checked against brute force over every cut set;
  - prefix-only optima, `causal_partitions`, checked against separate runs on each prefix;
  - Pk, WindowDiff, and matched-boundary counts.
- **Splits:**
  - The score, β and λ are tuned on train + validation labels only, leaving one developer out: 465 units in 83 sessions of 60 developers.
  - The frozen rule is then applied to every session.
  - The test labels (57 units, 6 streams) are scored once.

## 3. Observations

**Units.** Each labelled group transition is a unit: a stream interval of edits. Of 491 train + validation labels:
- 26 cross a session cut and are left out;
- 31 hold no state transition;
- 55 cover only a session's first edit, which is never a cut;
- 379 can hold a cut.

Recall cannot exceed 0.91 for any method. The LLM marks 28.2 % of the units that can hold a cut as boundaries.

**Score.** It is the logistic log-odds of "boundary", fitted on those 379 units: log gap 0.52, log jump 0.38, intercept −2.60. With gap alone, log gap's coefficient is 0.79.

**The ladder** (held-out developers; F1 with 95 % developer-bootstrap intervals)

| Method | Rule | λ | β | Cut rate | F1 |
|---|---|---:|---:|---:|---|
| session cuts only | fixed | – | ∞ | 0 | 0 |
| change-in-median, no labels ($\lambda = 1/\hat b$, $\beta = 2\ln n$) | fixed | 0.22 | – | 0.17 | 0.380 [0.26, 0.48] |
| thresholded score (gap + jump) | best F1 | 0 | −1.25 | 0.54 | 0.481 [0.42, 0.55] |
| location cost + score (gap) | best F1 | 0.3 | 0 | 0.48 | 0.495 [0.43, 0.56] |
| location cost + score (gap + jump) | best F1 | 0.1 | −0.5 | 0.40 | 0.502 [0.43, 0.57] |
| **thresholded score (gap + jump)** | **matched rate** | 0 | −0.75 | 0.29 | **0.458 [0.37, 0.54]** |
| location cost + score (gap) | matched rate | 0.03 | −0.5 | 0.31 | 0.453 [0.37, 0.53] |
| location cost + score (gap + jump) | matched rate | 0.003 | −0.75 | 0.31 | 0.462 [0.37, 0.54] |

- **Yardsticks:** cutting every unit that can hold a cut gives F1 0.431. Random cuts at the LLM's rate give about 0.269.
- **Pk and WindowDiff:** the window $k$ (half the mean reference segment length) is 1, so both measures equal the misclassification rate. "Session cuts only" scores 0.254 on them, as good as any method.

**Paired gains** (matched rate, developer bootstrap)

| Method | Against | F1 gain |
|---|---|---|
| thresholded score | change-in-median, no labels | **+0.078 [0.018, 0.146]** |
| location cost + score (gap) | thresholded score | −0.005 [−0.040, 0.032] |
| location cost + score (gap + jump) | thresholded score | +0.003 [−0.012, 0.023] |

**By family** (matched rate): every method is slightly worse on JS/TS than on Python, by 0.01–0.04 F1. The thresholded score has 0.435 against 0.474, with 47 and 71 boundaries.

**Frozen rule.**
- The thresholded score of log gap and log jump with β = −0.75 (λ = 0), refitted on all train + validation units.
- The mean segment length depends steeply on β: 1.75 edits at β = −1, 2.07 at −0.75, 3.55 at 0, and 6.87 at 1.

**Segments of all sessions**
- There are 14,414 segments in 3,851 sessions, and 10,563 cuts.
- The median segment has 1 edit; the mean is 1.9–2.2. **63–67 % are single edits** in every family and split.
- Sessions have 2.7–4.0 segments each.

**Are the labelled sessions typical?**

| Edits | Cut rate | Median gap | Median jump | Expected rate $\bar p$ of the score |
|---|---:|---:|---:|---:|
| all edits (k ≥ 1), 25,966 | 0.407 | 51 s | 4.5 lines | 0.320 |
| edits of labelled sessions, 1,115 | 0.285 | 37 s | 3.5 lines | 0.279 |
| edits inside labelled units, 658 | 0.252 | 38 s | 3.5 lines | 0.270 |

**Causal variant** (anchor after each edit; the segment start from the prefix-only optimum against the retrospective one)
- **The frozen rule** gives the same start for 100 % of anchors, by construction.
- **The planned full model** (location cost + gap score, λ = 0.03, β = −0.5) gives a different start for 4.5–4.7 % of anchors:
  - 3.0–3.1 % get a window that is too long, because a boundary is not yet visible;
  - 1.5–1.6 % get a window that is too short, because a cut is later undone.

**Short gaps.** The cut rate is 0.036 at 0 s ties (84 edits), 0.079 at 1–9 s (430) and 0.414 at 10 s or more. The LLM labelled 2 of the 16 short-gap units as boundaries.

**Test check** (57 units, 13 boundaries, 6 streams)
- The frozen rule scores F1 0.357. The label-free model scores 0.182 and session cuts only score 0.
- The location-cost variants score 0.400 and 0.357.
- The best-F1 thresholded setting scores 0.350.

**Runtime.** About 1.5 minutes. The cross-validation grid (561 settings × 83 sessions) takes 6 s, and segmenting every session retrospectively and causally takes under 1 s.

## 4. Interpretation

1. **The LLM's boundaries are partly predictable from gap and location jump, and labels beat a label-free change-point model.** Confidence: medium. F1 is 0.46 against 0.27 for random cuts at the same rate, and the gain over the label-free model is +0.078, with an interval above zero.
2. **Location as a segment property adds nothing over location as a transition feature.** Confidence: medium (465 units). This answers run_0002 §5.4's step-2-against-step-4 question in favour of the simpler model. The segment cost also costs causal stability: about 1 in 20 anchors would get a different context window.
3. **F1 is a weak guide to β.** Confidence: high. F1 barely changes across cut rates from 0.3 to 0.55, and its optimum cuts about twice as often as the LLM. β is really a choice of granularity, which the matched-rate rule ties to the LLM's.
4. **Pk and WindowDiff are unusable at this granularity.** Confidence: high. The LLM's segments are about 2.7 snapshots long, so the window is $k = 1$, and both measures reduce to accuracy, which rewards never cutting.
5. **Most segments are single edits.** Confidence: high that this is what the frozen rule produces; open whether it is what the research needs. Two causes:
   - a third of sessions have only 1–2 edits;
   - the labelled sessions have shorter gaps than the population, so a β matched on them over-cuts the population (41 % of edits cut against 32 % expected).
6. **The test check agrees in direction but not in size.** Confidence: low (13 boundaries). Labels still beat no labels. The frozen rule's test F1 (0.36) is below its cross-validated F1 (0.46). The test numbers of earlier rule versions were seen during development (disclosed in the notebook).

## 5. Implications for data engineering

- **Use** `segments.parquet` and `edit_segments.parquet` (`outputs/data_engineering/05_changepoint_segmentation/`).
  - `segments.parquet` has one row per segment: session, stream, split, family, `start_k`, `end_k`, `n_edits`, the first and last obs, the median location and the line work.
  - `edit_segments.parquet` has one row per edit: `segment_index`, `segment_start_k`, `causal_start_k` and `causal_cuts_differ`.
  - `provenance.json` records the frozen method, β, λ and the coefficients.
- **For context selection (rule 2), use `causal_start_k`.** For the frozen rule it equals the retrospective start.
- **My calls:**
  - β is chosen by the matched-rate rule.
  - The ladder is frozen at the last rung that beats its predecessor (parsimony).
  - The first edit of a session is never a cut.
  - Labels that cross session cuts are left out.
  - Short-gap edits are not merged: they would change only 0.4 % of cuts, but merging them would mean choosing which snapshot represents the pair.
  - run_0002's hard cut at file switches is not applied.
- **Open decisions for the researcher:**
  1. **Granularity.** β can be matched on the labelled sample (as here), matched on the population's expected boundary rate (fewer, longer segments), or set by what notebook 06's typology needs. The segment counts of notebook 08 depend directly on this choice.
  2. **The unit of typology.** With two-thirds single-edit segments, notebook 06 could type segments of at least a minimum size, or type sessions.
  3. **A new labelled sample**, drawn to match the population's gaps and jumps, would remove the calibration mismatch and give a cleaner test set than 6 streams.
- **Not done:**
  - CROPS (the plot of segments against β is a plain grid sweep);
  - nested cross-validation;
  - context linking (run_0002 §5.5);
  - kernel change-point methods.

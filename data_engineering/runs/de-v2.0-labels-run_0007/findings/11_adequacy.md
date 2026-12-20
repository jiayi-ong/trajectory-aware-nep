# 11 · Adequacy: findings

Date: 2026-12-14; interpretation of this run 2026-12-19. Notebook: [`notebooks/11_adequacy.ipynb`](../notebooks/11_adequacy.ipynb). Tables:
`results/11_adequacy_*.csv`. Code: `src/nep_data/precision.py` (`effective_sample_size`, `icc_anova`), tested in
`tests/unit/test_data_precision.py`. Rule: [`protocol.md`](../protocol.md) DR-11.

**Status: run `de-v2.0-labels-run_0007`** ([run note](../../../runs/de-v2.0-labels-run_0007/README.md)). The split and target-size results do not depend on the labels.
The stratum cells do.

## 1. Question

Which reporting cells hold enough independent information to estimate a proportion to within ±0.10?

**Why it matters.** Anchors of one developer are alike, and the developer weights give heavy developers less weight
per anchor. A cell can hold thousands of anchors and still carry the information of a few dozen. Cells below the
gate must be read as descriptive, not compared
([`docs/data-engineering.md`](../../../../docs/data-engineering.md) §13, §14).

## 2. Data read

- **Notebook 10's manifest:** 37,277 anchors.
- **The anchor and target texts** (04).
- **ρ:** the ANOVA ICC(1) by developer of the no-change line Jaccard, estimated on train and validation (33,081
  anchors).
- **n_eff:** the weighted, clustered effective sample size of DR-11.
- **Gate:** a half-width of at most 0.10, under `w_developer`.
- **Horizons:** h = 1 and h = 4. At each h, only the anchors observed at that h count.

## 3. Observations

**ρ.**

| ρ estimated on | Value |
|---|---:|
| train | 0.138 |
| validation | 0.183 |
| test | 0.188 |
| train + validation (used) | 0.142 |

**Whole splits, h = 1.**

| Split | Anchors | Developers | n_eff (`w_developer`) | Half-width | Half-width, `w_developer_work` |
|---|---:|---:|---:|---:|---:|
| train | 29,005 | 905 | 2,372 | 0.020 | 0.023 |
| validation | 4,076 | 113 | 308 | 0.056 | 0.067 |
| test | 4,196 | 112 | 301 | 0.057 | 0.065 |

At ρ = 0.5, the test half-width would be 0.074.

**Test by target-size bin.**

| Target (lines) | Anchors | Developers | Observed, h = 1 | Half-width, h = 1 | Observed, h = 4 | Half-width, h = 4 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 116 | 33 | 97 % | 0.22 | 85 % | 0.20 |
| 2–5 | 2,041 | 95 | 99 % | 0.08 | 80 % | 0.07 |
| 6–20 | 1,195 | 91 | 99 % | 0.09 | 76 % | 0.08 |
| 21–100 | 537 | 63 | 96 % | 0.13 | 66 % | 0.12 |
| > 100 | 307 | 45 | 52 % | 0.14 | 24 % | 0.19 |

**Stratum × family.**

| Split | Cells | Adequate, h = 1 | Anchors in adequate cells |
|---|---:|---:|---:|
| train | 12 | 7 | 95 % |
| validation | 11 | 2 | 72 % |
| test | 12 | 1 | 40 % |

- **The one adequate test cell** is T2 "opener, several steps" in Python: 61 developers, half-width 0.071.
- **The closest misses** are T2 in JS/TS (0.112) and T4 in Python (0.104).

## 4. Interpretation

1. **Developers, not anchors, set the precision.** With ρ = 0.14, a developer with many anchors is worth at most about
   seven independent observations. Test's 4,196 anchors carry the information of about 300. Confidence high for the
   arithmetic. Confidence medium for the level: the no-change Jaccard is a stand-in for the evaluation's metrics, and
   they may cluster more by developer. The ρ sensitivity shows the split-level conclusion survives ρ = 0.5.
2. **The test split supports split-level claims and small-to-medium edits, and little more.**
   - Comparisons by type of work, by family within type, and for edits over 20 lines are descriptive in test.
   - The weakest cells are large edits. They are thin in developers, and they lose most of their follow-up to
     `uncertain` continuity (notebook 10).
   Confidence high.
3. **The gate is about one proportion on its own.** Two models scored on the same anchors are compared in pairs, which
   is usually more precise. The paired test decides such a comparison, not this gate. Confidence medium: the pairing
   gain has not been measured here.
4. **The work weight costs precision where most anchors are.** It concentrates weight on fewer, larger edits.
   Confidence high.

## 5. Implications

1. **Evaluation reports use the `adequate_h1` and `adequate_h4` columns** of `results/11_adequacy_*.csv`. Cells that
   fail are shown with their estimates and marked descriptive, never ranked.
2. **Large-edit persistence needs both of these before it can be read in test:**
   - more developers, which a frozen test split cannot provide;
   - a better continuity rule for large rewrites, to reduce the `uncertain` share.
   Until then it is a train/validation diagnostic.
3. **Re-estimate ρ from the evaluation's own per-anchor scores** once the first model is scored on validation. If it
   exceeds about 0.5, the split-level gate should be re-checked.
4. **Better labels would not fix the thin cells.** They would redraw the types, but test keeps its 112 developers.
   Plan the main claims at split level.

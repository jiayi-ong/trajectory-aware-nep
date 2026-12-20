# 03 · Splits: findings

Date: 2026-12-14. Notebook: [`notebooks/03_splits.ipynb`](../notebooks/03_splits.ipynb). Tables:
`results/03_splits_*.csv`. Code: `src/nep_data/splits.py`, tested in
`tests/unit/data_engineering/test_data_splits.py`. Rule: [`protocol.md`](../protocol.md) DR-03.

## 1. Question

Can the developers be split into train, validation and test before anything is fitted, so that:
- no developer, developer cluster or file text crosses splits;
- no developer whose windows were labelled for the change-point detector is in test;
- the proportions are the paper's 80 / 10 / 10 of developers?

How balanced is the resulting test split, by family, size band and concentration?

**Why it matters.** Test scores must not draw on code the models or the detector have seen. The split unit therefore
has to be the unit that carries dependence, and the split must be fixed before results exist
([`docs/data-engineering.md`](../../../../docs/data-engineering.md) §13, §16.2).

## 2. Data read

- **Clean streams** of notebook 01: 1,141 developers, 3,265 streams and 41,834 states.
- **Developer clusters** of EDA notebook 03: 84 developers in 30 clusters of 2–12 developers.
- **Units:** 1,087 in all, the 30 clusters plus 1,057 developers alone.
- **Reserved developers:** the six window-labelling runs (`run_0003`–`run_0008`) list the same 153 reserved
  developers, 123 by the hash rule and 30 by cluster, in 122 units. 35 of them have labelled windows, in 55 streams.
- **Volume bins:** units are binned by their clean states at the quartiles and the 90th percentile. The edges are
  4, 10, 29 and 77.4 states.
- **Seed:** `SPLIT_SEED` = 20261214. The draw was made once.

## 3. Observations

**The split meets every constraint.**
- Every developer, unit, stream and state is in exactly one split.
- All 40,360 distinct state texts fall in one split each.
- No reserved or labelled developer is in test.

| Split | Developers | Units | Clusters | Reserved | Labelled | Streams | States | Changed steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 913 | 863 | 26 | 143 | 34 | 2,605 | 32,542 (77.8 %) | 29,005 |
| validation | 114 | 112 | 2 | 10 | 1 | 344 | 4,543 (10.9 %) | 4,076 |
| test | 114 | 112 | 2 | 0 | 0 | 316 | 4,749 (11.4 %) | 4,196 |

**Developers split exactly 80 / 10 / 10. States split 77.8 / 10.9 / 11.4.**

**Test is concentrated in a few heavy developers.**
- In test, the top developer holds 14.5 % of the states and the top ten hold 57.4 %.
- In validation, the top developer holds 25.8 % and the top ten 60.2 %.
- In train, the top developer holds 6.1 % and the top ten 20.2 %.
- The median developer has 10 states in every split.
- The heaviest developer in the data (1,971 states) is in train.

**Family and size band shares differ between splits** (shares of each split's states):

| Family, size band | Train | Validation | Test |
|---|---:|---:|---:|
| python, < 10k chars | 61.0 % | 58.7 % | 68.3 % |
| python, ≥ 10k chars | 10.9 % | 25.2 % | 11.3 % |
| js_ts, < 10k chars | 23.4 % | 14.5 % | 19.1 % |
| js_ts, ≥ 10k chars | 4.4 % | 1.5 % | 1.0 % |
| unknown | 0.2 % | 0.1 % | 0.3 % |

**Window streams** (the 41 streams that are a capture window of the IDE) are 32 in train, 6 in validation and 3 in
test.

## 4. Interpretation

1. **The split is clean of the leakage it was built to prevent.** Confidence high: every constraint is asserted on
   the full data.
2. **Test's balance by family and size depends on a handful of developers.**
   - The share differences in §3 are of the size that a few heavy developers can produce. For example, JS/TS files of
     10k characters or more are 1.0 % of test's states, against 4.4 % of train's.
   - This is a property of developer-disjoint splitting on heavy-tailed data, not of this seed. Developers range
     from 1 to 1,971 states. Confidence high for the mechanism.
   - Under the protocol's developer-balanced weights, each test developer counts once, so the heavy developers do
     not dominate the primary estimates.
3. **Test is small for subgroup claims.** It holds 114 developers and only 2 clusters.
   - Only a few test developers have JS/TS files of 10k characters or more, so estimates for that cell will be wide.
   - Notebook 11 measures which cells are adequate.

## 5. Implications

1. **Freeze this split.** Every later notebook reads `data/processed/splits/developer_splits.parquet` and does not
   re-draw.
2. **Report test results developer-balanced, and by family.** Treat cells with few test developers as descriptive.
   Notebook 11 sets which cells clear the half-width gate.
3. **The change-point detector may use only train and validation developers.**
   - 35 labelled developers sit in train and validation.
   - New label runs must draw from the same reserved set. A different reserved set would need a new split, which
     notebook 07 asserts against.
4. **Validation's composition differs from test's.** For example, Python files of 10k characters or more are 25.2 %
   of its states, against 11.3 % in test. Model selection on validation should also use developer-balanced
   weights, so that its heaviest developer, with a quarter of its states, does not decide.

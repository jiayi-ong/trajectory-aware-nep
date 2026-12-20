# 08 · Cut detector: findings

Date: 2026-12-14; interpretation of this run 2026-12-19. Notebook: [`notebooks/08_cut_detector.ipynb`](../notebooks/08_cut_detector.ipynb). Tables:
`results/08_cut_detector_*.csv`. Code: `src/nep_data/cut_model.py`, tested in
`tests/unit/data_engineering/test_data_cut_model.py`. Rule: [`protocol.md`](../protocol.md) DR-08.

**Status: run `de-v2.0-labels-run_0007`** ([run note](../../../runs/de-v2.0-labels-run_0007/README.md)). **The adequacy gate is not passed:** detector-test holds 7
"yes" from 5 developers, against the required 40 from 20. Every held-out figure is provisional.

## 1. Question

What is the least complex detector of the teacher's intent cuts that the labels support?
- How well does it agree with the teacher on developers it never saw?
- How many cuts does it make under the three thresholds?

**Why it matters.** The cuts define the segments and strata of notebook 09. A detector more complex than its
evidence would hide how little the labels can teach ([`docs/data-engineering.md`](../../../../docs/data-engineering.md)
§9). Held-out developers must be used once, or the agreement is overstated (§10).

## 2. Data read

- **Notebook 07's feature table:** 32,757 population steps. 259 are labelled: 235 decided, 42 of them "yes".
- **Splits.**
  - Detector-dev: 12 developer clusters, with 203 decided labels and 35 "yes".
  - Detector-test: 5 clusters, with 32 decided labels and 7 "yes". It was drawn with `DETECTOR_SPLIT_SEED` =
    20261217.
- **Nested grouped CV:** 5 × 5 folds, `CV_SEED` = 20261218, λ ∈ {0.1, 1, 10, 100}.
- **Bootstrap:** 1,000 resamples of clusters, `BOOTSTRAP_SEED` = 20261219.
- **Tree leaf size:** `TREE_MIN_LEAF` = 10, a setting the protocol left open, fixed before the tree was fitted.

## 3. Observations

**The ladder adopts R1, logistic regression on the gap alone:**

| Rung | AP (out of fold) | 95 % interval | Compared with | Gain | Gain interval | Adopted |
|---|---:|---|---|---:|---|---|
| R0 valley rule | 0.28 | 0.16–0.42 | | | | |
| R1 gap | 0.52 | 0.41–0.71 | R0 | +0.24 | 0.16–0.37 | yes |
| R2 all features | 0.46 | 0.32–0.64 | R1 | −0.06 | −0.21–0.07 | no |
| R3 + previous step | 0.48 | 0.34–0.67 | R1 | −0.03 | −0.22–0.12 | no |
| depth-3 tree | 0.43 | | R1 | −0.09 | −0.23 to −0.02 | no |

- **The tree trigger fired.** `log_units` and `prev_log_line_work` each missed by more than 0.10 in 3 of 10
  deciles.
- **The tree it tried scored worse.** Deciles hold about 20 steps, so misses of this size are expected by chance.

**Held-out agreement with the teacher (provisional):**

| Measure | Value |
|---|---:|
| decided steps (yes) | 32 (7) |
| precision / recall / F1 | 0.33 / 0.71 / 0.45 |
| average precision | 0.68 |
| boundary F1 (±1 step) | 0.44 |
| detector's cut rate on the teacher's `unclear` steps | 71 % |

- **What the sample is.** All 32 held-out decided steps come from large files (≥ 10k characters).
- **Comparison.** The teacher's own repeat agreement on "yes" is κ = 0.90 (notebook 07). The detector is far from
  that.

**The frozen detector.**
- **Model:** p = σ(−1.82 + 1.08 · z), where z is the standardised log gap. It was refitted on all decided labels with
  λ = 1.

| Variant | Teacher rate (weighted) | Threshold on p | Equivalent pause | Share cut, reserved population | Share cut, all population |
|---|---:|---:|---:|---:|---:|
| primary | 19.0 % | 0.258 | ≥ 13.8 min | 19.0 % | 16.8 % |
| sparse | 17.6 % | 0.275 | ≥ 17.2 min | 17.6 % | 15.5 % |
| dense | 24.8 % | 0.203 | ≥ 6.4 min | 24.8 % | 22.6 % |

- **Each variant is a pause threshold.** The score depends on the gap alone, so the shortest gap cut and the longest
  gap not cut meet, as the equivalent-pause column shows. All 2,191 population steps after a pause at or above the
  7.15 h valley are cut.

- **By split.** The primary variant cuts 17.2 % of train steps, 12.6 % of validation steps and 18.0 % of test steps.

## 4. Interpretation

1. **A pause is all that these labels can teach.** The gap carries the signal. Every other declared
   feature, alone or in a tree, adds noise that lowers held-out AP. Confidence medium:
   - the ranking R1 > R2 is clear in the point estimates;
   - the R2 interval still includes 0.
   With five to ten times the labels, size and dissimilarity (AUC 0.76–0.78 alone in notebook 07) may enter.
2. **The detector over-cuts relative to the teacher.**
   - Its precision is low, 0.33 on few held-out cuts.
   - It cuts most of the teacher's abstentions.
   - On the 32 held-out steps it makes 12 errors: 10 extra cuts and 2 missed ones. Never cutting would make 7.
   Long pauses often precede steps the teacher calls continuation or cannot decide. A gap-only rule cannot tell
   them apart. It finds candidates for new work, and cannot decide single cases. Confidence low: 7 held-out
   positives.
3. **The held-out sample cannot speak for small files.** The five test clusters happen to be large-file
   developers. This is a property of a 5-cluster draw, not of the detector. Confidence high.

## 5. Implications

1. **Read the cut variants as "gap-defined segments", never as validated intent.**
   - Their boundaries are pauses of at least 13.8 minutes (primary), 17.2 (sparse) or 6.4 (dense). The teacher's
     cut rate sets each threshold.
   - Notebook 09's strata then describe work between pauses.
2. **Use the cuts to group results only.** They must not choose training examples, weight them or end follow-up, and
   nothing in the export lets them.
3. **With more labels, re-run 06 → 12 under the same rules.** The ladder decides again whether size, dissimilarity or
   location enter. The gate decides whether the held-out figures can be read.
4. **Keep the three variants in every downstream table.** The gap between sparse (15.5 %) and dense (22.6 %) is the
   teacher's own ambiguity. Results that change between them are not robust to it.
5. **Do not use `cut_rate_on_unclear` to tune anything.** It describes where the detector and the teacher's
   abstention differ.

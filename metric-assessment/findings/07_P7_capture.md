# 07 · P7 Capture granularity and clock robustness

## Question

Does a metric depend on how often snapshots were captured? The test adds identical duplicate captures, or drops intermediate captures, while keeping the prediction, $y_1$ and $y_F$ fixed.

## Data

- `exploratory_churn`, `realistic(0.6)`, 80 developers.
- Duplicate rates 0, 0.25, 0.5 and 0.75; drop rates 0, 0.25 and 0.5. Draws are shared across rates.
- Paired cluster bootstrap with 500 replicates; equivalence margin ±0.02.

## Observations

- **Unchanged under both transforms:** joint edit F1 and terminal F1 (exactly), and survival S(10). Survival is exactly unchanged by duplicates and +0.001 (−0.011, +0.012) under drops.
- **Duplicates at rate 0.75:**

  | Output | Change |
  |---|---|
  | stable F1 (k = 2) | +0.059 (+13%) |
  | stable F1 (k = 3, with or without gap allowance) | +0.027 |
  | lead hit rate | −0.044 |
  | rollback | −0.056 |
  | line burden | +0.070 |
  | durability | −0.015 |
  | ExactWithin | −0.012 |
  | mean Lead | −14% |
  | mean LeadLines | −20% |
- **Drops at rate 0.5:**

  | Output | Change |
  |---|---|
  | Future@W | −0.048 (−10%) |
  | lead hit rate | −0.046 |
  | rollback | +0.035 |
  | line burden | +0.040 |
  | durability | −0.015 |
  | stable F1 | −0.011 to −0.013 |
- **Verdicts:**
  - Pass: joint edit F1, terminal F1, survival.
  - Warn: stable F1, Future@W, ExactWithin, Lead, durability, rollback, line burden.
  - Info: LeadLines.

## Interpretation

- Every metric with a **snapshot** horizon (k, W or H) is capture-dependent, by 2–13% at extreme rates. A fixed number of snapshots covers a variable amount of development.
- The **work clock** (changed lines) removes the dependence for survival, which uses it throughout.
- **LeadLines** reports its lead in changed lines but confirms a hit over $k$ snapshots, so it remains capture-dependent. Its relative change is even larger than Lead's.
- Raising $k$ from 2 to 3 halves stable F1's sensitivity to duplicates. The gap allowance adds nothing measurable here. This test cannot show its benefit, because the simulator produces no capture-artefact disappearances.

## Implications

- Compare models on snapshot-horizon metrics only on the same captured data. Never pool across capture tools or rates.
- Consider work-clock horizons (W, H, k in changed lines) for the temporal metrics. LeadLines would need a work-clock confirmation rule to deliver what its name promises.
- Prefer k = 3 over k = 2 for stable F1 if capture density varies.

# 05 · P5 Degenerate strategies and missing outputs

## Question

Can a strategy that does no real prediction beat a skilled model on a metric? Do invalid outputs, random or informative, bias the metrics?

## Data

- `exploratory_churn`, 114 developers, 1,000 paired cluster-bootstrap replicates.
- Reference: `realistic(0.6)`.
- Degenerate strategies: `no_change`, `repeat_last`, `hallucinator` and `over_editor`.
- Missing outputs:
  - random, 30% invalid;
  - informative (`on_miss`): half of the would-be-wrong outputs invalid.
- Re-test of single-dataset fails over 20 independent model draws.

## Observations

- **Degenerate strategies that beat the reference:**
  - `no_change` and `repeat_last` beat it on FIR, unnecessary lines and (`no_change`) worsening rate.
  - `over_editor` beats it on joint and location F1 (+0.018, +0.015) and loses on 15 other metrics.
  - No other wins.
- **Random missingness:** no bias in any valid-population metric. FIR and unnecessary lines first gave single-dataset fails. On re-test, their mean shifts were −0.006 and −0.014, both equivalent to 0.
- **Informative missingness:**
  - All valid-population metrics look better: F1 +0.06 to +0.07, durability +0.05, work reduction +0.16, FIR −0.16.
  - Coverage falls to 0.64.
  - EM is unchanged; survival and rollback are not significantly changed.
- **Verdicts:**
  - Pass: EM, coverage, ExactWithin, survival, rollback.
  - Warn: all others.
  - No fails.

## Interpretation

- Harm metrics are won by doing nothing, by design. F1 can be won by over-editing with perfect recall, again by design.
- Informative missingness inflates every metric computed on valid outputs. Only coverage reveals it.
- The first single-dataset equivalence test was too strict for metrics computed on about 280 examples. The property, absence of bias, is properly tested across replicates.

## Implications

- Report harm metrics only next to benefit metrics.
- Report coverage with every valid-population metric. When coverage differs between models, also report the scheduled-population variants (EM, ExactWithin), or treat invalid outputs as no-change predictions.
- Test bias properties across replicates, not on one dataset. (This lesson is applied in notebooks 05 and 06.)

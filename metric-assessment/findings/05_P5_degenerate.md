# 05 · P5 Degenerate strategies and missing outputs

## Question

Can a strategy that does no real prediction beat a skilled model on a metric? Do missing outputs flatter a model when they are the ones it would have got wrong?

## Data

- `exploratory_churn`, 114 developers, 1,000 paired cluster-bootstrap replicates.
- Reference: `realistic(0.6)`.
- Degenerate strategies: `no_change`, `repeat_last`, `hallucinator` and `over_editor`.
- Informative missing outputs (`on_miss`): half of the would-be-wrong outputs invalid.
- Missing outputs at random are not tested: they cannot shift a metric in expectation, and notebook 01 checks on every example that an invalid output is excluded, never scored as "no change".

## Observations

- **Degenerate strategies that beat the reference:**
  - `no_change` and `repeat_last` beat it on FIR, unnecessary lines and (`no_change`) worsening rate.
  - `over_editor` beats it on joint and location F1 (+0.018, +0.015) and loses on 15 other metrics.
  - No other wins.
- **Informative missingness:**
  - All valid-population metrics look better: F1 +0.06 to +0.07, durability +0.05, work reduction +0.16, FIR −0.16.
  - Coverage falls to 0.64.
  - EM is unchanged; survival and rollback are not significantly changed; LeadLines is unchanged.
- **Verdicts:**
  - Pass: EM, coverage, ExactWithin, LeadLines, survival, rollback.
  - Warn: all others.
  - No fails.

## Interpretation

- Harm metrics are won by doing nothing, by design. F1 can be won by over-editing with perfect recall, again by design.
- Informative missingness inflates almost every metric computed on valid outputs. Only coverage reveals it.

## Implications

- Report harm metrics only next to benefit metrics.
- Report coverage with every valid-population metric. When coverage differs between models, also report the scheduled-population variants (EM, ExactWithin), or treat invalid outputs as no-change predictions.

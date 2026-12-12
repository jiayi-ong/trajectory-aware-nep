# 06 · P6 Horizon, censoring, support and conditioning

## Question

Do the temporal metrics behave sensibly as the horizon grows? How much do complete-window populations cost on short traces? Do conditional metrics hide their support? Is Kaplan–Meier survival biased by censoring?

## Data

- `exploratory_churn`, and `short_traces` for the support comparison.
- `realistic(0.6)`, 80 developers, 500 paired cluster-bootstrap replicates.
- **Conditional trap:** `cautious` (25% of lasting next units only) against `next_oracle`.
- **Censoring:**
  - a random snapshot cut, with probability 0.5;
  - informative censoring, hiding failures with probability 0.7;
  - censoring independent on the work clock, at U(0, 30) changed lines.
- Each censoring mechanism is re-tested over 20 draws.

## Observations

- **Horizon, on a fixed population:**
  - Future@W rises from 0.354 to 0.532 over W = 1–5; ExactWithin from 0.206 to 0.276. Both are monotone.
  - On available support, small dips (−0.003).
  - The first run's common-support set was wrong. It held the examples eligible at the largest horizon, which still changed with W. It was corrected to "eligible at every horizon".
- **Support** on `short_traces`:

  | Metric | Complete window | Available follow-up | Censored share |
  |---|---|---|---|
  | ExactWithin | 0.33 | 0.75 | 0.82 |
  | durability | 0.40 | 0.53 | 0.71 |
  | lead | 0.40 | 0.74 | 0.72 |
- **Conditional trap:** `cautious` loses edit F1, stable F1 and Future@W by 0.46–0.71. It wins lead, durability, survival, rollback and line burden by 0.16–0.25, on a fifth of the eligible units.
- **Kaplan–Meier bias:**

  | Censoring | B = 10 | B = 20 |
  |---|---|---|
  | independent on the work clock | +0.001 | 0.000 (within ±0.003 at every budget) |
  | random snapshot cut | −0.013 (−0.015, −0.012) | −0.017 |
  | informative | +0.17 | +0.21 |
- **Verdicts:**
  - Pass: edit F1, stable F1.
  - Warn: Future@W, ExactWithin, lead, durability, survival, rollback, line burden.

## Interpretation

- Horizon behaviour is correct by definition once the population is fixed. Comparisons across horizons, or across datasets, must hold it fixed.
- Complete windows are honest but can leave a small, unrepresentative support on short traces.
- Conditional metrics reward caution. They cannot rank models alone.
- The KM estimator is correct. Truncation at a random **snapshot** is not independent censoring on the work clock, so it biases survival slightly downward, and informative truncation biases it strongly upward.

## Implications

- Report n eligible, or the censored share, with every temporal metric. Compare models on common support.
- Pair each conditional metric (lead, durability, survival, rollback, line burden) with a recall-type metric and its support.
- Report survival with a sensitivity analysis for censoring, for example bounds that treat censored blocks as all failing or all surviving. On DECODE, check whether session ends are associated with rollbacks.

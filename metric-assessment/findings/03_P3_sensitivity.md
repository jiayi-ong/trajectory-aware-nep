# 03 · P3 Sensitivity, dose-response and partial credit

## Question

Does each metric respond to a graded change in the skill it claims to measure, monotonically and by a large amount relative to its noise? Does it stay blind to changes it should ignore?

## Data

- `exploratory_churn`, 60 developers.
- Five doses with 6 levels each:
  - `theta`: the share of true next units included;
  - `hallucinations`: invented units;
  - `corruption`: units with one wrong line;
  - `wrong_site`: moved inserts;
  - `anticipation`: lasting future units added.
- Common random numbers across levels.
- Paired cluster bootstrap with 500 replicates; blindness margin ±0.02.

## Observations

- **Monotonicity:** every declared direction is monotone in its dose (Spearman ±1). Responsiveness is high: z from 10 to 190.
- **Declared blind spots hold:**
  - FIR, unnecessary lines and worsening rate do not respond to recall.
  - Content F1 does not respond to placement.
  - Location F1 moves by −0.011 under corruption, inside the margin.
  - Jaccard is exactly unchanged by placement.
- **Anticipation:** Future@W rises by +0.41, terminal F1 by +0.22 and lead by +0.15. Every immediate metric penalizes it: joint F1 −0.23, FIR +0.65, work reduction −0.72.
- **Conditional metrics under `theta`, declared blind:**

  | Metric | Δ | 95% interval | Result |
  |---|---|---|---|
  | durability | −0.042 | (−0.063, −0.021) | fails |
  | lead | −0.024 | | inconclusive |
  | survival | −0.007 | | inconclusive |
  | rollback | +0.022 | | inconclusive |
  | line burden | −0.032 | | inconclusive |
- **Follow-up:** on the examples eligible at both doses, durability is unchanged (0.819 and 0.821). The examples added at higher θ score 0.764.
- **Survival and rollback:**
  - blind to hallucinations (|Δ| ≤ 0.002);
  - under corruption: survival +0.18, rollback −0.17;
  - under wrong placement: survival +0.10, rollback −0.08.
- **Verdicts:**
  - Pass: 13 metrics.
  - Warn: lead, survival, rollback and line burden (inconclusive).
  - Fail: durability.

## Interpretation

- The immediate, harm and future metrics measure what they claim, with large, monotone responses and clean blind spots.
- Conditional metrics change with the model's recall because their **population** changes, not because each example is scored differently. Durability's fail is this composition effect (nep-evaluation 7.6).
- Survival and rollback only score blocks that entered the file at t+1. Wrong proposals rarely enter, so the metrics can rise as proposals get worse. This decomposition is an untested hypothesis.
- Immediate metrics alone rank an anticipating model below a myopic one. The temporal metrics are needed to credit anticipation.

## Implications

- Compare conditional metrics between models on **common support**: the examples or blocks eligible for both. Report n eligible next to them.
- Never report survival or rollback without an entry rate and a metric that does not condition on entry (durability on common support, or line burden).
- Report location and content F1 with joint F1.
- Use Jaccard only as a control: its range is compressed to about 0.02.

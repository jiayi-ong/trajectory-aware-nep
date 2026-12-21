# 09 · P9 Estimability, uncertainty and aggregation

## Question

At DECODE's test-split size (114 developers), is each metric's cluster-bootstrap interval honest? How large is its design effect, and how much power does it have to separate two models?

## Data

- **Bootstrap world:** 800 simulated developers on `exploratory_churn`, scored once under `realistic(0.8)` and `realistic(0.6)`. The pool value is the truth.
- 400 replicate datasets of 114 developers, drawn with replacement; 500 cluster-bootstrap replicates each.
- 17 metrics. Survival and LeadLines are excluded, because their primary outputs are not ratios of sums.

## Observations

- **Coverage** of 95% paired-difference intervals:
  - 0.917–0.965, with a mean of 0.935 over 17 metrics;
  - MC SE about 0.012 per metric;
  - SE ratio 0.92–1.03 (mean about 0.97);
  - bias at most 0.004.
- **Design effect:**
  - 2.6–2.7 for Jaccard and terminal F1: an interval that treats examples as independent would be too narrow by a factor of about 1.6;
  - 0.73–1.6 for the others.
- **Power** for the 0.8 vs 0.6 difference at 114 developers:

  | Metric | Power | MDE | True difference |
  |---|---|---|---|
  | 14 metrics | 1.00 | | |
  | FIR | 0.78 | 0.069 | 0.067 |
  | unnecessary lines | 0.39 | | |
  | rollback | 0.31 | | 0.009 |
- **Verdicts:**
  - Warn: edit F1 and content F1 (coverage), FIR and unnecessary lines (power), rollback (both).
  - Pass: the others.

## Interpretation

- The cluster bootstrap is nearly honest but about 1.5 points anti-conservative at 114 developers, consistently across metrics. This is a property of the interval method, not of particular metrics.
- Developer clustering is weak in this simulator. Real data is likely more clustered, which makes the cluster bootstrap more, not less, necessary.
- The harm metrics computed on no-edit examples are underpowered at this size, and rollback hardly separates models of different skill.

## Implications

- For model comparisons at about 114 developers, report 96% intervals, or read a difference whose 95% interval only just excludes 0 with caution.
- Never use example-level intervals. Jaccard and terminal F1 would undercover badly.
- Pool FIR and unnecessary lines across all available splits, or report them as descriptive rather than as a comparison criterion.
- Report terminal F1 with the trajectory-length distribution: its value depends on how far an example is from the end.
- Run a row-wise bootstrap Monte Carlo for survival and LeadLines before using them in model comparisons.

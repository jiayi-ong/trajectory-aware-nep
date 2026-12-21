# 06 · P6 Horizon, censoring, support and conditioning

## Question

Do the temporal metrics behave sensibly as the horizon grows? How much do complete-window populations cost on short traces? Do conditional metrics hide their support? Does the way traces end bias the retention metrics?

## Data

- `exploratory_churn`, and `short_traces` for the support comparison.
- `realistic(0.6)`, 80 developers, 500 paired cluster-bootstrap replicates.
- **Conditional trap:** `cautious` (25% of lasting next units only) against `next_oracle`.
- **How traces end**, each mechanism drawn 20 times and the shift averaged:
  - random end: a cut at a random snapshot, with probability 0.5;
  - informative end: a cut just before a predicted block is lost, with probability 0.7.
- Judged on survival at four budgets, rollback, durability and line burden.

## Observations

- **Horizon, on a fixed population:**
  - Future@W rises from 0.354 to 0.532 over W = 1–5; ExactWithin from 0.206 to 0.276. Both are monotone.
  - On available support, small dips (−0.003).
  - Common support means eligible at *every* horizon. The examples eligible at the largest horizon alone still change with W, because an example can be unavailable at a small W and eligible at a larger one.
- **Support** on `short_traces`:

  | Metric | Complete window | Available follow-up | Censored share |
  |---|---|---|---|
  | ExactWithin | 0.33 | 0.75 | 0.82 |
  | durability | 0.40 | 0.53 | 0.71 |
  | lead | 0.40 | 0.74 | 0.72 |
- **Conditional trap:** `cautious` loses edit F1, stable F1 and Future@W by 0.46–0.71. It wins lead, durability, survival, rollback and line burden by 0.16–0.25, on a fifth of the eligible units.
- **How traces end** (mean shift, cut − full):

  | Output | Random end | Informative end |
  |---|---|---|
  | survival S(10) | −0.013 (−0.015, −0.011) | +0.184 (0.179, 0.188) |
  | survival S(20) | −0.018 | +0.220 |
  | rollback (lower is better) | −0.000 | −0.164 (−0.168, −0.161) |
  | durability | −0.002 | +0.017 |
  | line burden (lower is better) | −0.002 | −0.047 |

  Under the random end, every shift is inside ±0.03. Under the informative end, every metric moves toward a better-looking model.
- **Verdicts:**
  - Pass: edit F1, stable F1.
  - Warn: Future@W, ExactWithin, lead, durability, survival, rollback, line burden.

## Interpretation

- Horizon behaviour is correct by definition once the population is fixed. Comparisons across horizons, or across datasets, must hold it fixed.
- Complete windows are honest but can leave a small, unrepresentative support on short traces.
- Conditional metrics reward caution. They cannot rank models alone.
- Traces that end at random barely move the retention metrics. Traces that end because an edit was abandoned flatter all of them, survival and rollback most (about 0.16–0.18), line burden less and durability least. Rollback is no more robust than survival: the traces that would show a rollback leave its complete-window population.

## Implications

- Report n eligible, or the censored share, with every temporal metric. Compare models on common support.
- Pair each conditional metric (lead, durability, survival, rollback, line burden) with a recall-type metric and its support.
- Report any retention metric with a check of how traces end. On DECODE, test whether trace ends are more common right after a rollback. If they are, prefer durability or line burden, which this bias affects least.

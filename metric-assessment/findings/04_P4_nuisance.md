# 04 · P4 Nuisance invariance

## Question

Is a metric unchanged when the file changes in ways that say nothing about the model? The changes tested are unrelated code before the edits (`shift`), unrelated code after them (`scaffold`), and an unrelated later edit (`unrelated_edit`).

## Data

- `exploratory_churn`, `realistic(0.6)`, 114 developers.
- The predictions are fixed, and the transforms are applied to the anchor, the prediction and the futures.
- TOST equivalence on 90% paired cluster-bootstrap intervals (1,000 replicates). Margins: 0.01 on proportions, 0.05 lines for unnecessary lines and 0.5 lines for LeadLines.

## Observations

- **`shift` and `scaffold`:**
  - All metrics except Jaccard pass equivalence, with |Δ| ≤ 0.0007 and at most 0.1% of examples changed.
  - Line Jaccard rises by +0.006 and +0.008, with 70% of examples changed.
- **`unrelated_edit`** (about 8 changed lines from $y_2$ on):

  | Group | Effect |
  |---|---|
  | immediate metrics | unchanged |
  | stable F1, lead hit rate, durability, rollback, line burden | unchanged (±0.001) |
  | Future@W | −0.056 |
  | ExactWithin | −0.065 |
  | terminal F1 | −0.030 |
  | survival S(10) | **0.684 → 1.000** |
  | LeadLines median | **4 → 7 lines** |
- **Verdicts:**
  - Warn: Jaccard, survival, LeadLines.
  - Pass: all others.
  - No fails.

## Interpretation

- The anchor-relative definitions (edits, `retention_v1`) are invariant to unrelated code and shifted line numbers.
- Jaccard depends on file length, as expected of a scaffold-dominated metric.
- The work clock counts unrelated activity. One unrelated function pushes every failure beyond the budget, making S(10) uninformative. This is the cost of the capture robustness seen in P7.
- The future-alignment metrics register later work that the model could not have predicted. This is by design, but it means they mix model skill with how much unrelated work follows.

## Implications

- Keep Jaccard only as a negative control.
- Survival and LeadLines should not use a whole-file work clock. Candidates:
  - a **local** clock: changed lines within a window around the block;
  - progress measured only on lines of the edit's own function.

  Until then, compare survival only between models on identical trajectories, and report it at several budgets.
- Report Future@W and terminal F1 with the amount of later work, or restrict them to the edit's region.

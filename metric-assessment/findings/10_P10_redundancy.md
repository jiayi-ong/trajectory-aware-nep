# 10 · P10 Redundancy and complementarity

## Question

Which metrics rank model pairs the same way, and which disagree? The statistic is computed on oriented paired differences, not raw scores.

## Data

- `random_policy_grid(16)` × `exploratory_churn`, `stable_build` and `rollback_heavy`, 40 developers each: 360 policy pairs.
- Spearman ρ of oriented differences, with intervals from 1,000 policy-resampling replicates.
- Rank-reversal rates with ε = 0.005.
- Follow-up (exploratory): the same matrix on the 11 construct presets of notebook 02.

## Observations

- **On the grid:** 16 of 20 metrics are redundant, with a lower bound of |ρ| ≥ 0.9 against some other metric.
- **Not redundant:** survival and rollback (ρ = 0.90 with each other), LeadLines (reverses in 70–86% of pairs), and coverage (constant).
- **On the presets,** these pairs stay redundant:

  | Pair | ρ |
  |---|---|
  | joint and location F1 | 0.999 |
  | survival and rollback | 0.99 |
  | FIR and unnecessary lines | 0.99 |
  | lead and line burden | 0.97 |
  | Future@W and terminal F1 | 0.96 |
  | joint and stable F1 | 0.96 |
- **Separated by the presets:**

  | Pair | ρ |
  |---|---|
  | work reduction and worsening rate | 0.81 |
  | durability and ExactWithin | 0.82 |
  | durability and Future@W | below 0.9 |
  | EM and content F1 | 0.88 |

## Interpretation

- On generic skill variation, almost every metric agrees. That says little about whether the metrics measure distinct constructs.
- The pairs that stay redundant on construct-targeted contrasts are candidates for consolidation. This conclusion is conditional on the simulator, which cannot separate some constructs, such as final-state alignment from intermediate-state alignment.
- LeadLines is descriptive and should not be used to rank models.

## Implications

Candidate consolidations, to be confirmed on DECODE model outputs:

- Keep joint F1 primary, and report location and content F1 only as its diagnostic decomposition.
- Keep FIR, and report unnecessary lines as its magnitude.
- Keep one of lead and line burden; line burden also counts the cost side.
- Keep one of Future@W and terminal F1.
- Keep one of survival and rollback; rollback is simpler and does not need Kaplan–Meier.

Keep durability next to Future@W and ExactWithin, and work reduction next to worsening rate.

# 02 · P2 Construct validity

## Question

Does each metric separate policies that differ in the construct it claims to measure, in the direction declared in `docs/metric-definitions.md` (section 6)? Does it rank policies like the latent quantity it stands for?

## Data

- **Known groups:**
  - 11 policies on `exploratory_churn`, 114 developers;
  - paired cluster bootstrap with 1,000 replicates;
  - margins of 0.02 on proportions and 0.1 lines on unnecessary lines.
- **Other scenarios:** `stable_build` and `rollback_heavy` at 60 developers, checked for sign agreement only.
- **Criterion:**
  - 20 random policies at 40 developers;
  - Spearman correlation with a latent analog (next F1, durable-hit rate or durability);
  - a policy bootstrap with 2,000 replicates.

## Observations

- **Known-group comparisons:**
  - All 22 key comparisons pass.
  - Of the other 104, 76 pass and 28 carry no hypothesis.
  - None fails and none is inconclusive.
- **Effects** (Δ = A − B, 95% interval):

  | Contrast | Metric | Δ |
  |---|---|---|
  | `next_oracle` − `over_editor` | edit F1 | +0.458 (0.449, 0.467) |
  | | FIR | −0.856 |
  | | unnecessary lines | −4.04 |
  | | line burden | −0.467 |
  | `next_oracle` − `wrong_site` | location F1 | +0.378 |
  | | content F1 | +0.0002 (0.000, 0.0005) |
  | | line Jaccard | 0 exactly |
  | `next_oracle` − `partial_content` | content F1 | +0.058 |
  | | location F1 | +0.009 (0.006, 0.012), inside the margin |
  | `stable_oracle` − `transient_chaser` | stable F1 | +0.999 |
  | | durability | +0.611 |
  | | survival S(10) | +0.809 |
  | | rollback | −0.884 |
  | | line burden | −0.843 |
  | `anticipator_2` − `hallucinator` | Future@W | +0.514 |
  | | lead hit rate | +0.998 |
  | | edit F1 | 0 |
- **Other scenarios:** every directional expectation has the expected sign on `stable_build` and `rollback_heavy`.
- **Criterion** (Spearman ρ, 95% interval):

  | Metric | Latent analog | ρ |
  |---|---|---|
  | immediate metrics (EM, Jaccard, edit, location and content F1, work reduction) | next F1 | 0.91 to 0.98 |
  | FIR | next F1 | −0.74 (−0.89, −0.47) |
  | unnecessary lines | next F1 | −0.76 |
  | worsening rate | next F1 | −0.87 |
  | lead hit rate | durable-hit rate | 1.00 |
  | ExactWithin | durable-hit rate | 0.83 |
  | stable F1 | durable-hit rate | 0.66 (0.33, 0.84) |
  | Future@W | durable-hit rate | 0.68 (0.14, 0.96) |
  | terminal F1 | durable-hit rate | 0.66 (0.12, 0.96) |
  | durability | durability | 1.00 |
  | line burden | durability | −0.93 |
  | rollback | durability | −0.36 (−0.75, 0.15) |
  | survival | durability | 0.05 (−0.44, 0.58) |
- **Verdicts:**
  - No metric fails.
  - Warn from the criterion check: FIR, stable F1, Future@W, terminal F1, survival and rollback.
  - All others pass.

## Interpretation

- Every metric moves in its declared direction on the contrasts it was designed for.
- The planned blind spots behave as documented. Jaccard and content F1 cannot see a misplaced edit, and location F1 cannot see corrupted text. Together with joint F1, location and content F1 split a miss into a wrong-place error and a wrong-text error.
- The criterion check partly measures alignment. For lead and durability, the latent analog is the same quantity read from ground truth instead of text, so ρ = 1 mostly confirms the alignment. P8 tests this directly.
- Survival and rollback condition on blocks already present at t+1, so they do not rank policies by unconditional durability. This is their documented design, not an error. It does mean neither can be reported alone.
- Stable F1, Future@W and terminal F1 mix immediate precision with durability. A moderate correlation with a pure durability quantity is therefore expected.

## Implications

- Report survival and rollback only with their entry counts and a retention metric that does not condition on entry (durability or line burden).
- Read stable F1, Future@W and terminal F1 as *alignment with lasting edits*, not as durability measures.
- Report location and content F1 next to joint F1, because they explain its misses.

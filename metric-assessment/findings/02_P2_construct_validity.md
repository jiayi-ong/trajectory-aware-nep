# 02 · P2 Construct validity

## Question

Does each metric separate policies that differ in the construct it claims to measure, in the direction declared in `docs/metric-definitions.md` (section 6)?

## Data

- **Known groups:**
  - 11 policies on `exploratory_churn`, 114 developers;
  - paired cluster bootstrap with 1,000 replicates;
  - margins of 0.02 on proportions and 0.1 lines on unnecessary lines.
- **Other scenarios:** `stable_build` and `rollback_heavy` at 60 developers, checked for sign agreement only.
- **No criterion check.** Most metrics have no exact latent counterpart, so a weak correlation with a stand-in could not separate a flawed metric from a mismatched comparison. Where an exact counterpart exists (lead, durability), notebook 08 compares text and truth directly.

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
- **Survival and rollback on pairs without a declared sign:** the better model looks worse on both.

  | A − B | survival S(10) | rollback |
  |---|---|---|
  | `next_oracle` − `wrong_site` | −0.096 | +0.080 |
  | `next_oracle` − `partial_content` | −0.162 | +0.149 |
  | `realistic(0.8)` − `realistic(0.4)` | −0.019 | +0.028 |
- **Verdicts:** every metric passes.

## Interpretation

- Every metric moves in its declared direction on the contrasts it was designed for.
- The planned blind spots behave as documented. Jaccard and content F1 cannot see a misplaced edit, and location F1 cannot see corrupted text. Together with joint F1, location and content F1 split a miss into a wrong-place error and a wrong-text error.
- Survival and rollback condition on blocks already present at t+1. Invented edits never enter, so they do not move these metrics, as declared. Wrong or misplaced edits rarely enter either, so the blocks that remain are the right ones, and the better model can look worse. This is their documented design, not an error, and the population effect is isolated in notebook 03. It does mean neither can be reported alone.
- Stable F1, Future@W and terminal F1 mix immediate precision with persistence: they reward a lasting edit only if it is also proposed without extra edits.

## Implications

- Report survival and rollback only with their entry counts and a retention metric that does not condition on entry (durability or line burden).
- Read stable F1, Future@W and terminal F1 as *alignment with lasting edits*, not as durability measures.
- Report location and content F1 next to joint F1, because they explain its misses.

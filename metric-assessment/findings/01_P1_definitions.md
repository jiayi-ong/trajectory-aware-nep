# 01 · P1 Definitional correctness

## Question

Does every metric compute exactly the quantity defined in `docs/metric-definitions.md`, including its edge cases (unavailable, censored, invalid output, ties)?

## Data

- 35 hand-built cases in `nep_assess.cases`, each with hand-derived expected values. The same cases run as unit tests (`tests/unit/test_cases.py`).
- Invariant checks on simulated data:
  - scenarios `exploratory_churn`, `short_traces` and `idle_captures`;
  - 4 policies, one with 20% invalid outputs;
  - 40 developers each.
- 57 known scores of the oracle and no-change policies.

## Observations

- All 35 cases match. They include:
  - an empty denominator, which gives an unavailable value;
  - censoring of short traces;
  - an equal-work tie, which counts as not worse;
  - an early hit on a short trace, which is censored;
  - S(B) beyond the observed progress, which is unavailable.
- **Invariants:** 0 violations. On every evidence row:
  - censoring happens exactly when the follow-up is too short;
  - an invalid output is unavailable in valid-population metrics;
  - every non-ok row gives a reason;
  - proportions stay in [0, 1].
- **Known scores:** all 57 match. `next_oracle` scores 1 on every immediate accuracy metric and 0 on every harm metric.
- **Verdict:** all 20 metrics pass.

## Interpretation

The code implements the definitions as written. P1 tests faithfulness, not whether the definitions are good. Two choices that pass here have consequences tested later:

- An abstention is unavailable, not a perfect score (P5).
- Complete-window populations drop short traces (P6).

## Implications

- Later properties can treat each registry metric as the documented quantity.
- A rare edge case that the simulator never produces could still be untested. The hand-built cases cover the edge cases that could be named in advance.

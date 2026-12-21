# 00 · Simulator check

## Question

Is the simulator reproducible and independent of generation order? Is it calibrated to DECODE's published shape, and does each scenario move only its own lever?

## Data

- Scenarios: all eight presets in `configs/scenarios.yaml`. Calibration is checked on `exploratory_churn`.
- Policies: `next_oracle` and `no_change`.
- Size: 114 developers; seed 20261211.
- Calibration targets: the EDA findings on DECODE (median length, pairs per trajectory, trajectories per developer, removal share of first edits).

## Observations

- **Reproducibility:** all four checks pass.
  - The same seed gives identical text.
  - Another seed gives different text.
  - A developer regenerated alone matches the full run.
  - Predictions are identical on rerun.
- **Calibration (`exploratory_churn`):**

  | Quantity | Simulated | DECODE |
  |---|---|---|
  | median snapshots per trajectory | 4 | 4 |
  | removal share of first edits | 0.212 | 0.214 |
  | trajectories per developer | 5.6 | 5 |
  | mean pairs per trajectory | 6.4 | 9.19 |
- **Scenario control:**
  - `idle_captures`: idle share 0.44, against 0.07 in the reference.
  - `large_edits`: mean of 4.5 lines per unit, against 2.0.
  - `short_traces`: median of 2 snapshots.
  - `rollback_heavy`: rollback share 0.17.
  - `refactor_partial`: modification share 0.17.
- **Cost:** about 0.4 s to simulate, 0.6 s to predict and 4.3 s to score all 20 metrics, per 1,000 examples.

## Interpretation

- Every result in notebooks 01–11 can be regenerated from its `resolved_config.yaml` and commit alone.
- The simulated data matches DECODE's shape in the quantities that could be compared. The mean length is lower on purpose: the 25-snapshot cap trims the heavy tail to bound runtime. As a result, long horizons, and survival at large budgets, are under-represented.
- Repeated, generic lines exist in every scenario, so alignment ambiguity is never absent. It is strongest in `repeated_text` (see P8).

## Implications

- Every later verdict is conditional on this generative model, which has:
  - single-file edits;
  - latent units with disjoint footprints;
  - insert-only hallucinations;
  - no moves or nested edits.
- Effects found here need confirming on DECODE before they are claimed about real models.
- Raising the length cap would make long-horizon results more representative, at a roughly proportional runtime cost.

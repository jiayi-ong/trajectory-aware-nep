# 08 · P8 Validity of the retention alignment

## Question

Eight metrics rest on `retention_v1`, which reads from text alone whether a predicted block is still in place. Does it agree with the simulator's latent truth? Where it fails, how much bias do the metrics inherit?

## Data

- Scenarios: `exploratory_churn`, `repeated_text` (half of all lines generic), `refactor_partial` and `large_edits`.
- `realistic(0.6)`, 60 developers per scenario.
- Every predicted block mapped to exactly one latent change, at offsets h = 1–3.

## Observations

- **Mapped share** of blocks: 0.977 (`repeated_text`) to 0.9996.
- **Sensitivity** of "present" (ρ = 1): 0.9986 (0.9967, 0.9994) in `exploratory_churn` and 0.9861 (0.9815, 0.9895) in `repeated_text`.
- **Specificity:** 1.000 everywhere. Text never calls an absent change present.
- **Errors:** almost all are in `repeated_text`, on reverted inserts and deletions. The lowest sensitivity by operation is 0.971.
- **Inherited bias:** in `repeated_text`, durability −0.0065 (−0.0101, −0.0035) and lead hit rate −0.0090. Elsewhere, within ±0.001.
- **Verdict:** pass for all eight ρ-based metrics.

## Interpretation

- `retention_v1` is accurate, and its errors are conservative. Durability and lead read from text are at worst slightly pessimistic.
- Repeated identical lines are the one failure mode seen here, as anticipated in the definitions.
- The test cannot reach the cases expected to break line alignment on real code: moves, re-indentation and overlapping edits. The simulator does not generate them.

## Implications

- The temporal metrics can rely on `retention_v1` under the simulator's assumptions.
- Before claiming robustness on DECODE, hand-label retention for a sample of real blocks, oversampling files with many repeated lines and with moved code.
- Report the unmapped-block share as an alignment diagnostic when the metrics are run on real data.

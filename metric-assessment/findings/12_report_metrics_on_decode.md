# 12 · The report's metrics on DECODE

## Question

Do the metrics chosen for the report have support on real trajectories? How often do real next-step edits last? Is the interval behind the claim honest with about 45 developers?

## Data

- **Export** `de-v2.0-dedb4b9b020f`, training and validation splits only. The notebook stops if a test trajectory is loaded.
- **Anchors** observed for four later steps, whose current and next file have at most 3,500 characters: 10,278 anchors from 447 developers.
- **Reference scores** on the validation anchors (1,052 from 50 developers), for two predictions that need no model: the recorded next state and the unchanged file.
- **Claim rule:** 2,000 simulated test sets of 45 developers per setting, 2,000 bootstrap replicates each. Both arms get synthetic predictions from one distribution, so the true effect is 0.
- The rule for choosing the interval level was written with a smaller pilot on the same splits in view.

## Observations

- **Support:**
  - no next state equals the current one, so FIR and unnecessary lines have no value;
  - edit F1 and stable F1 at k = 4 score every anchor;
  - durability, survival, rollback, line burden and lead have no value for the unchanged file.
- **Next-step edit blocks at step 2:** 44% intact, 45% partly kept, 11% gone.
- **Stable blocks:** 44% at k = 2, 37% at k = 3, 33% at k = 4. On 63% of anchors, no block is stable at k = 4.
- **A perfect next-state prediction** scores 1.00 on edit F1, 0.53 on stable F1 at k = 4, and 0.47 on Future@W. The unchanged file scores 0 on all three.
- **False alarms of the claim rule at k = 4:**

  | Interval level | Mean of six settings | Range |
  |---|---|---|
  | 97.5% | 4.1% | 3.3–4.6% |
  | 98.5% | 2.8% | 2.4–3.2% |
  | 99% | 2.2% | 2.0–2.6% |
  | 99.5% | 1.5% | 1.0–1.8% |

- **Smallest detectable effect at 99%:** 0.028 to 0.079 at k = 4. The standard error at k = 3 is 7–9% smaller in the settings compared.

## Interpretation

- The two main metrics score the same anchors, so their difference does not mix populations.
- "Lasting" mostly means "not revised". The simulated scenarios mainly model undoing, so their effect sizes do not carry over to DECODE.
- The levels of stable F1 and edit F1 cannot be compared: their ceilings differ. Differences between arms can.
- Where no edit lasts, every proposed block only costs precision. Editing less can therefore raise stable F1, and the control at an equal number of edits is needed.
- With about 45 developers the percentile interval is too narrow. [P9](09_P9_estimability.md) saw a smaller shortfall at 114 simulated developers.
- The predictions are synthetic, and the test developers are assumed to resemble these. The false-alarm rate changes little over the settings tried. The detectable effect changes a lot.

## Implications

- Use a 99% interval for the claim, and report the smallest detectable effect with it.
- Plan for an unresolved result.
- Describe the trajectory metric as *edits kept exactly*, not *edits not undone*.
- Check `retention_v1` by hand on training or validation edits.
- Before simulated effect sizes are used again, add a scenario with DECODE's revision rate.

The chosen set is in [`decisions/2026-12-20-report-metric-set.md`](../decisions/2026-12-20-report-metric-set.md).

# Ranking flips: when a conventional and a novel metric order two conditions differently

This note explains the method behind Part 7 of `evaluation/notebooks/analysis_v1.ipynb` (design 6.7.8). It builds on `paired_tests.md`, which defines the paired difference, its bootstrap replicates and the Holm-resolved status. It is a standalone reference. It is not tied to any run and holds no results.

The research question: does the order of two models under a conventional next-edit-prediction metric change under a novel temporal metric? And if it does, is the change real or within noise?

## How to read the labels

- **[established]**: a standard statistical property, or a property of the code that a test checks.
- **[design choice]**: a decision of this pipeline, mostly taken from the design document. Another choice would also be defensible.
- **[assumption]**: something the method relies on but does not check.
- **[descriptive]**: a summary with no inferential claim.

## Symbols

Formulas are written in plain text. Every symbol used in this note is listed here.

| Symbol | Meaning |
|---|---|
| `A`, `B` (as a subscript, or in `(A,B)`) | The two conditions of a pair, called the two **arms**. |
| `c` | A **conventional** metric, from the setting `CONVENTIONAL` (for example exact match or edit F1). In this note `c` is never a cluster index. |
| `n` | A **novel** metric, from the setting `NOVEL` (for example stable F1, Future@W, durability or rollback at H). |
| `S` | The set of `example_id`s shared by both arms (the schedule). |
| `I_c`, `I_n` | Short for the paired populations `I_c(A,B)` and `I_n(A,B)` (`paired_tests.md`, section 3). |
| `c_A`, `c_B` | The pooled values of `c` in arm A and arm B. Likewise `n_A`, `n_B` for `n`. |
| `s_c`, `s_n` | The orientation signs of `c` and `n`: `+1` if higher is better, `−1` if lower is better. |
| `Δ_c`, `Δ_n` | The **oriented differences** `Δ_c = s_c · (c_A − c_B)` on `I_c` and `Δ_n = s_n · (n_A − n_B)` on `I_n` (`paired_tests.md`, section 4). A positive value means A is better under that metric. |
| `B` (written alone) | The number of bootstrap replicates. Replicates are indexed `b = 1, …, B`. |
| `Δ*_{c,b}`, `Δ*_{n,b}` | `Δ_c` and `Δ_n` recomputed in replicate `b`. Both use the same weight matrix `W` (`paired_tests.md`, section 2). |
| `J` | The set of replicates in which both `Δ*_{c,b}` and `Δ*_{n,b}` are defined. |
| `sign(x)` | `+1` if `x > 0`, `−1` if `x < 0`, and `0` if `x = 0`. |
| `resolved_c`, `resolved_n` | Whether `Δ_c`, `Δ_n` is resolved: its Holm-adjusted p-value is below `α` (`paired_tests.md`, section 6). |
| `α` | The setting `ALPHA`, the family-wise error rate. |
| `available_follow_up(i)` | The number of observed states after example `i`'s anchor: `num_steps − 1 − anchor`, where `num_steps` is the number of states in the trajectory and `anchor` is the anchor's 0-based position. It is at least 1 and depends only on the trajectory. |
| `min_follow_up(n)` | The smallest available follow-up at which metric `n` is not censored (section 4). |
| `E_n` | The **common-support set** of `n` (section 4). |
| `Δ_c(I_c ∩ I_n ∩ E_n)` | `Δ_c` recomputed on the examples that are in `I_c`, in `I_n` and in `E_n` (section 4). |
| `K` | The number of selected conditions. |
| `τ` | Kendall's rank correlation between the rankings under two metrics (section 6). |

## 1. Point flip

For one pair (A, B) and one combination (c, n), a **point flip** happens when the two oriented differences point in opposite directions:

`point flip  if and only if  Δ_c · Δ_n < 0`

That is, one metric says A is better and the other says B is better. It compares point estimates only, with no uncertainty.

- [design choice] If either difference is undefined, or exactly 0, there is no direction to compare, and the point flip is undefined. Design 6.7.8 writes the rule as `sign(Δ_c) ≠ sign(Δ_n)`. For non-zero differences the two forms agree; the product form also states the zero case.
- Both differences are oriented, so the rule works for any mix of higher-is-better and lower-is-better metrics. Comparing the raw differences `c_A − c_B` and `n_A − n_B` would be wrong when the two directions differ.

## 2. The five classes

Each (pair, c, n) row gets one class, from the Holm-resolved status of its two differences (design 6.7.8):

| Class | Rule | Meaning |
|---|---|---|
| confirmed flip | `resolved_c` and `resolved_n`, and `Δ_c · Δ_n < 0` | Both differences are resolved and point in opposite directions. |
| agreement | `resolved_c` and `resolved_n`, and `Δ_c · Δ_n > 0` | Both are resolved and point the same way. |
| resolved under c only | `resolved_c` and not `resolved_n` | The conventional metric separates the pair; the novel one does not, at this sample size. |
| resolved under n only | `resolved_n` and not `resolved_c` | The reverse. |
| neither resolved | neither is resolved | Any flip is within noise. |

Notes:

- An unavailable difference (`paired_tests.md`, section 7) counts as not resolved.
- The two "only" classes do not say whether the signs differ. The `point_flip` column says that.
- A confirmed flip needs two resolved differences, so it has low power. Many rows will be "neither resolved". That is a statement about sample size, not evidence that the rankings agree (design 6.7.8). The minimum detectable effects in `power_and_mde.md` show how large a difference would need to be.

**How much protection a confirmed flip has.** Suppose `c` and `n` truly order the pair the same way. A confirmed flip then needs at least one resolved difference whose true value is 0, or whose sign is wrong.

- [established] Holm's procedure keeps the chance of resolving any zero difference in the family at or below `α`.
- [established] For a single test, under the normal approximation, the chance of resolving with the wrong sign is at most `α / 2`. The Holm-adjusted thresholds are stricter still.
- [assumption] The pipeline treats the sign of a resolved difference as correct. It does not rely on any guarantee about wrong signs across the whole family beyond the two points above.

## 3. Flip support

**Flip support** is the share of bootstrap replicates in which the two differences point in opposite directions, among the replicates in which both are defined:

`flip support = #{ b in J : Δ*_{c,b} · Δ*_{n,b} < 0 } / |J|`

- A replicate in which either difference is exactly 0 counts in `|J|`, but not as opposite.
- If `J` is empty, flip support is undefined.

[design choice, design 6.7.6] It needs the shared weight matrix. `Δ*_{c,b}` and `Δ*_{n,b}` are computed on the same resampled developers, so they are jointly distributed. With a separate weight matrix per metric, matching replicate `b` of one metric with replicate `b` of the other would mean nothing.

How to read it [descriptive]:

- Close to 0: under resampling of developers, the two metrics almost always point the same way.
- High: they often point in opposite directions.
- It is high whenever either difference is small compared with its spread, because that difference's sign is then close to random across replicates. A high flip support does not by itself show that the metrics disagree. Read it together with the class.
- It is not a p-value, not the probability that the flip is real, and not adjusted for multiplicity.

## 4. The common-support control

**The problem.** A novel metric is often defined on fewer examples than a conventional one, for two reasons that are the same in both arms:

- **Follow-up.** Stable F1 needs at least `k` observed future states (`k` is its stability-length parameter), so examples near the end of their trajectory are censored.
- **Validity.** A `valid` novel metric leaves out every example where either arm's output is invalid. A `scheduled` conventional metric, such as exact match, keeps those examples and counts an invalid output as a miss.

A flip can then come from the change of examples rather than from the change of metric (design 7.1).

**The set `E_n`.** [design choice, design 6.7.8]

`E_n = { i in S : available_follow_up(i) ≥ min_follow_up(n) }`

`min_follow_up(n)` comes from one explicit table, read off each metric's evidence function. The letters in the table are each metric's own parameters, as resolved in the scoring config: the offset `h`, the stability length `k`, the window `W` and the horizon `H`. Here `W` is the window of Future@W and of the anticipation lead, not the weight matrix.

| Metric (registry key) | `min_follow_up` |
|---|---|
| `exact_match` | `h` |
| `stable_f1` | `k` |
| `future_at_w`, `lead`, `lead_lines` | `W + k − 1` |
| `durability`, `rollback_at_h`, `exact_within`, `line_burden` | `H` |
| `survival`, `terminal_f1` | `1` |
| every other metric (no row is censored) | `1` |

Every scheduled example has at least one observed next state, so `E_n = S` for every metric whose threshold is `1`. Two of them need a note:

- `survival` never gives a row the status `censored`: it right-censors each block's duration inside its `ok` rows, and its Kaplan–Meier estimate handles follow-up itself. So `E_n = S`, and the control does not align survival's follow-up.
- `terminal_f1` has no censoring, but its reference is the last observed state, so its reference already depends on the trajectory (on how far it was observed).

[design choice, checked by a unit test (Task 11)] For every metric whose rows can have the status `censored`, the evidence function gives that status by comparing the available follow-up with the threshold in the table. A row without a usable prediction (no valid prediction, or no predicted block for a metric that needs one) gets the status `unavailable` before its follow-up is checked. So among rows with a usable prediction, censoring depends only on the follow-up, and the number of `censored` rows can differ between arms. `E_n`, the follow-up-eligible set, is built from `available_follow_up`, not from the row statuses: it depends only on the trajectory, so it is the same set in both arms. The unit test checks, on the CI fixture, that the table agrees with the `censored` row statuses in every metric's evidence. It covers row statuses only, not survival's right-censoring inside `ok` rows.

**The control.** Recompute the conventional difference on the examples that are in its own paired population, in the novel metric's paired population, and in `E_n`:

`Δ_c(I_c ∩ I_n ∩ E_n) = s_c · (c_A − c_B)`

Here each arm's value pools its own evidence rows whose `example_id` is in `I_c ∩ I_n ∩ E_n`. Everything else is as in `paired_tests.md`, with the same `W`. The flips table reports `n_common_support = |I_c ∩ I_n ∩ E_n|`.

What each set does:

- `E_n` removes the examples that `n` censors for lack of follow-up.
- `I_n` removes the examples that `n`'s population rule leaves out. For a `valid` novel metric, these are the examples where either arm's output is invalid. When `n` is `scheduled`, `I_n = S` and this set changes nothing.
- `I_c` keeps the conventional metric's own rule. When `c` and `n` are both `valid`, `I_c = I_n`.

All three sets are the same in both arms. `E_n` depends only on the trajectory. `I_c` and `I_n` are built from both arms' validity together (`paired_tests.md`, section 3). So the restriction treats both arms alike.

[design choice] Design 6.7.8 restricts to `I_c ∩ E_n`. This pipeline also intersects `I_n`, so that a flip driven by invalid outputs is labelled population-driven too.

**The population-driven rule.** A flip is **population-driven** when

`point flip of (Δ_c, Δ_n)   and   sign(Δ_c(I_c ∩ I_n ∩ E_n)) = sign(Δ_n)`

In words: on the examples that `n` can score, as far as validity and follow-up go, the conventional metric already orders the pair as `n` does. The disagreement on the full populations then comes from which examples are counted, not from what is measured.

- When there is no point flip, the label is false.
- When any of the three differences is undefined, the label is undefined.
- A restricted difference of exactly 0 has no sign, so it does not match.

What the label is and is not [design choice]:

- It uses point estimates only. `Δ_c(I_c ∩ I_n ∩ E_n)` is not tested and is not in the Holm family. A small restricted difference with `n`'s sign can itself be noise.
- "Not population-driven" means that, on the examples `n` can score (as far as validity and follow-up go), `c` still disagrees with `n`. The change of metric then matters there, within the limits of the next section.

## 5. Its limit: restrictions that depend on the prediction

The control aligns the two restrictions that are shared by both arms: validity (through `I_n`) and follow-up (through `E_n`). Other differences between what `c` and `n` count remain.

- **Eligibility that depends on the prediction** (design 6.7.8). Some novel metrics count only examples, or blocks, where the arm's own prediction has a certain property:
  - durability needs at least one predicted edit block;
  - rollback at H needs predicted blocks that are present in the next state;
  - line burden needs predicted added lines.

  These sets are arm-specific. `n_A` is pooled over the examples where arm A's prediction qualifies, and `n_B` over those where arm B's does, so no single set equals `n`'s population in both arms. One could restrict `c` to the examples where both arms qualify, for example where both proposed at least one block. But `n` never uses that set, so it would not put `c` on `n`'s examples, and it would add a further selection on both arms' outputs. So the control does not cover these restrictions. A flip between edit F1 and durability can still come from durability counting only the examples where each model proposed an edit.

  Validity is different. For a `valid` novel metric, `I_n` is the paired population that `n` itself is computed on, the same set in both arms (`paired_tests.md`, section 3). Restricting `c` to `I_n` puts `c` on the examples that `n` uses. That is why the control intersects `I_n`.
- **Weighting.** Each metric is a ratio of sums with its own denominator. Even on the same examples, `c` and `n` weight them differently: for example by the number of predicted and reference blocks, or equally per example. The control aligns which examples count, not how much each counts. Weighting is part of each metric's definition, so a flip that survives the control can come from it.

## 6. Why rank correlation over a few conditions is descriptive only

Part 4 shows each condition's rank under each metric and Kendall's `τ` between the rankings of every two metrics [descriptive, design 6.7.5]. `τ` compares every pair of conditions:

`τ = (concordant pairs − discordant pairs) / (K · (K − 1) / 2)`

A pair of conditions is **concordant** if both metrics order it the same way, and **discordant** otherwise. The code uses `scipy.stats.kendalltau`, whose default variant (`τ-b`) also handles tied ranks.

It is descriptive only, for four reasons:

1. **Very few possible values.** With `K = 3` conditions there are 3 pairs, so `τ` can only be −1, −1/3, 1/3 or 1. One swapped pair moves `τ` from 1 to 1/3.
2. **No useful test.** [established] If the ranking under one metric were a random reordering of the other, a perfect `τ = 1` would happen with probability `1 / K!`. An exact two-sided test of `τ` therefore cannot give a p-value below `2 / K!`: 0.33 for `K = 3`, 0.083 for `K = 4`, and 0.017 for `K = 5`. With four or fewer conditions, even perfect agreement or a perfect reversal cannot reach `p < 0.05`.
3. **It ignores uncertainty.** `τ` uses the ranks of point estimates. Two conditions whose difference is within noise still count as an ordered pair.
4. **The conditions are not a sample of models.** The researcher chooses them. Even with many conditions, `τ` would not describe "models in general".

The inferential unit is therefore the pair: the paired difference, its Holm-resolved status, and the flip class.

## 7. What a flip does not say about which metric is right

- A flip says that two metrics order a pair differently, on this test population. It does not say which order matches what developers value. That needs evidence from outside this analysis, such as the `metric-assessment` validity studies or studies with users.
- Conventional and novel metrics measure different things. Exact match asks whether the prediction reproduces the next file exactly. Stable F1 asks whether it recovers the lasting part of the next edit. A flip can simply mean that the two models trade off these properties differently.
- The temporal metrics rely on the retention rule (`retention_v1`). That rule should be accepted before their results are interpreted (design 10; `metric-assessment/findings/08_P8_retention_alignment.md`).
- A flip for one pair is not a change of the whole ranking.
- Flip rows are not independent. Every row with the same pair and the same `c` reuses `Δ_c`. Counting rows ("x% of rows flip") gives no rate that can be interpreted.
- No flip, or "neither resolved", is not evidence that the metrics agree (section 2).

## 8. Worked example (made-up numbers)

Every number in this section is invented to show the arithmetic. None is a result.

**Setup.** One pair (A, B). `c` is exact match at offset `h = 1`, a `scheduled` metric. `n` is stable F1 with `k = 2`, a `valid` metric. Both are higher-is-better. `|S| = 1000` examples and `B = 2000` replicates.

- `Δ_c = +0.030` (A is better under exact match), with `p_holm = 0.010`: resolved at `α = 0.05`.
- `Δ_n = −0.020` (B is better under stable F1), with `p_holm = 0.300`: not resolved.

**Point flip.** `Δ_c · Δ_n = 0.030 × (−0.020) = −0.0006`, which is below 0. So there is a point flip.

**Class.** Only `Δ_c` is resolved, so the class is "resolved under c only". On the novel side, the flip is within noise.

**Flip support.** Both differences are defined in 1990 of the 2000 replicates, so `|J| = 1990`. In 380 of them the signs are opposite. Flip support = 380 / 1990 = 0.191.

The same rule on a tiny case: `Δ*_c = (+1, +1, −1, undefined)` and `Δ*_n = (−1, +1, −1, +1)`. Replicates 1 to 3 are defined in both, so `|J| = 3`. Only replicate 1 has opposite signs. Flip support = 1/3.

**Common support.** The three sets:

- Exact match is `scheduled`, so `I_c = S`, with 1000 examples.
- Stable F1 is `valid`. Say 900 examples are valid in both arms, so `|I_n| = 900`. The other 1000 − 900 = 100 have an invalid output in at least one arm.
- `min_follow_up` for stable F1 is `k = 2`. Say 820 examples have at least 2 observed future states, so `|E_n| = 820`.
- Say 740 examples are in all three, so `n_common_support = |I_c ∩ I_n ∩ E_n| = 740`. Of the 1000 − 740 = 260 left out, 100 are left out for validity and 900 − 740 = 160 for follow-up (valid in both, but too close to the end of their trajectory).

Then two possible outcomes:

- **Case 1:** `Δ_c(I_c ∩ I_n ∩ E_n) = −0.004`. Its sign matches `Δ_n`, so the flip is **population-driven**. On the examples that stable F1 can score, exact match already favours B, slightly. A's edge under exact match must lie in the 260 examples left out. These include the 100 with an invalid output, which exact match counts as misses. The value −0.004 is not tested, so it may be noise.
- **Case 2:** `Δ_c(I_c ∩ I_n ∩ E_n) = +0.025`. Its sign differs from `Δ_n`, so the flip is not population-driven. On the same examples, exact match still favours A. The flip then comes from the change of metric, or from the differences that section 5 leaves in place, not from validity or follow-up.

**Why `I_n` matters here.** Design 6.7.8's original restriction, `I_c ∩ E_n = S ∩ E_n`, would keep all 820 examples in `E_n`. That includes 820 − 740 = 80 examples with an invalid output in at least one arm. Suppose B's outputs are the invalid ones there. Exact match counts them as B's misses, so it could still favour A on those 820 examples, say `+0.012`. The flip would then look as if it did not come from the population, although it came from invalid outputs that stable F1 never scores.

## 9. Assumptions

- [assumption] Everything assumed in `paired_tests.md`, section 11.
- [design choice, checked by a unit test (Task 11)] The `censored` row statuses depend only on the available follow-up, through the thresholds in the table of section 4. This covers row statuses only, not survival's right-censoring inside its `ok` rows.
- [assumption] The sign of a resolved difference is correct (section 2).

## Where it is computed

- `nep_eval.analysis.flips`: `point_flip`, `classify_flip`, `flip_support`, `min_follow_up`, `common_support_ids`, `population_driven`.
- `nep_eval.analysis.paired`: `paired_ids` for `I_c` and `I_n`, and `oriented_paired_estimate` for the restricted difference `Δ_c(I_c ∩ I_n ∩ E_n)`.
- `nep_eval.analysis.describe`: `rank_table`, `kendall_tau_table`.

## References

- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Kendall, M. G. (1938). A new measure of rank correlation. *Biometrika*, 30(1/2), 81–93.

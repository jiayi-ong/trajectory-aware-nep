# Paired tests: cluster-bootstrap differences between two conditions

This note explains the statistics behind Part 5 (uncertainty per condition) and Part 6 (paired tests) of `evaluation/notebooks/analysis_v1.ipynb` (design 6.7.6 and 6.7.7). It is a standalone reference. It is not tied to any run and holds no results.

The question it answers: for two conditions A and B, such as two models, is the difference in a metric larger than the choice of test developers alone could produce?

`ranking_flips.md` and `power_and_mde.md` build on this note.

## How to read the labels

- **[established]**: a standard statistical property. It holds whatever this pipeline decides.
- **[design choice]**: a decision of this pipeline, mostly taken from the design document. Another choice would also be defensible.
- **[assumption]**: something the method relies on but does not check.
- **[simulation]**: an observation from the `metric-assessment` simulator, not from real data.

## Symbols

Formulas are written in plain text. Every symbol used in this note is listed here.

| Symbol | Meaning |
|---|---|
| `A`, `B` (as a subscript, or in `(A,B)`) | The two conditions of a pair, called the two **arms**. |
| `m` | One metric, through its primary output (the registry field `primary`). |
| `S` | The set of `example_id`s shared by both arms. Part 3 checks that both arms have the same schedule, so `S` is the whole schedule. |
| `C` | The number of **clusters**: the distinct `CLUSTER_UNIT` labels (by default `developer_id`) of the examples in `S`. Clusters are indexed `c = 1, …, C`. |
| `B` (written alone) | The number of **bootstrap replicates** (`N_REPLICATES`). A replicate is one resampled copy of the test set (section 2). Replicates are indexed `b = 1, …, B`. |
| `W`, `w_bc` | The **weight matrix**, with `B` rows and `C` columns. `w_bc` is how many times cluster `c` is drawn in replicate `b`. |
| `n_i`, `d_i` | The numerator and the denominator that evidence row `i` adds to a pooled value. |
| `N_c`, `D_c` | Cluster `c`'s sums of `n_i` and of `d_i`, for one arm and one metric. |
| `valid_A(i)` | True when arm A's prediction for example `i` is valid (it parsed into a code state). Likewise `valid_B(i)`. |
| `I_m(A,B)` | The **paired population** of metric `m`: the examples on which both arms are compared (section 3). |
| `m_A`, `m_B` | The pooled value of `m` in arm A and in arm B, on `I_m(A,B)`. |
| `m*_{A,b}`, `m*_{B,b}` | The same values recomputed in replicate `b`. |
| `s_m` | The orientation sign of `m`: `+1` if higher is better, `−1` if lower is better. |
| `Δ_m` | The oriented difference between the arms (section 4). |
| `Δ*_b` | The oriented difference recomputed in replicate `b`. `Δ*` means all replicates together. |
| `B_def` | The number of replicates whose `Δ*_b` is defined. |
| `u` | The share of undefined replicates: `u = 1 − B_def / B`. |
| `u_max` | The setting `MAX_UNDEFINED_REPLICATE_SHARE`. |
| `γ` | The setting `CONFIDENCE`, for example 0.95. |
| `q_x` | The `x`-quantile of the defined `Δ*`, for example `q_0.025`. |
| `p` | The two-sided bootstrap p-value of one test. |
| `F`, `\|F\|` | The Holm **family**, the set of tests adjusted together (the tests whose paired interval status is `ok`, section 6), and its size. |
| `α` | The setting `ALPHA`, the family-wise error rate. |
| `p_holm` | The Holm-adjusted p-value of one test. |
| `K` | The number of selected conditions. |

Two letters have two uses across the methods notes:

- `B` written alone is a number of replicates. The arm B appears only as a label, as in `m_B` or `I_m(A,B)`.
- In this note `c` is a cluster index. In `ranking_flips.md`, `c` names a conventional metric.

## 1. Why pair

Both arms are scored on the same examples, written by the same developers. Some developers and examples are harder than others for every model. If arm A does badly on a developer, arm B probably does too. So the two arms' values move together from one sample of developers to another.

[established] The variance of a difference is

`Var(m_A − m_B) = Var(m_A) + Var(m_B) − 2 · Cov(m_A, m_B)`

Here `Var` and `Cov` describe how the values would vary if a different set of test developers were drawn. When the arms move together, `Cov(m_A, m_B) > 0`. The difference then varies less than either arm alone, and a real difference is easier to see.

Pairing is not only a matter of efficiency. Both arms really are measured on the same developers, so the paired variance is the correct variance of the difference. [established] An unpaired formula, which drops the covariance term, would be wrong for this design. With a positive covariance it gives intervals that are too wide.

[design choice, design 6.7.6] The pipeline pairs by giving both arms the same row of the weight matrix `W` in every replicate (section 2). Each replicate then compares the two arms on the same resampled developers. The bootstrap picks up the covariance without a formula. It does not need the covariance to be positive; it estimates whatever covariance there is.

## 2. The cluster bootstrap for ratio-of-sums metrics

**Why clusters.** Examples from one developer are not independent: they share a project, a coding style and editing habits. A bootstrap that resamples single examples would treat them as independent and give intervals that are too narrow. [design choice] So the pipeline resamples whole clusters. The cluster is `CLUSTER_UNIT`, by default `developer_id`. [simulation] In the `metric-assessment` study, example-level intervals covered only 0.77 of the time for two metrics with strong clustering (`metric-assessment/findings/09_P9_estimability.md`).

**The weight matrix.** A replicate draws `C` clusters from the `C` available clusters, with replacement and with equal probability. The draw is stored as a row of counts: `w_bc` is how many times cluster `c` was drawn in replicate `b`. Every row sums to `C`. `W` holds `B` such rows.

[design choice, design 6.7.6] `W` is drawn once per analysis, from `BOOTSTRAP_SEED`, over the sorted cluster labels of the shared schedule. It is reused for every metric, every condition and every pair. This does three things:

- it pairs the arms (section 1);
- it makes the replicates of different metrics jointly distributed, which the flip support in `ranking_flips.md` needs;
- it makes every interval reproducible from one seed.

**Ratio-of-sums values.** Most pooled metric values are a ratio of two sums over the evidence rows that enter the value:

`value = Σ_i n_i / Σ_i d_i`

Only rows with status `ok` enter. Rows that are `censored` or `unavailable` do not. Some examples:

- exact match: `n_i` is 1 for a hit and 0 for a miss, and `d_i = 1`;
- edit F1: `n_i = 2 · M_i`, twice the matched credit, and `d_i = |P_i| + |R_i|`, the number of predicted plus reference edit blocks;
- durability: `n_i` is the example's durability and `d_i = 1`, so the value is a mean over examples.

Sums add up over clusters. So each cluster has its own numerator `N_c = Σ_{i in c} n_i` and denominator `D_c = Σ_{i in c} d_i`, and a replicate's value is a weighted ratio:

`value_b = Σ_c w_bc · N_c / Σ_c w_bc · D_c`

- [established] This equals the value obtained by pooling the replicate's rows, where each drawn cluster's rows are repeated `w_bc` times. A cluster drawn twice adds its numerator and its denominator twice.
- With every `w_bc = 1` it gives back the full-sample value.
- The value is recomputed from summed counts in every replicate. It is not the mean of per-developer ratios, nor the mean of per-example ratios. [established] Those means estimate different quantities: they weight every developer, or every example, equally. The ratio of sums weights each cluster by its denominator.

The code (`cluster_components`) checks that the cluster parts add up to the full-table numerator and denominator. Outputs that are not ratios of sums, namely Kaplan–Meier survival curves and medians, use `rowwise_replicates` instead. It rebuilds each replicate's rows and pools them, with the same `W`. It is slower but gives the same kind of replicate.

**Clusters with no rows.** A cluster with no eligible rows for this metric and arm has `N_c = D_c = 0`. [design choice, a consequence of one shared `W`] It is still drawn when its column of `W` says so: it uses up draws and adds nothing. The number of clusters that contribute to a value therefore changes from replicate to replicate. Survey statistics treats a subpopulation that cuts across clusters (a "domain") in the same way: the subpopulation's size is itself random.

## 3. The paired population I_m(A,B)

Each metric has a registry **population**, which says which examples it is defined on:

- `scheduled`: every scheduled example. An invalid output counts as a failure, for example as an exact-match miss.
- `valid`: only examples with a valid prediction.

[design choice, design 6.7.7] For a pair (A, B):

- for a `scheduled` metric, `I_m(A,B) = S`;
- for a `valid` metric, `I_m(A,B) = { i in S : valid_A(i) and valid_B(i) }`.

The paired-differences table reports `n_common = |I_m(A,B)|` and two exclusion counts for `valid` metrics:

- `n_excluded_not_valid_a`: the shared examples whose output is not valid in arm A;
- `n_excluded_not_valid_b`: the same for arm B.

An example whose output is invalid in both arms is counted in both, so the two counts can overlap. For `scheduled` metrics nothing is excluded for validity.

Each arm's value pools that **arm's own evidence rows** whose `example_id` is in `I_m(A,B)`. Within those rows the metric's usual rules apply: only `ok` rows enter.

**Rows unavailable because of the prediction stay arm-specific.** Some evidence rows are `unavailable` because of what that arm predicted, even when its prediction is valid. For example:

- durability, survival and rollback need at least one predicted edit block ("no predicted blocks");
- survival and rollback also need the predicted block to be present in the next state;
- line burden needs predicted added lines.

[design choice, design 6.7.7] Such a row is not removed from the other arm. Each arm keeps exactly the rows its own predictions produce. The reasons:

- These metrics are defined over what the model proposed. Durability asks: of what the model proposed, how much stays in the code? A model that proposes nothing for an example has nothing to retain there. That is part of the metric, not missing data.
- If an example were removed from arm A because arm B proposed nothing there, A's value would depend on its partner. The same condition would get a different value in each pair, and the value would no longer be the registry metric.
- Selecting examples by the arms' outputs would also make the population depend on the outcome being compared.

The `valid` rule is the one exception: it removes an example from both arms when only one arm's output is invalid. So for `valid` metrics, `m_A` depends a little on arm B. The design accepts this for validity because an invalid output gives nothing to score at all, and both arms should be measured on the same inputs. A consequence: for `valid` metrics, `m_A` in a pair can differ from arm A's value in the descriptive tables of Part 4, which use A's own valid examples.

Censored rows need no special rule. Censoring depends only on how many states were observed after the anchor (the available follow-up). That is a property of the trajectory, the same in both arms.

**Informative missingness.** [simulation, `metric-assessment/findings/05_P5_degenerate.md`] When a model's invalid outputs fall mostly on examples it would have got wrong, every `valid` metric looks better than it is. The paired population makes both arms use the same examples. But those examples are selected by both models' failures, so `Δ_m` describes the examples on which both models gave a valid output. This is why coverage is always shown next to `valid` metrics (design 7.5).

## 4. The oriented difference Δ_m

`Δ_m = s_m · (m_A − m_B)`

- `s_m = +1` when the registry direction of `m` is `higher`, and `s_m = −1` when it is `lower`.
- A positive `Δ_m` always means A is better, whatever the metric's direction.
- [design choice] Metrics with direction `descriptive`, such as the anticipation lead in changed lines, have no better side and are not tested.
- [design choice, design 9 call 11] Tests use each metric's primary output only.

In each replicate, `Δ*_b = s_m · (m*_{A,b} − m*_{B,b})`. A replicate is undefined if either arm's value is undefined in it (section 7).

[established] Multiplying by `−1` turns an interval `[L, U]` of `m_A − m_B` into `[−U, −L]` for `Δ_m`: the bounds swap. With the linear quantile rule used here (section 5) this is exact. The p-value does not change, because it treats both signs alike.

## 5. Percentile interval and bootstrap p-value

**Percentile interval.** The interval of `Δ_m` at confidence `γ` is

`[ q_{(1−γ)/2} , q_{(1+γ)/2} ]`

taken over the defined `Δ*`. With `γ = 0.95` these are the 2.5% and 97.5% quantiles. The code (`percentile_interval`) uses linear interpolation between sorted replicates, which is `numpy.quantile`'s default. The point estimate `Δ_m` comes from the full sample, not from the replicates, so the interval need not be centred on it.

**Bootstrap p-value.** The test asks whether the true oriented difference could be 0. Its two-sided p-value is

`p = min(1, 2 · min( P*(Δ* ≤ 0), P*(Δ* ≥ 0) ))`

Here `P*(Δ* ≤ 0)` is the share of defined replicates with `Δ*_b ≤ 0`, that is `#{b : Δ*_b ≤ 0} / B_def`, and likewise for `≥`. In words: the share of the bootstrap distribution that lies on the far side of 0, doubled for a two-sided test.

What the code (`bootstrap_p`) does in detail:

- Undefined replicates are left out of both the count and `B_def`.
- A replicate exactly equal to 0 counts in both shares. With ties at 0, the two shares add up to more than 1, which makes `p` larger, that is, more cautious.
- `p` is capped at 1. The cap matters only with ties at 0. For example, if every replicate is 0 (two identical arms), both shares are 1 and `p = 1`.

[established, approximately] The p-value and the interval agree: `p < 1 − γ` roughly when the `γ` percentile interval excludes 0. It is only rough because of interpolation between replicates and ties at 0. But the reported interval is **not** adjusted for multiplicity, while the decision "resolved" uses the Holm-adjusted p-value (section 6). An interval can exclude 0 for a difference that is not resolved.

**The resolution of the p-value.** [established] A bootstrap p-value can only take a limited set of values, and its tail rests on a limited number of replicates.

- `p` moves in steps of `2 / B_def`. When every replicate is defined, `B_def = B` and the smallest non-zero p is `2 / B`: 0.001 with `B = 2000`. `p = 0` means that no replicate fell on the far side of 0; read it as "below about `1 / B_def`".
- `p` has Monte Carlo error from the finite number of replicates. Since `p` is twice a share, its standard error is about `√(p · (2 − p) / B_def)`: about 0.007 near `p = 0.05` with `B = 2000`. A p-value close to a threshold could fall on the other side with another `BOOTSTRAP_SEED`. The seed is fixed for reproducibility, not to make a decision more certain.
- Holm's strictest step compares `p` with `α / |F|` (section 6). At that threshold, about `B · α / (2 · |F|)` replicates are expected on the far side of 0, and the decision rests on them.
- When `2 / B_def ≥ α / |F|`, a test can pass Holm's first step only with `p = 0`, because a difference is resolved only when `p_holm` is strictly below `α`.

Two illustrations, with `B = 2000` and `α = 0.05`:

- `|F| = 12`: `α / |F| = 0.0042`. About `2000 × 0.05 / 24 = 4.2` replicates are expected beyond 0 at the strictest step, so the decision there rests on about four replicates.
- `|F| = 50`: `α / |F| = 0.001`, the same as the smallest non-zero p, `2 / B`. A test with `p = 0.001` gets `50 × 0.001 = 0.05` at the first step, which is not below `α`. So at that step only `p = 0` passes.

[design choice] Part 6 of the notebook therefore prints `|F|`, `α / |F|` and `2 / B`. It prints a warning when `α / |F| < 20 / B`, that is, when fewer than about 10 replicates are expected beyond 0 at the strictest step. The warning suggests `N_REPLICATES ≥ 20 · |F| / α`: 4800 for `|F| = 12` and 20 000 for `|F| = 50`. The default stays `N_REPLICATES = 2000` (design 6.7.1). With that default and `α = 0.05`, the warning appears for every family of 6 tests or more, so most real analyses will show it.

## 6. Holm's step-down procedure

**The family.** [design choice, design 6.7.7 and design 9 call 8] The family `F` holds every (pair, metric) test of one analysis whose paired interval status is `ok` (section 7). These are exactly the tests with a defined p-value. The candidates are each pair in `PAIRS` with each tested metric in `CONVENTIONAL + NOVEL`.

- A test whose status is `unavailable` has no p-value. It is still reported, with its reason. It counts as not resolved, and it is outside `F` (design 11).
- `|F|` is the number of tests in `F`. The same `|F|` sets the strictest Holm threshold `α / |F|` and the Bonferroni-level minimum detectable effect in `power_and_mde.md` (`mde_row`'s `family_size`).

[assumption] Leaving unavailable differences out does not bias the family. Availability depends on how many clusters carry the metric, not on the sign or size of the difference.

**The procedure.** [established, Holm 1979] Sort the `|F|` p-values from smallest to largest: `p_(1) ≤ p_(2) ≤ … ≤ p_(|F|)`. The adjusted p-value of the `k`-th smallest is

`p_holm_(k) = max over j ≤ k of min(1, (|F| − j + 1) · p_(j))`

[design choice] A difference is **resolved** when `p_holm < α`, strictly below.

The same decisions, read step by step: compare the smallest p with `α / |F|`, the next with `α / (|F| − 1)`, and so on, up to `α` for the largest. Stop at the first p that fails. It and all larger p-values are not resolved. The code (`holm`) computes the adjusted values with a running maximum, so tied p-values get the same adjusted value whatever their order.

[established] Holm's procedure keeps the **family-wise error rate**, the chance of resolving at least one difference whose true value is 0, at or below `α`. This holds whatever the dependence between the tests, provided each p-value is valid. It always resolves at least as many differences as the Bonferroni rule, which compares every p with `α / |F|`. Very small p-values, such as a model against the no-change baseline, pass at the first steps and then relax the thresholds for the remaining tests.

**Consequences of the family choice.**

- With `K` conditions and `PAIRS = "all"` there are `K · (K − 1) / 2` pairs, so `|F|` grows quickly. Every added condition or metric makes each test harder to resolve.
- All tests share one `α`. A resolved conventional difference and a resolved novel difference have the same protection, which the flip classes in `ranking_flips.md` rely on.
- The `γ` intervals are not adjusted (section 5).

## 7. Undefined replicates and MAX_UNDEFINED_REPLICATE_SHARE

**When a replicate is undefined.** One arm's replicate is undefined when its denominator is 0, `Σ_c w_bc · D_c = 0`: the replicate drew no cluster with an eligible row for that arm. For outputs that are not ratios of sums, it is undefined when the pool returns no value. A paired replicate `Δ*_b` is undefined when either arm's replicate is.

[established] Denominators are counts, so they are never negative. If only `k` of the `C` clusters have `D_c > 0` in an arm, a replicate misses all of them with probability `(1 − k/C)^C`, which is close to `e^(−k)`. With `C = 114`:

| `k` (clusters carrying the metric) | Share of undefined replicates |
|---|---|
| 3 | 0.048 |
| 4 | 0.017 |
| 5 | 0.0060 |
| 6 | 0.0021 |

The paired share `u` is at least the larger of the two arms' shares.

**When the point estimate is undefined.** If an arm's full-sample denominator is 0 (`Σ_c D_c = 0`), then `m_A` or `m_B` is undefined, and so is `Δ_m`. An example is durability for the no-change baseline: it predicts no edits, so it has no predicted blocks anywhere. The difference is reported as unavailable, with the reason "point estimate undefined".

**The threshold.** [design choice, design 6.7.6] The interval and the p-value use the defined replicates only. Leaving out the undefined ones means summarizing the bootstrap distribution only over the replicates in which the metric exists.

- When this happens rarely, the effect is negligible.
- When it happens often, the interval no longer describes the sampling distribution of `Δ_m`, and it rests on the few clusters that carry the metric.

So:

- `u ≤ u_max`: the interval and the p-value are reported (status `ok`);
- `u > u_max`: the difference is reported as unavailable, with the reason "undefined replicate share `u` above `u_max`".

By the table above, the default `u_max = 0.01` is crossed when about four or fewer clusters carry the metric's denominator in one arm. An unavailable difference is never resolved and is not in the Holm family (section 6).

## 8. Under-coverage of percentile intervals at about 114 clusters

[established] A percentile interval is only approximately right. Its **coverage**, the chance that a 95% interval contains the true difference, tends to fall below the nominal level when the number of independent units is moderate or the statistic is skewed. Bias-corrected and accelerated (BCa) or studentized intervals correct for this to a higher order (Efron 1987; Davison and Hinkley 1997).

[simulation, `metric-assessment/findings/09_P9_estimability.md`] In the simulator, with 114 developers, 95% paired-difference intervals covered the truth between 0.917 and 0.965 of the time across 17 metrics, with a mean of 0.935. The Monte Carlo standard error was about 0.012 per metric. That is about 1.5 points below nominal, consistently across metrics.

[design choice, design 7.4 and 10] Version 1 keeps percentile intervals and accepts this. How to read the results:

- Treat a nominal 95% interval as somewhat narrower than 95%.
- The bootstrap p-value comes from the same distribution, so it is likely to be slightly too small as well. A resolved difference with `p_holm` close to `α` deserves caution.
- BCa or studentized intervals are possible later work.

## 9. Worked example (made-up numbers)

Every number in this section is invented to show the arithmetic. None is a result.

**Setup.** One pair (A, B), one metric `m` whose direction is `higher` (`s_m = +1`), and `C = 4` developers d1 to d4. The cluster sums on `I_m(A,B)` are:

| Developer | `N_c` (A) | `D_c` (A) | `N_c` (B) | `D_c` (B) |
|---|---|---|---|---|
| d1 | 3 | 4 | 2 | 4 |
| d2 | 1 | 2 | 1 | 2 |
| d3 | 2 | 2 | 1 | 2 |
| d4 | 0 | 2 | 0 | 2 |
| Sum | 6 | 10 | 4 | 10 |

The denominators are equal in both arms here, to keep the example short. For metrics such as edit F1 they usually differ.

- `m_A = 6/10 = 0.60` and `m_B = 4/10 = 0.40`, so `Δ_m = +1 · (0.60 − 0.40) = +0.20`: A is better.
- The mean of A's developer ratios would be `(3/4 + 1/2 + 2/2 + 0/2) / 4 = 0.5625`, not 0.60. The ratio of sums gives d1 more weight because its denominator is larger.

**Four replicates.** Each row of `W` sums to 4.

| `b` | `w_b` for (d1, d2, d3, d4) | `m*_{A,b}` | `m*_{B,b}` | `Δ*_b` |
|---|---|---|---|---|
| 1 | (2, 1, 0, 1) | (2·3 + 1·1 + 0 + 1·0) / (2·4 + 1·2 + 0 + 1·2) = 7/12 = 0.583 | (2·2 + 1·1 + 0 + 0) / 12 = 5/12 = 0.417 | 2/12 = 0.167 |
| 2 | (0, 0, 2, 2) | (2·2 + 2·0) / (2·2 + 2·2) = 4/8 = 0.500 | (2·1 + 0) / 8 = 0.250 | 0.250 |
| 3 | (0, 1, 0, 3) | (1·1 + 3·0) / (1·2 + 3·2) = 1/8 = 0.125 | (1·1 + 0) / 8 = 0.125 | 0.000 |
| 4 | (1, 1, 1, 1) | 6/10 = 0.600 | 4/10 = 0.400 | 0.200 |

- Replicate 3 drew mostly the weakest developer, d4. Both arms fell to 0.125 together, and the difference stayed at 0: the drop cancels. This is pairing at work (section 1).
- Replicate 4 draws every developer once and gives back the full-sample values.

**An undefined replicate.** Take another metric for which only d4 has eligible rows in arm B: `D_4 > 0` and the other `D_c = 0`. Replicate `(2, 1, 1, 0)` draws no d4, so arm B's denominator is 0 and `Δ*_b` is undefined. With `k = 1` of `C = 4` clusters, this happens in `(1 − 1/4)^4 = 0.32` of the replicates. That is far above `u_max = 0.01`, so this difference would be reported as unavailable.

**The p-value.** Suppose a run used `B = 1000` replicates. Four are undefined, so `B_def = 996` and `u = 0.004`, which is at most `u_max = 0.01` (status `ok`). Of the 996 defined replicates, 14 are below 0, 6 are exactly 0 and 976 are above 0.

- `P*(Δ* ≤ 0) = (14 + 6) / 996 = 0.0201`.
- `P*(Δ* ≥ 0) = (6 + 976) / 996 = 0.9859`.
- `p = min(1, 2 · 0.0201) = 0.0402`.
- About 2.0% of the replicates are at or below 0, fewer than 2.5%. So the 2.5% quantile is above 0 and the 95% interval excludes 0.

**Holm.** Say the family has four tests (2 pairs × 2 metrics) with p-values 0.040 (this one), 0.001, 0.030 and 0.200. Sorted, with `|F| = 4`:

| Rank `k` | `p_(k)` | `(\|F\| − k + 1) · p_(k)` | `p_holm` (running maximum) | Resolved at `α = 0.05`? |
|---|---|---|---|---|
| 1 | 0.001 | 4 × 0.001 = 0.004 | 0.004 | yes |
| 2 | 0.030 | 3 × 0.030 = 0.090 | 0.090 | no |
| 3 | 0.040 | 2 × 0.040 = 0.080 | 0.090 | no |
| 4 | 0.200 | 1 × 0.200 = 0.200 | 0.200 | no |

Our difference (`p = 0.040`) gets `p_holm = 0.090` and is not resolved, even though its unadjusted 95% interval excludes 0.

**Orientation.** For a metric where lower is better (`s_m = −1`), say `m_A = 0.30` and `m_B = 0.25`. Then `m_A − m_B = +0.05`, but `Δ_m = −1 · 0.05 = −0.05`: A is worse. An interval `[0.01, 0.09]` for `m_A − m_B` becomes `[−0.09, −0.01]` for `Δ_m`.

## 10. What a paired test does not show

- **That there is no difference.** A difference that is not resolved may be real but too small for this sample. `power_and_mde.md` gives the minimum detectable effect. Equivalence tests are out of scope (design 10).
- **That a difference matters.** A resolved difference can be too small to matter in practice. Judging that needs a smallest effect of interest (`power_and_mde.md`).
- **Which factor caused the difference.** When the arms differ in several fields, for example in model and in quantization, the difference measures all of them at once (design 7.2). Part 3's table of differing fields shows what is being compared.
- **How the arms compare where an output is invalid.** For `valid` metrics, `Δ_m` describes the examples on which both arms gave a valid output (section 3). Read coverage alongside (design 7.5).
- **The full size of a difference between context caps.** Context-cap conditions give early anchors identical prompts in both arms, which pulls the difference toward 0 (design 7.3).
- **Results for other developers.** The result is about the population of developers that the test developers represent.
- **Variation shared by a whole run.** See "Test-population uncertainty versus seed variation" in `power_and_mde.md`.

## 11. Assumptions

- [assumption] The test clusters (developers) are an independent random sample from the population of interest. Examples within a cluster may be correlated in any way.
- [assumption] `C` is large enough for the bootstrap distribution to approximate the sampling distribution. Section 8 gives the known shortfall at about 114 clusters.
- [assumption] Each bootstrap p-value is approximately valid, so Holm's guarantee holds approximately.
- [assumption] Whether a difference is available does not depend on its sign or size (section 6).
- [assumption] Each prediction is fixed data attached to its example. `power_and_mde.md` discusses what this leaves out.

## Where it is computed

- `nep_assess.stats.bootstrap`: `weight_matrix`, `cluster_components`, `ratio_replicates`, `rowwise_replicates`, `percentile_interval`.
- `nep_assess.stats.compare`: `boot_weights`, `estimate`, `paired_estimate` (a paired replicate is undefined if either arm's is).
- `nep_assess.stats.inference`: `bootstrap_p`, `holm`.
- `nep_eval.analysis.paired`: `paired_ids`, `direction_sign`, `oriented_paired_estimate`, `interval_status`.

## References

- Davison, A. C., and Hinkley, D. V. (1997). *Bootstrap Methods and their Application.* Cambridge University Press.
- Efron, B. (1987). Better bootstrap confidence intervals. *Journal of the American Statistical Association*, 82(397), 171–185.
- Efron, B., and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap.* Chapman & Hall.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.

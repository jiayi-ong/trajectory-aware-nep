# Power and minimum detectable effect

This note explains the method behind Part 8 of `evaluation/notebooks/analysis_v1.ipynb` (design 6.7.9). It builds on `paired_tests.md`, which defines the paired difference, its bootstrap replicates and the Holm family. It is a standalone reference. It is not tied to any run and holds no results.

The question it answers: when a difference is not resolved, how large would a true difference have to be for this analysis to resolve it reliably? And how many developers would that take?

## How to read the labels

- **[established]**: a standard statistical property. It holds whatever this pipeline decides.
- **[design choice]**: a decision of this pipeline, mostly taken from the design document. Another choice would also be defensible.
- **[assumption]**: something the method relies on but does not check.
- **[descriptive]**: a summary with no inferential claim.

## Symbols

Formulas are written in plain text. Every symbol used in this note is listed here.

| Symbol | Meaning |
|---|---|
| `m` | One metric, through its primary output. |
| `Δ_m` | The oriented paired difference of `m` between two arms; positive means the first arm is better (`paired_tests.md`, section 4). |
| `B` (written alone) | The number of bootstrap replicates (`N_REPLICATES`). |
| `Δ*` | The bootstrap replicates of `Δ_m` (`paired_tests.md`, section 5). |
| `B_def` | The number of defined replicates in `Δ*`. |
| `F`, `\|F\|` | The Holm family, the tests whose paired interval status is `ok`, and its size (`paired_tests.md`, section 6). |
| `α` | The setting `ALPHA`: the family-wise rate of type I errors (section 1). |
| `β` | The rate of type II errors at a given true difference (section 1). |
| `1 − β` | The power; the setting `TARGET_POWER`. |
| `Φ` | The cumulative distribution function of the standard normal distribution. |
| `z_q` | The `q`-quantile of the standard normal distribution, `Φ⁻¹(q)`. For example `z_0.975 = 1.960` and `z_0.80 = 0.842`. |
| `z` | Short for `z_{1−α/2}`, at the level being used. |
| `SE` | The standard error of `Δ_m`: the standard deviation of the defined `Δ*`. |
| `δ` | A true oriented difference, for example a smallest effect of interest. |
| `SESOI` | A smallest effect of interest (section 7); the setting `SESOI[m]`. |
| `MDE` | The minimum detectable effect (section 2). |
| `C` | The number of clusters (developers) that the weight matrix draws (`paired_tests.md`, section 2). |
| `n`, `n'` | The current number of clusters (`n = C`) and a target number of clusters. In `ranking_flips.md`, `n` names a novel metric instead. |
| `Var_cluster`, `Var_iid` | The variance of the defined `Δ*` under the cluster bootstrap, and under an example bootstrap (section 5). |
| `DEFF` | The design effect (section 5). |
| `\|I_m\|` | The number of examples in the paired population of `m` (`paired_tests.md`, section 3). |
| `n_eff` | The effective sample size (section 5). |
| `ICC` | The intra-class correlation: how alike the examples of one developer are (section 5). |
| `p` | The two-sided p-value of one test. |

## 1. α, β and power

- A **type I error** is resolving a difference whose true value is 0. Its rate is `α`.
- A **type II error** is not resolving a difference whose true value is some `δ ≠ 0`. Its rate is `β`, which depends on `δ`.
- **Power** is `1 − β`: the chance of resolving a true difference of size `δ`. It grows with `|δ|` and falls as `SE` grows.
- **Multiplicity.** With `|F|` tests each run at level `α`, the chance of at least one false resolution can approach `|F| · α`. Holm's procedure keeps it at or below `α` for the whole family (`paired_tests.md`, section 6). The price is power: each test must pass a threshold between `α / |F|` (Holm's first, strictest step) and `α` (its last step).

[design choice, design 6.7.1] `ALPHA = 0.05`, family-wise, and `TARGET_POWER = 0.80`, so `β = 0.20`.

## 2. Minimum detectable effect

[established] Assume `Δ_m` is approximately normal around the true difference `δ`, with standard error `SE`. A two-sided test at level `α` resolves when `|Δ_m| / SE > z_{1−α/2}`. For `δ > 0`, and ignoring the tiny chance of resolving in the wrong direction, its power is `Φ(δ / SE − z_{1−α/2})`. Setting this equal to `1 − β` and solving for `δ` gives

`MDE = (z_{1−α/2} + z_{1−β}) · SE`

The MDE is the true difference that the test would resolve with probability `1 − β`. Smaller true differences are likely to be missed.

[design choice, design 6.7.9] `SE` is the standard deviation, with divisor `B_def − 1`, of the defined replicates `Δ*`. It is the bootstrap's estimate of how much `Δ_m` would vary over draws of developers. With fewer than 2 defined replicates there is no `SE` and no MDE.

[design choice, design 6.7.9] The MDE is reported at two levels:

- `mde_nominal`, at `α`: the threshold of Holm's last step, so an optimistic value;
- `mde_bonferroni`, at `α / |F|`: the threshold of Holm's first step, so a conservative value.

`|F|` here is the same family size Holm uses: the number of tests whose paired interval status is `ok` (`paired_tests.md`, section 6). Tests that are unavailable are not counted. The notebook passes this `|F|` to `mde_row` as `family_size`.

[established] A difference with `p < α / |F|` is always resolved under Holm, and one with `p ≥ α` never is. So the effect that Holm resolves with power `1 − β` lies between the two MDEs.

The MDE is a planning quantity based on the normal approximation. The actual decision uses the bootstrap p-value, which need not match a normal test exactly.

With `α = 0.05` and power 0.80: `z_0.975 + z_0.80 = 1.960 + 0.842 = 2.802`. So at the nominal level, `MDE ≈ 2.8 · SE`.

## 3. Power at a smallest effect of interest

When `SESOI[m]` is set, the power to resolve a true difference `δ = SESOI[m]` is

`power(δ) = Φ(|δ| / SE − z) + Φ(−|δ| / SE − z)`, with `z = z_{1−α/2}`.

- The first term is resolving in the right direction. The second is resolving in the wrong direction. It is tiny unless `|δ| / SE` is small.
- At `δ = 0` the formula gives `α`, as it should.
- The code (`power_normal`) uses `|δ|`, so the sign of `δ` does not matter. Written with `δ` instead of `|δ|`, the formula gives the same value, because swapping the sign of `δ` swaps the two terms.
[design choice] The `power_at_sesoi` column is computed at the nominal two-sided `α` (`ALPHA`), and the notebook says so. The MDE, by contrast, is given at both `α` and `α / |F|` (section 2).

[established] Under Holm, the real threshold of each test lies between `α / |F|` and `α`. So `power_at_sesoi` is an upper bound, an optimistic value, for the Holm-adjusted test. Power at `α / |F|` would be the lower bound. Section 9 shows how far apart the two can be.

## 4. Projecting the MDE to more developers

[established, under the assumptions below] The standard error of a mean over independent clusters falls with the square root of the number of clusters. So for `n'` clusters instead of the current `n`:

`SE(n') ≈ SE(n) · √(n / n')`

`MDE(n') = (z_{1−α/2} + z_{1−β}) · SE(n')`

[design choice] `n = C`, the number of clusters that the weight matrix draws: all clusters of the shared schedule. `SE(n)` was estimated by drawing that many clusters, so the projection starts from the same count.

Solving for the number of clusters at which the MDE equals a target `δ`:

`n' = n · (MDE(n) / δ)²`

Consequences:

- Doubling the developers shrinks the MDE by a factor of `√2 ≈ 1.41`.
- Halving the MDE takes four times the developers.

[assumption] The projection assumes that:

- new developers come from the same population as the current ones: the same spread of cluster sizes, the same share of examples eligible for the metric, the same correlation within developers and the same variation between them;
- the estimate behaves like a mean over clusters (ratio-of-sums values do so approximately when there are enough clusters);
- the metric settings, the conditions and the family size `|F|` stay the same.

It inherits the error of the current `SE`, which is itself an estimate. And it only shrinks test-population uncertainty (section 8).

## 5. Design effect and effective sample size

[established] The **design effect** compares the variance of an estimate under the actual clustered sampling with its variance if the examples were independent:

`DEFF = Var_cluster / Var_iid`

How the two variances are obtained [design choice; design 6.7.9 names the ratio, the rest is how the notebook computes it]:

- `Var_cluster` is the variance of the defined `Δ*` from the cluster bootstrap of `paired_tests.md`.
- `Var_iid` is the variance of the defined replicates of the same oriented paired difference from an **example bootstrap**: every example is its own cluster. Its weight matrix is a second one, drawn from `BOOTSTRAP_SEED` with an extra key, so that it is reproducible and different from the cluster weights.
- Both bootstraps should resample the same set of examples. The only difference is then whether examples are drawn one by one or in developer groups.
- `DEFF` is computed only for outputs that are ratios of sums. For other outputs (survival curves, medians), the slower row-wise path (`paired_tests.md`, section 2) would have to rebuild every replicate's rows over thousands of single-example clusters. The table gives no value for them, with the reason.

**Effective sample size.**

`n_eff = |I_m| / DEFF`

This is the number of independent examples that would give the same `SE` as the `|I_m|` clustered examples.

[established, Kish 1965] With clusters of equal size and a non-negative intra-class correlation,

`DEFF ≈ 1 + (mean cluster size − 1) · ICC`

`n_eff` then lies between the number of clusters `C` (when `ICC = 1`: the examples of one developer behave as copies of each other) and `|I_m|` (when `ICC = 0`: no correlation within developers).

How to read it [descriptive]:

- `DEFF` well above 1: correlation within developers makes the data worth much less than its number of examples. More examples from the same developers cannot replace more developers.
- `DEFF` near or below 1: little correlation within developers. Values below 1 can come from negative correlation, or from Monte Carlo noise in the two variances.
- The example bootstrap serves only as a reference. Its intervals would be too narrow, and they are never used for inference (`metric-assessment/findings/09_P9_estimability.md`).

## 6. Why observed post-hoc power is not reported

**Observed power** (or post-hoc power) puts the observed difference into the power formula: `power(δ)` with `δ = Δ_m`.

[established, Hoenig and Heisey 2001] Under the normal approximation, the two-sided p-value fixes `|Δ_m| / SE = z_{1−p/2}`. So observed power is

`Φ(z_{1−p/2} − z_{1−α/2}) + Φ(−z_{1−p/2} − z_{1−α/2})`

This is a function of `p` alone, and it falls as `p` grows:

| `p` | Observed power at `α = 0.05` |
|---|---|
| 0.01 | 0.73 |
| 0.05 | 0.50 |
| 0.20 | 0.25 |
| 0.50 | 0.10 |

So observed power adds nothing to the p-value. It is also circular: every test that is not resolved has an observed power below about 0.5. Saying "not resolved because the power was low" therefore explains nothing. And the observed difference is only a noisy stand-in for the true one.

Instead, the analysis reports the MDE and, when a smallest effect of interest was set before the analysis, the power at it. Both are about effect sizes chosen independently of the observed difference.

## 7. Choosing a smallest effect of interest

A **smallest effect of interest (SESOI)** is the smallest true difference in a metric that would matter for the research question. [design choice, design 6.7.1] It is optional. It is set per metric in `SESOI` in the settings cell, in the metric's own units: for example `{"edit_f1": 0.02}` means 2 points of F1.

Guidelines:

- **Set it before looking at the paired differences, and keep it.** A value chosen after seeing the results makes the power figure meaningless.
- **Base it on what matters, not on the data at hand.** For example: the smallest gap that would change which model one would choose, or that a developer would notice.
- **Do not set it to the observed difference or to the MDE.** The first gives observed power (section 6). The second gives power `1 − β` by construction.
- **Give one value per metric, as a magnitude.** Metrics differ in scale and spread. Power does not depend on the sign of `δ`.
- **Useful context:** the size of gaps between reference conditions, such as a model and the no-change baseline, and the run-to-run difference between seeds (section 8). A difference smaller than what a re-run produces is unlikely to matter for choosing between models.

Lakens, Scheel and Isager (2018) discuss further ways to set a smallest effect of interest.

Reading the results with a SESOI:

- **MDE above SESOI:** the analysis cannot reliably detect the effects that matter. A difference that is not resolved says little.
- **MDE at or below SESOI:** a difference that is not resolved makes a true difference of SESOI or more less likely. It is still not a formal equivalence test, which is out of scope (design 10).

## 8. Test-population uncertainty versus seed variation

Two sources of variation answer two different questions (design 7.6):

- **Test-population uncertainty:** would the difference hold for another set of developers like these? The cluster bootstrap answers this. It resamples developers together with each example's prediction.
- **Seed variation:** on these same examples, how much does a score move when the run is repeated with another generation seed? A paired test between two runs that differ only in seed measures this run-to-run noise floor.

How they relate:

- [established, under the next assumption] If generation randomness is independent from one example to the next (per-request seeds, design 6.10), each prediction is one random draw for its example. That randomness is then part of the example-to-example variation that the bootstrap resamples, and the bootstrap `SE` already includes it. Adding a seed variance on top of the bootstrap `SE` would count it twice.
- [assumption] This fails for variation shared by many examples of one run, such as nondeterminism shared within a batch or across a hardware setup (design 6.10). The bootstrap does not see such shared effects.
- One seed pair gives one draw of the run-to-run difference, not its spread. Several seed pairs are needed to estimate the spread.
- When the bootstrap is honest, the difference between two runs that differ only in seed should look like noise: its p-value should be small no more often than chance allows. Seed pairs that are often resolved point to run-level variation that the bootstrap misses.
- [design choice, design 7.6] Runs that differ only in seed are separate conditions. When they are selected, their pairs join the Holm family like any other pair. Combining seeds into one condition is out of scope.

## 9. Worked example (made-up numbers)

Every number in this section is invented to show the arithmetic. None is a result.

**Setup.** One pair and the metric edit F1. The defined replicates give `SE = 0.012`. `α = 0.05`, `TARGET_POWER = 0.80`, and `n = C = 114` developers. The family has `|F| = 12` tests with status `ok` (2 pairs × 6 metrics, none unavailable).

**MDE.**

- Nominal: `(1.960 + 0.842) × 0.012 = 2.802 × 0.012 = 0.0336`.
- Bonferroni: `α / |F| = 0.05 / 12 = 0.00417`, so `z_{1 − 0.00208} = 2.865` and `(2.865 + 0.842) × 0.012 = 3.707 × 0.012 = 0.0445`.
- So a true difference of about 0.034 to 0.044 would be resolved with probability 0.80.

**Power at a SESOI of 0.02.**

- `|δ| / SE = 0.02 / 0.012 = 1.667`.
- At `α`, the reported `power_at_sesoi`: `Φ(1.667 − 1.960) + Φ(−1.667 − 1.960) = Φ(−0.293) + Φ(−3.627) = 0.3846 + 0.0001 = 0.385`.
- At `α / |F|`, the lower bound, which is not reported: `z_{1 − 0.00208} = 2.8653`, so `Φ(1.6667 − 2.8653) + Φ(−1.6667 − 2.8653) = Φ(−1.1986) + Φ(−4.5320) = 0.1153 + 0.0000 = 0.115`.

**Projection.**

| `n'` | `SE(n')` | `MDE(n')` at `α` |
|---|---|---|
| 114 | 0.012 × √(114/114) = 0.0120 | 0.0336 |
| 228 | 0.012 × √(114/228) = 0.0085 | 0.0238 |
| 456 | 0.012 × √(114/456) = 0.0060 | 0.0168 |

For an MDE of 0.02 at `α`: `n' = 114 × (0.03362 / 0.02)² = 114 × 2.826 = 322.1`, so about 323 developers. At `α / |F|`: `n' = 114 × (0.04448 / 0.02)² = 114 × 4.947 = 563.9`, so about 564 developers.

**Design effect.** Say the example bootstrap gives a standard deviation of 0.006.

- `Var_cluster = 0.012² = 0.000144` and `Var_iid = 0.006² = 0.000036`, so `DEFF = 0.000144 / 0.000036 = 4.0`.
- With `|I_m| = 2000` examples, `n_eff = 2000 / 4.0 = 500`.
- The mean cluster size is `2000 / 114 = 17.5`, so Kish's relation gives `ICC ≈ (4.0 − 1) / (17.5 − 1) = 0.18`.
- `n_eff = 500` lies between `C = 114` and `|I_m| = 2000`, as it should.

**Reading.** The MDE (0.034 to 0.044) is above the SESOI (0.02). The reported power at the SESOI is only 0.385, and that is the optimistic end: at the strictest Holm step it falls to 0.115. A non-resolved edit F1 difference in this pair would say little about true differences of 0.02. Detecting them with power 0.80 would take about 323 to 564 developers, under the projection's assumptions.

## 10. What these numbers do not show

- **Whether the observed difference is real.** MDE and power describe the test, not the result. They do not say that a resolved difference is real, or that a non-resolved one is absent.
- **Exact values.** They rely on the normal approximation and on an estimated `SE`.
- **Every source of variation.** They cover test-population uncertainty only, not variation shared by a whole run (section 8).
- **A causal account of the clustering.** `DEFF` and `n_eff` are descriptive.
- **A guarantee about more data.** The projection holds only under its assumptions (section 4).

## 11. Assumptions

- [assumption] Everything assumed in `paired_tests.md`, section 11.
- [assumption] `Δ_m` is approximately normal, with an `SE` that does not change much with the true difference.
- [assumption] The projection's assumptions (section 4).
- [assumption] Generation randomness is independent from one example to the next (section 8).
- [assumption] The smallest effect of interest was chosen before the paired differences were seen (section 7).

## Where it is computed

- `nep_assess.stats.inference`: `mde`, `power_normal`, `design_effect`, and `kish_icc` for the relation between `DEFF` and `ICC`.
- `nep_eval.analysis.power`: `replicate_se`, `mde_row`, `projected_mde`.

## References

- Hoenig, J. M., and Heisey, D. M. (2001). The abuse of power: the pervasive fallacy of power calculations for data analysis. *The American Statistician*, 55(1), 19–24.
- Kish, L. (1965). *Survey Sampling.* Wiley.
- Lakens, D., Scheel, A. M., and Isager, P. M. (2018). Equivalence testing for psychological research: a tutorial. *Advances in Methods and Practices in Psychological Science*, 1(2), 259–269.

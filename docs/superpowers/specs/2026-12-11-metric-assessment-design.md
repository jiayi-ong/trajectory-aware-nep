# Plan: metric selection, definitions, simulator and property-assessment notebooks (`feat/evaluation`)

## Decisions (confirmed by user, 2026-12-11)

| Decision | Choice | Alternatives considered |
|---|---|---|
| Metric scope | The project-context 10 plus 10 explorer additions, 20 in all. The assessments are then used to cut them down to a final scorecard. | 10 in total; the existing 10 plus about 5 |
| Retention ρ | Anchor-coordinate diff: every future state is diffed against the anchor. | Step-by-step line tracking; build both and pick |
| Pipeline | Standalone registry first. `scoring/`, `analysis/` and the CI fixture stay untouched; integration is a follow-up. | Integrate now |
| Simulator | Latent edit units on procedurally generated Python-like code, with exact ground truth | Perturb real DECODE code; hand-written cases only |

## Context

The research question (`docs/nep-evaluation.md`, "Purpose and scope") is whether a model anticipates useful, durable development beyond reproducing the next snapshot. Our main contribution is new ways to evaluate NEP models. Before we score real models, we need evidence that each metric measures what it claims, ignores nuisance differences, and supports dependence-aware statistical comparison. This branch delivers five things:

1. A chosen candidate metric set.
2. Standardized metric definitions, in a doc and in `src/`.
3. A set of D assessment properties grounded in `nep-evaluation.md` sections 3, 4, 7, 9, 13 and 14.
4. Notebooks that run one property each, with the metric selection and settings in the first cells.
5. A seeded scenario simulator that records ground truth.

What exploration found:

- `docs/nep-evaluation.md` exists only on `origin/dev` and `analysis/eda`. Local `dev` is stale. The worktree must branch from `origin/dev`.
- `data/nep-metric-explorer.html` is gitignored, so it won't exist in the worktree. The chosen definitions must be transcribed into a committed doc.
- `src/nep_eval/metrics/` implements metrics 1–5 only. They are pooled functions over `examples.parquet` columns that `scoring/rows.py` builds. The README marks metrics 6–10 as blocked: no retention policy ρ has been defined yet. Every temporal metric, old or new, depends on ρ.
- Code to reuse:
  - `nep_eval.diffs`: `extract_blocks`, `line_work`, `split_lines` (diff_v1).
  - `nep_eval.matching`: `content_credit`, `match_credit`, `max_one_to_one`, `match_blocks` (match_v1).
  - `nep_eval.metrics.common`: `PooledValue`, `ratio`, `valid_rows`.
  - The existing pooled functions `pooled_edit`, `pooled_fir`, `pooled_work`, `pooled_em`, `pooled_jaccard` run unchanged on any table with the same columns.
  - `nep_eval.analysis.bootstrap`: `draw_resamples`, `cluster_bootstrap`, `paired_bootstrap`.
  - `nep_eval.data.Trajectory`, the data contract, and `nep_eval.provenance`.
- `eda/findings/decode_prior_knowledge.md` (on `analysis/eda`) gives calibration targets:
  - Median of 4 snapshots per trajectory and a mean of about 9 pairs per trajectory.
  - About 5 trajectories per developer.
  - About 114 developers in the test split.
  - Removal is 21% of first edits.
  - Unnecessary edits average 1.5 to 3.5 lines.
  - Retention is bimodal.
  - The paper gives no distribution of adjacent-edit sizes, so that stays a scenario setting.

## Setup

- Run `git fetch`, then `git worktree add .claude/worktrees/feat-evaluation -b feat/evaluation origin/dev`.
- Run `uv sync --extra test` with `--link-mode=copy` and a fresh `--cache-dir`. Plain sync fails on sniffio under the OneDrive hardlinks (see memory).
- Before long autonomous work, list every permission allow rule needed: uv, pytest, jupyter-execute with `PYTHONUTF8=1`, and git in the worktree.
- New area `metric-assessment/` holds `configs/`, `notebooks/`, `results/`, `findings/` and `README.md`, matching the `eda/` and `llm-trajectory-analysis/` convention.

## Task 1: Metric selection (20 candidates)

The project-context 10 plus 10 explorer additions. Each addition answers a question that the first 10 don't.

| # | Metric (source) | Question answered that no other metric answers | Cost |
|---|---|---|---|
| A1 | Location-only edit F1 (explorer) | *Where*: was the edit site found, whatever the text? | low |
| A2 | Content-only edit F1 (explorer) | *What*: was the right text proposed, whatever the site? With A1 and M3, this splits a miss into wrong site or wrong text. | low |
| A3 | Unnecessary lines on no-edit targets (explorer) | How large the harm is when the next state has no edit. FIR only counts how often it happens. | low |
| A4 | Worsening rate (explorer) | The share of edit targets where the prediction adds net work. Pooled work reduction nets gains against losses, which can hide this. | low |
| A5 | ExactWithin(H) (explorer) | Whether the whole file is reached exactly at any point in the window, which tests timing tolerance at the state level. | low |
| A6 | Rollback@H (explorer) | The share of edits matched at t+1 that are gone at checkpoint H. It is a simple endpoint counterpart to survival. | med |
| A7 | Line burden@H (explorer) | The cost side of anticipation: the share of predicted added lines that never appear, or appear and are then lost. | med |
| A8 | LeadLines (explorer) | Lead time on an editing-work clock (changed lines), not a snapshot clock. This tests whether lead depends on capture density. | med |
| A9 | Terminal edit alignment (explorer, redefined) | Agreement with the last observed state (nep-eval 7.8). It uses edit F1 against E(x, y_T), not Jaccard, because Jaccard is dominated by unchanged scaffold. | med |
| A10 | Prediction coverage (explorer) | Output reliability. It is needed to test informative missingness. | low |

Project-context metrics kept: M1 EM_h, M2 line Jaccard, M3 joint edit F1 (with P and R), M4 FIR, M5 pooled work reduction, M6 Stable F1_k, M7 Future@W, M8 Lead, M9 Durability, M10 Survival (Kaplan–Meier over editing progress). M2 is kept as a deliberate negative control for scaffold domination.

Explorer metrics excluded, with reasons:

- Variants of chosen metrics: stable precision and recall (reported as components of M6), gap-tolerant Stable F1 (assessed as a parameter of M6 in P7), mean per-task work (a weighting variant, handled in P9), improvement rate, fixed-horizon EM (this is M1 at h > 1), joint F1 without the operation factor, and token- and line-content F1 (matching-rule variants, handled in P3).
- Flawed versions of chosen metrics: FutureHit@H counts blocks from states that never coexist. Future@W replaces it.
- Close overlap with survival: Rollback@B.
- Properties of the data, not of a model (reported as support diagnostics): no-edit prevalence, stable-reference prevalence, reversion rate, repeated-context share, target ambiguity, and the oracle EM ceiling.

## Task 2: Standardized definitions

**Doc (single source of truth):** `docs/metric-definitions.md`. Every metric gets the same fields:

- The question it answers and its family.
- The formula, with a reference to nep-eval or project-context.
- Its units and its matching or retention rule, with version.
- The population, plus the rules for unavailable and censored values.
- Parameters and their defaults.
- Direction (whether higher is better), and whether the metric is conditional and on what.
- Known failure modes.

The doc also defines ρ.

**Retention policy ρ (`retention_v1`, anchor-coordinate):**

1. Align the lines of x with the lines of y_h using diff_v1's matcher (`SequenceMatcher(autojunk=False)`, matching blocks). Every block stays in anchor coordinates, so earlier edits never shift it.
2. Give each unaligned line of y_h a region (a, b). Here a is the last aligned anchor line before it and b is the next aligned anchor line after it. The file start and end count as boundaries.
3. **Insertion** at gap g: its retained lines are the order-preserving LCS between the block's lines and the unaligned y_h lines whose region contains g, meaning a ≤ g−1 and b ≥ g. This lets the region widen when the developer deletes neighboring anchor lines.
4. **Deletion** of x[s:e]: its retained lines are the anchor lines in [s, e) that are not aligned in y_h.
5. **Replacement:** ρ = (retained removed lines + retained added lines) / (|old| + |new|).
6. ρ(b, h) is the fraction of lines retained, and the block is *present* when ρ = 1. Lines are compared exactly, so whitespace counts. A partly edited line counts as lost.
7. The same ρ applies to predicted blocks (Lead, Durability, Survival, Rollback, Burden) and to reference blocks (Stable F1, Future@W).

**How the additions work on real text:**

- **A1:** q = L, with strict location as in match_v1.
- **A2:** q = C (LCS content credit), with no condition on site or operation. The one-to-one assignment then matters.
- **A3:** the mean of `line_work(ŷ, x)` over E₀, the valid examples whose target has no edit.
- **A4:** over E₊ = {valid, W > 0}, the share with D > W.
- **A5:** a hit at any j ≤ H counts as a hit, even if the trace ends early. With no hit and F < H the result is censored. Invalid outputs count as misses, as in M1.
- **A6:** I = predicted blocks with ρ(p, 1) = 1, and L = those with ρ(p, H) < 1. Pooled as ΣL / ΣI. The result is censored if F < H and unavailable if ΣI = 0.
- **A7:** over the predicted added lines, never retained in 1..H plus retained and then lost by H, divided by all predicted added lines. Pooled over examples with F ≥ H.
- **A8:** for each block with a confirmed Lead j, Σ_{ℓ=1..j} line_work(y_{ℓ−1}, y_ℓ), with y₀ = x.
- **A9:** pooled joint edit F1 of E(x, ŷ) against E(x, y_T), where T is the trajectory's last state. The distribution of T − a is reported, because endpoint exposure varies.
- **A10:** valid / scheduled.

**Code** (standalone; the existing pipeline is untouched and its tests keep passing):

- `src/nep_eval/retention.py` holds the anchor alignment, `rho(block, anchor, state)`, and the editing-progress clock u_j. The pure diff and alignment functions are `lru_cache`d. This changes no results; it only reuses work.
- `src/nep_eval/metrics/registry.py` holds:
  - `MetricInput`, a frozen dataclass with ids, `current`, `predicted | None`, and `futures: tuple[str, ...]`.
  - `MetricDefinition`, with `key`, `label`, `family`, `version`, `question`, `higher_is_better`, `unit` (`"example"` or `"block"`), `population`, `evidence(input, params) -> list[dict]` and `pool(table, params) -> dict[str, PooledValue]`.
  - `METRICS`, a dict, and `evidence_table(defn, inputs, params)`, a plain loop.
- Evidence rows always carry `status` (ok, unavailable or censored) and `reason`, plus the raw numerators and denominators.
- Evidence functions for M1–M5 wrap the existing per-example functions. The existing pooled functions are reused as they are.
- New modules, one per family:
  - `edit_diagnostics.py`: A1 and A2.
  - Additions to `intervention.py` (A3) and `work.py` (A4).
  - `future.py`: A5, M7 and A9.
  - `stability.py`: M6.
  - `anticipation.py`: M8 and A8.
  - `retention_metrics.py`: M9, M10 (KM with Greenwood standard errors, written by hand, no new dependency), A6 and A7.
- Unit tests use the explorer cases, transcribed to text fixtures. Their expected outcomes are already stated in the explorer, independent of this code.

## Task 5: Simulator (`src/nep_assess/simulation/`)

Latent edit units on procedurally generated Python-like code. Ground truth is known by construction, so text-based metrics can be compared with the true quantities.

- `units.py` defines `EditUnit(unit_id, site, op, old_lines, new_lines, kind ∈ {planned, transient})`, with variants for partial modification. A latent state is a frozenset of `(unit_id, variant)` pairs. `render(base, state) -> str`.
- `codegen.py` builds seeded base files from functions and statements, with identifier and literal vocabularies. Its settings control file length and the rate of repeated or generic lines, such as `return x` or `print(x)`, which stress alignment.
- `developer.py` runs a hierarchical process: developer → trajectories → steps.
  - At each step, the events are: add the next planned unit (durable), add a transient unit (removed after a geometric lifetime), roll back, partially modify, restore, or make a duplicate capture (no change).
  - Developer random effects: Beta for rollback propensity and Gamma for activity.
  - Trajectory length is calibrated to DECODE: median 4 snapshots, mean about 9, heavy tail, with a cap.
- `policies.py` holds the prediction policies. One `PredictionPolicy` has these settings: P(include each next unit), P(include a durable future unit at offset j), P(include a transient unit), the hallucination rate λ, P(wrong site), the content-corruption level, P(abstain), and P(invalid), which can be informative.
  - Named presets: `no_change`, `repeat_last_edit`, `next_oracle`, `stable_oracle`, `anticipator_j`, `transient_chaser`, `over_editor`, `wrong_site`, `partial_content`, `abstainer`, and `realistic(θ)`.
  - Policies may read the latent future. This is how model skill is simulated, and it is never metric input.
  - `repeat_last_edit` re-inserts the lines that the transition y_{a−1} → x added, directly after them. Without a previous state it is unavailable.
- `transforms.py` holds the nuisance and capture transforms: prepend unrelated code (a shift), grow the scaffold, insert duplicate snapshots at rate r, drop snapshots, merge transitions, and make unrelated edits elsewhere later.
- `truth.py` builds latent ground-truth tables per (example, predicted unit): whether it is in the next state, the first offset where it is present, the durable-run start, the loss offset, and the true retention per h.
- `generate.py` returns `nep_eval.data.Trajectory` objects (reusing the contract), an `examples` frame and the truth frames.
- **Seeding:** `np.random.SeedSequence(root, spawn_key=(stream, scenario, replicate, developer, trajectory))`.
  - The streams are DATA, CODE, MODEL, TRANSFORM and BOOT. Any trajectory can be regenerated alone, and the result doesn't depend on generation order.
  - Different policies share the DATA streams (common random numbers, so comparisons are paired).
  - Different dose levels share the MODEL uniforms, which are thresholded at each θ. This makes dose-response curves monotone by construction and keeps their variance low.
- **Scenarios** are named presets in `metric-assessment/configs/scenarios.yaml`: `stable_build`, `exploratory_churn`, `rollback_heavy`, `refactor_partial`, `idle_captures`, `repeated_text`, `large_edits` and `short_traces`.
- **Efficiency:**
  - Latent states are small integer sets, and each state's text is rendered once.
  - Reference-side alignments are independent of the model, so they are cached per (trajectory, anchor, h) and shared across policies.
  - The default dataset is about 114 developers × 5 trajectories × 9 anchors, roughly 5k examples.
  - Monte Carlo studies use a vectorized cluster-sum bootstrap (below).
  - No multiprocessing at first. Runtime is benchmarked in notebook 00.

## Task 3: Assessment properties (D = 10)

Common to all metrics:

| P | Property (nep-eval §) | Manipulation | Statistic and decision rule (declared before running) |
|---|---|---|---|
| P1 | Definitional correctness and edge cases (§6, 7.7, 14) | Hand-built micro-cases: empty edit or reference, censoring, abstention, invalid output | Expected vs actual table. Every case must match. The same cases also run as pytest tests. |
| P2 | Construct validity: known groups plus a latent-truth criterion (§4) | Pairs of policies run on the same trajectories | Paired cluster-bootstrap CI of Δ. Agreement with the expected sign. Spearman correlation between the metric and its latent-truth quantity, with a cluster CI. |
| P3 | Sensitivity, dose-response and partial credit (§4) | Vary one setting: θ, λ, corruption, site error | Curve with a bootstrap band. Spearman monotonicity. Slope relative to SE (responsiveness). Saturation. |
| P4 | Nuisance invariance and location equivariance (§4, 5) | Shift, scaffold growth, unrelated later edits | Paired Δ under each transform. TOST equivalence (90% CI inside ±δ) and the share of examples that changed. |
| P5 | Degenerate strategies and missing outputs (§6, 11) | No-change, repeat-last, over-edit, abstain-all; random vs informative P(invalid) | Score relative to a reference policy. Shift between the scheduled and the valid-only value. |
| P9 | Estimability and aggregation (§3, 13) | R Monte Carlo datasets; clustering strength; heavy-tailed edits | Empirical SE, design effect and ICC, CI coverage (cluster vs iid bootstrap, with MC SE), power and MDE at 114 developers, pooled vs macro vs developer weights, jackknife influence |
| P10 | Redundancy and complementarity (§9) | A grid of policy pairs × scenarios | Spearman matrix of paired Δ (not raw scores), clustering, rank-reversal counts |

Specific to some metrics:

| P | Property | Applies to | Statistic |
|---|---|---|---|
| P6 | Horizon, window and censoring support; effects of the conditioning population (§7.4–7.7) | Temporal metrics. Conditional ones: Lead, LeadLines, Durability, Survival, Rollback@H | Monotonicity in W, H and k. Common support vs available support. A scenario with "few but durable" vs "many but transient" matches. KM vs true survival under random and informative censoring. |
| P7 | Capture granularity and clock robustness (§3, 11) | Temporal metrics | Dose of duplicate or dropped snapshots: slope plus TOST. Snapshot clock vs work clock (M8 vs A8; M6 with and without the gap allowance). |
| P8 | Validity of the retention alignment (§7.3, 14) | Metrics that use ρ | ρ from text vs ρ from latent truth: confusion matrix by operation and stress case, sensitivity and specificity with Wilson CIs, and the bias each metric picks up |

Inference conventions:

- Effect sizes come with CIs. p-values are used only for declared tests.
- Multiplicity: Holm within a notebook's declared family of tests. Everything else is labeled exploratory.
- Every Monte Carlo estimate reports its MC SE.
- A "true" population value, needed for the MDE and power targets and for bias, is approximated by one large run of about 2,000 developers.
- The expected direction for each (metric, policy pair) in P2 is written into `docs/metric-definitions.md` before any notebook runs.
- Each notebook writes a tidy summary `(metric, property, check, estimate, lo, hi, verdict)` to `metric-assessment/results/<nb>/summary.csv`, along with `resolved_config.yaml` and `provenance.json`. These are committed.
- Raw evidence tables go to `results/<nb>/raw/*.parquet`. That folder is gitignored, because seed, config and commit regenerate it exactly.

## Task 4: Notebooks (`metric-assessment/notebooks/`)

The notebooks are `00_simulator_check` (calibration, reproducibility, runtime), `01_P1_definitions` through `10_P10_redundancy`, and `11_scorecard` (reads every results CSV into a metric × property verdict matrix).

Every notebook follows the same order of cells:

1. Markdown: the property in plain language, why it matters for the research question, the nep-eval section, the hypotheses for each metric, and the decision rules.
2. A **config cell** to edit: `CONFIG = ".../configs/base.yaml"` and `OVERRIDES = {metrics, scenarios, policies, metric_params, n_developers, n_replications, seed}`. `load_config` returns a typed dataclass, prints the resolved config and saves it with provenance (git hash and versions).
3. Simulate.
4. Predict.
5. Evidence tables.
6. One statistical step per cell, with the formula in markdown and the code in plain loops and pandas.
7. Figures. These follow the `dataviz` skill.
8. "Observed" markdown, then "Interpretation" markdown.
9. Save.

No `run_all()`. Helpers stay small and tested.

Assessment statistics go in `src/nep_assess/stats/`:

- A vectorized cluster-sum bootstrap for ratio metrics. It is validated to match `nep_eval.analysis.bootstrap.cluster_bootstrap` exactly on shared resamples. This is a deliberate second implementation: Monte Carlo needs R × B ≈ 10⁵ replicates.
- `tost_ci`, `mc_coverage`, `design_effect`, `power_curve` and `jackknife_influence`.

## Implementation order (each step tested before the next)

1. Worktree and environment. Commit this plan as the design record at `docs/superpowers/specs/2026-12-11-metric-assessment-design.md`.
2. `docs/metric-definitions.md`, including ρ and the P2 expected-direction table. **The user reviews it at this checkpoint**, because the definitions are research decisions.
3. `retention.py` and its tests.
4. Registry, the 20 metrics, and their tests.
5. Simulator and its tests, then notebook 00.
6. Statistics helpers and their tests.
7. Notebooks P1 to P10, then 11. Each is executed fresh and reviewed.
8. The area README and findings stubs.

## Verification

- `uv run pytest`: the existing suite plus new unit tests. The explorer cases provide the independent expected values. Simulator tests:
  - The same seed gives byte-identical output.
  - Generating a subset gives the same result as the full run for the same indices.
  - Scenario rates are recovered within the MC tolerance.
- The fast bootstrap equals `cluster_bootstrap` on identical resamples.
- Each notebook is run from a fresh kernel with `PYTHONUTF8=1 uv run --with nbclient --with ipykernel jupyter-execute --inplace <nb>`. It runs first on a small smoke config, then on the full config.

## Scope exclusions (flagged)

- JS and TS, and multi-file edits.
- Matching by structure or meaning (tree-sitter or an LLM judge).
- Execution correctness and human usefulness.
- Rolling and interactive rollouts.
- Real-model inference.
- Multiprocessing.
- Wiring the temporal metrics into `scoring/` and the CI fixture. That is a follow-up, once the assessments have vetted the metrics.
- Moves and refactors as their own operation. `retention_v1` breaks them down into deletes and inserts, and P8 reports how often that misleads.
- Commits and files carry no authorship attribution lines.

## Considerations to surface

- **Circularity:** the simulator encodes the same assumptions that motivate the metrics. Mitigations:
  - Truth is defined on latent unit ids, while metrics see only text.
  - The scenarios include adversarial stress cases.
  - Findings are labeled as conditional on the generative model, and need checking on real DECODE data later.
- Pass criteria are declared before results are seen, so the metrics are not tuned until they pass.
- The explorer's discrete "sites" become anchor-coordinate regions. Location-only F1 inherits match_v1's strict location rule, and location tolerance becomes a P3 dose.
- KM assumes independent censoring. Censoring can depend on behavior; P6 tests that case directly.

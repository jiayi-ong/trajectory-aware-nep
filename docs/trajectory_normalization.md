# Trajectory normalization for next-edit prediction

Research context and decision principles. Updated 2026-12-03.

## Purpose and scope

Our next-edit prediction (NEP) research asks whether a prediction anticipates useful, durable development beyond matching the immediately following snapshot. Normalization should make the observations, prediction contexts, and development horizons used in that evaluation comparable enough that differences in scores can be interpreted.

The motivating principle is to standardize evaluation units along relevant dimensions where defensible, and describe residual heterogeneity through conditional analysis or strata. Preserve meaningful differences in developer behavior. Uniform-looking trajectories are not an objective in themselves.

Normalization here concerns the construction and comparison of evaluation units and horizons. Merely scaling numerical features to a common range is a separate operation and does not resolve incompatible histories or unequal future exposure.

This document consolidates the Trajectory Cleaning Research discussion and the principles in **llm-assisted-trajectory-analysis.md**. It is a reusable analytical reference containing general guidelines and research directions. Empirical findings belong in separately versioned analysis reports. Methods, thresholds, sampling policies, and operational schemas remain research decisions. The companion **behavioral_segmentation.md** develops boundary inference and behavioral grouping; the essential shared concepts are defined here independently.

## 1. Concepts and the normalized datapoint

| Concept | Meaning in this research |
|---|---|
| Snapshot | The recorded full file at one observation, together with its provenance and timestamp. |
| Transition | The difference between consecutive recorded snapshots. It may combine several unobserved developer actions. |
| Candidate trajectory | A sequence assembled using dataset grouping identifiers and recorded chronology. Shared identifiers do not establish a single file, task, or intent. |
| Episode or segment | A contiguous stretch selected for sufficiently compatible coding context and objective. |
| Intent phase | A narrower interval interpreted as pursuing one local objective; it need not be an appropriate standalone evaluation unit. |
| Normalization | Choices about representation, redundancy, granularity, context, and horizon that improve comparability while preserving the phenomena being measured. |
| Behavioral stratum | An interpretable subset used to report conditional evaluation results. A learned cluster is one possible way to define it. |

A clean normalized datapoint comprises **N ordered context snapshots ending at a prediction anchor, followed by an observed future sequence within a sufficiently coherent context and compatible objective**. N is configurable; the anchor is the prediction point, not the complete context. Specify whether N counts raw or normalized snapshots and what observation span those snapshots cover. Equal context counts can still contain very different amounts of history.

The future must support the requested evaluation horizon and any extra observation required to judge persistence. A segment too short for one evaluation can remain useful for another. Neither syntactic validity nor agreement with the last snapshot is a universal condition of cleanliness.

Retrospective normalization and annotation may inspect future observations. Predictor inputs must contain only information available at the anchor. If future information selects anchors, endpoints, or eligible episodes, the resulting evaluation estimates performance on that retrospectively selected population; this selection must be disclosed.

## 2. Why normalization matters

### Statistical motivation

Snapshot density, file size, elapsed time, formatting activity, and task continuity can change what a nominally identical metric measures. A three-snapshot horizon might cover a few keystrokes in one trace and a substantial rewrite in another. Averaging these scores without describing their units can obscure the question being answered.

Heterogeneity does not make an average mathematically invalid. A useful population average requires a defined target population, weighting scheme, measurement rule, and treatment of missing future observations. Normalization improves measurement comparability; stratification explains remaining differences; dependence-aware uncertainty addresses correlated observations. These are distinct responsibilities.

For a score Y and behavioral grouping Z, the decomposition

```math
\mathrm{Var}(Y) = \mathbb{E}[\mathrm{Var}(Y \mid Z)] + \mathrm{Var}(\mathbb{E}[Y \mid Z])
```

distinguishes variation within groups from variation between their means. It motivates examining conditional results, not forcing every trajectory into the same distribution. Some within-group variation is substantive and should remain.

Splitting and resampling also change implicit weights. Giving every retained snapshot, anchor, segment, original trajectory, or developer equal weight answers different questions. A trajectory that produces many fragments must not silently gain influence because a segmentation rule created more observations. Normalization does not manufacture independent samples.

### Practical motivation

Removing redundant processing can reduce storage, diffing, model-context, and human-review costs. Compact change representations can make long files tractable. These benefits are useful only when they preserve enough evidence to recover important temporal behavior and to audit disputed cases. Computational convenience is an explicit trade-off, not evidence that discarded observations were irrelevant.

## 3. Evidence standards and dataset interpretation

Treat possible data problems and behavioral patterns as hypotheses until they have adequate support across the intended population. Their presence in an inspected example does not establish prevalence, and apparent agreement between a heuristic and a model does not establish semantic safety.

| Concern | General research direction |
|---|---|
| Eligibility and resource limits | Examine how filtering by length, size, language, or available context changes the population represented. |
| Annotation failure and missing evidence | Distinguish unsupported cases from negative findings; investigate whether missingness depends on trajectory properties. |
| Formatting and representation | Assess whether a proposed equivalence suppresses meaningful changes, rather than relying only on aggregate agreement. |
| Repeated model flags | Check annotation definitions, prompt assumptions, and independent evidence before treating repetition as confirmation. |
| Supplied reference fields | Establish what each field represents and how it relates to observations before defining targets or exclusions. |

Sampling weights can address a known sampling design under explicit assumptions. They do not recover unobserved populations automatically, including histories systematically excluded by eligibility or resource constraints.

Dataset documentation, chronology, identifiers, and reference texts should be interpreted together. For DECODE, consult the documented roles of completion identifiers, edit identifiers, timestamps, and outcome markers [N1]. Field names alone do not certify a correct endpoint, a complete history, or coherent file membership. An edit following a completion can be expected; a missing marker can reflect record coverage rather than absence of the event. Verify these relationships before classifying discrepancies as errors. Use `edit_full_file` for observed full-file states, and distinguish snippet representations from full files and differences between states.

## 4. Preserve the distinction between nuisance and behavior

Every proposed equivalence should state what information it discards and why that information is irrelevant to a particular evaluation.

- **Consecutive duplicate states:** redundant text can be represented once for some analyses, while duration, multiplicity, ordering information, and source membership remain available. A repeated state after an intervening change is a return, not a duplicate to erase.
- **Formatting:** indentation, whitespace inside literals, line continuations, quote changes, comments, import ordering, and language-specific punctuation can affect execution or the prediction task. Formatting aspects can coexist with substantive edits. A comparison view should not overwrite raw target text.
- **Incomplete or broken code:** a half-written expression, temporary syntax error, and its repair can be central to development. Parse failure can reflect a genuine state, an unsupported language, or a recording artifact. These explanations require different treatment.
- **Truncation:** a missing suffix can resemble a deliberate deletion. Preserve ambiguity until evidence supports one interpretation. Removing a suspicious observation does not establish that the states on either side were directly consecutive.
- **Redactions:** inconsistent placeholders can introduce apparent changes. Normalize only verified equivalent representations and preserve distinctions between different entities. A single replacement token for all redactions can conceal real edits.
- **Refactors and rewrites:** low textual retention can coexist with continuity of intent or behavior. Textual, structural, and inferred semantic retention are different measurements.
- **Exploration and reversal:** temporary additions, abandoned alternatives, and partial undo operations are legitimate behaviors. Smoothness or monotonic convergence toward the final observation must not define cleanliness.

Preserve immutable raw observations and traceable mappings to every derived representation. It should be possible to explain which apparent changes disappeared, which observations were collapsed, and which evidence remains uncertain.

## 5. Axes of normalization

Normalization is a collection of separable choices, not a single universal transformation.

| Axis | What comparability might require | Main risk |
|---|---|---|
| Identity and continuity | Compatible file/context histories and defensible ordering. | Mistaking a rewrite for a file change, or treating related-looking files as one history. |
| Observation redundancy | Accounting for repeated captures and capture frequency. | Losing dwell time or non-adjacent recurrence. |
| Observation granularity | Comparable amounts of meaningful work between retained states. | Removing short-lived reversals, repairs, or valid prediction opportunities. |
| Text representation | Distinguishing presentation differences from task-relevant changes. | Hiding meaningful syntax, literals, comments, or exact-match differences. |
| Change magnitude | Interpretable absolute and relative edit measures. | Confounding a local edit with whole-file length or equating all changed lines. |
| Context exposure | Declared context count, selection rule, and history span. | Treating equal N as equal information. |
| Future exposure | A clear clock and sufficient follow-up. | Changing the meaning of persistence or converting censoring into failure. |
| Reference alignment | Known relationships between observed states and supplied references. | Treating an unverified outcome or last observation as accepted truth. |

Different evaluations may reasonably use different derived views of the same trace. Identical normalization across all metrics is not automatically desirable; the relationship between views must remain explicit.

Within a comparison, predictions, references, and baselines need the same declared equivalence rules. Preserve the distinction between an exact no-change prediction and an edit that disappears only under a particular comparison view.

## 6. Development clocks and resampling

| Clock or reference | What it measures | Important limitation |
|---|---|---|
| Raw snapshot count | Number of recorded state observations. | Depends on the recording process; count is not elapsed time or progress. |
| Elapsed time | Wall-clock interval between observations. | Includes inactivity, interruptions, work elsewhere, and unobserved edits. |
| Cumulative edit work | Sum of declared change magnitudes over observed transitions. | Counts exploration and undo work; depends on representation and capture granularity. |
| Net displacement | Difference from an anchor or other reference state. | Can return to zero after extensive work and cannot generally order a trajectory monotonically. |
| Last observed state | A reference at the observation cutoff. | May be unfinished, incorrect, unrelated to the anchor, or followed by unobserved work. |

Conceptually, with a declared distance d and snapshots S_i,

$$
W_{a:b}=\sum_{i=a+1}^{b}d(S_{i-1},S_i),\qquad
D_{a:b}=d(S_a,S_b).
$$

For A → B → A, cumulative work is positive while net displacement is zero. Neither quantity establishes usefulness or correctness. Calling cumulative work "progress" would introduce an unwarranted interpretation.

Line-based churn and token-level edit work answer different questions. A line-based normalized churn measure may divide added plus removed lines by the total line count before and after a transition; its definition and denominator must be explicit. Editing one character can mark an entire line as replaced. Long unchanged files can make large local edits appear small. Examine absolute work, relative work, and locality together; a scalar normalization cannot preserve every distinction.

Resampling by elapsed time or edit magnitude can improve horizon comparability, but exact equality may be impossible because recorded states are discrete and bulk changes overshoot a nominal budget. Selecting an observed state is different from interpolating or synthesizing code. Synthetic intermediate files would require a separate task definition and validation.

Collapsing typing runs can remove capture noise, yet choosing their endpoints using later observations is retrospective selection. Changes in granularity can also change measured cumulative work. Record this interaction rather than assuming a change budget is invariant to preprocessing.

Persistence expressed as k consecutive observations depends on which observations are counted. Retain the relation to the raw sequence and distinguish normalized-observation survival, observed elapsed duration, and edit-work survival. Sparse observations establish survival at recorded states, not continuous persistence between them. Within a measured horizon, a context departure or end of recording can censor retention; neither demonstrates abandonment. Any statistical correction for censoring needs assumptions about the observation process.

A prediction remains attached to its original anchor when evaluation horizons vary. Moving the anchor or supplying later context changes the available information and therefore the prediction problem, rather than extending the evaluation of the same prediction.

## 7. Interaction with segmentation and behavioral grouping

Incompatible histories can corrupt normalization measures, while formatting or capture artifacts can produce false boundary signals. Their interaction should be investigated without conflating their objectives.

Temporal segmentation asks where a contiguous episode changes. Behavioral grouping asks which resulting episodes exhibit comparable patterns. Stratification asks whether evaluation should report separate conditional results. These decisions can be revised together, but improvement in one surrogate is not proof of improvement in the others.

For A → B → A, preserve the contiguous episodes and separately represent a possible relationship between the two A episodes. Joining them without qualification invents an adjacent transition across an interruption. A non-adjacent link can support recurrence analysis without authorizing a continuous prediction horizon.

Clustering is optional. Residual variation may be better described by overlapping tags or continuous dimensions such as reversal burden, edit locality, and intermediate-state frequency. Quality artifacts should be distinguished from legitimate behavioral difficulty. Post-normalization feature structure is more relevant to this question than clusters formed from heterogeneous raw snapshots.

## 8. What counts as a good normalization?

Goodness is multidimensional. Reduced variance, fewer snapshots, or higher model scores alone are insufficient.

| Criterion | Questions that analysis should answer |
|---|---|
| Integrity | Are identity, chronology, missingness, and reference relationships documented? Can every derived unit be traced back? |
| Behavioral fidelity | Are important edits, repairs, reversals, and context returns retained? Which task-relevant distinctions are lost? |
| Nuisance invariance | Do confirmed irrelevant recording or presentation differences stop driving the relevant comparison? |
| Horizon comparability | What variation remains in elapsed time, substantive work, context exposure, and follow-up at a nominal horizon? |
| Coverage | Which populations, languages, file sizes, behaviors, and uncertainty levels are retained or excluded? |
| Statistical defensibility | Are weights, dependence, selection, and censoring aligned with the stated estimand? |
| Robustness | Do reasonable alternative representations and granularity choices materially change conclusions? |
| Practical value | Is computational or review cost reduced enough to justify information loss and additional complexity? |

Examine raw and normalized measurements on comparable source observations, with transformations separated analytically where possible. A decline in formatting-driven work is useful only if meaningful edits remain visible. A gain in prediction score can arise from deleting difficult examples or shortening horizons rather than better measurement.

Human review should cover representative ordinary cases, proposed interventions, unmodified controls, ambiguous cases, and populations that resource limits could exclude. Targeted stress cases reveal failure modes; they do not estimate population prevalence. LLM judgments are provisional evidence, not an independent gold standard. Confidence labels require evidence-based definitions and must not be interpreted as calibrated probabilities.

## 9. Concise literature review

The literature supplies methodological analogies and measurement tools. Transfer to coding trajectories is a research hypothesis, not an established result of these papers.

| Source | Relevant contribution | Implication for this project |
|---|---|---|
| DECODE dataset card [N1] | Documents developer-edit fields and their stated roles. | Validate grouping and reference semantics against observed records before defining targets. |
| Falleri et al., 2014 [N2] | AST differencing represents source changes, including moves, beyond line additions/deletions. | Structural comparisons can complement text measures; structural similarity does not prove semantic equivalence, and incomplete states complicate parsing. |
| Pullenayegum and Lim, 2016 [N3] | Reviews how outcome-related observation timing affects longitudinal analysis and the assumptions of remedies. | By analogy, investigate whether capture intensity depends on editing behavior. Uniform resampling alone does not establish an unbiased behavioral sample. |
| Cuturi and Blondel, 2017 [N4] | Soft-DTW compares variable-length series through flexible temporal alignment. | Alignment may support descriptive comparison of feature sequences. Treating temporal shifts as equivalent can remove information that anticipation or persistence metrics need. |
| Simon, Lee, and Verleysen, 2006 [N5] | Shows that representation and preprocessing can materially affect meaningful subsequence clustering. | Apparent grouping may reflect observation geometry; this is not evidence for applying their preprocessing directly to code. |
| Truong, Oudre, and Vayatis, 2020 [N6] | Organizes offline change-point methods by cost, search, and constraints. | A normalization study should distinguish the representation of work from the criterion used to split it. |

## 10. Reusable evidence and reporting principles

Keep deterministic measurements, inferred behavioral judgments, and normalization decisions distinguishable and linked. Scalar measurements and standardized labels should be available in tabular form, with explicit units, denominators, entity scope, missingness, and source identifiers. Multiple compatible labels should not be forced into a single exclusive category.

Human-readable trajectory reports should reflect those same records, cite important transitions and non-adjacent states, and explain intervention rationale and uncertainty. Whole-trajectory interpretation must reconcile local observations, recurring contexts, and reference variants; concatenating isolated snapshot descriptions is insufficient. Aggregate reports should state coverage and population weights, distinguish trajectory-, segment-, anchor-, and transition-level results, and retain drill-down evidence.

Record dataset identity, provenance, representation and measurement definitions, normalization policy, label vocabulary, prompts, model settings, and analysis versions. Preserve source mappings, retained observation spans, and reasons for exclusions or censoring. These principles define an evidence contract without prescribing a storage layout or implementation.

## 11. Questions to carry into further work

- Which nuisance factors actually distort the evaluation, and which apparent variation reflects genuine prediction difficulty?
- What population and weighting scheme should each reported average represent?
- Which clock best supports each metric, and how sensitive are findings to alternative clocks?
- How much context and future support remains after defensible continuity boundaries?
- When is apparent truncation distinguishable from real deletion, or placeholder variation from real edits?
- Which behaviors require preservation of intermediate states at finer granularity?
- Does residual heterogeneity warrant interpretable strata, learned clusters, or continuous conditional analysis?
- What evidence would justify a transformation's information loss and computational cost?

## References

[N1] Liang, J. T., DECODE dataset card. [Author-maintained dataset documentation](https://huggingface.co/datasets/jtliang/decode). Consulted 2026-12-03.

[N2] Falleri, J.-R., Morandat, F., Blanc, X., Martinez, M., and Monperrus, M. (2014). *Fine-grained and Accurate Source Code Differencing*. ASE. [Author-hosted paper](https://www.labri.fr/perso/xblanc/data/papers/ASE14.pdf).

[N3] Pullenayegum, E. M., and Lim, L. S. H. (2016; first published online 2014). *Longitudinal data subject to irregular observation: A review of methods with a focus on visit processes, assumptions, and study design*. Statistical Methods in Medical Research. [Publisher abstract and record](https://journals.sagepub.com/doi/10.1177/0962280214536537). The observation-process analogy here is based on the abstract; full text was not accessible.

[N4] Cuturi, M., and Blondel, M. (2017). *Soft-DTW: a Differentiable Loss Function for Time-Series*. ICML, PMLR 70, 894–903. [Paper and proceedings record](https://proceedings.mlr.press/v70/cuturi17a.html).

[N5] Simon, G., Lee, J. A., and Verleysen, M. (2006). *Unfolding preprocessing for meaningful time series clustering*. Neural Networks 19, 877–888. [Author-hosted paper](https://perso.uclouvain.be/michel.verleysen/papers/neuralnetworks06gs.pdf).

[N6] Truong, C., Oudre, L., and Vayatis, N. (2020). *Selective review of offline change point detection methods*. Signal Processing 167, 107299. [Author-hosted paper](https://www.laurentoudre.fr/publis/TOG-SP-19.pdf).

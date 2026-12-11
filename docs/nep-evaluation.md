# NEP evaluation: principles for metrics and experimental design

Research context and decision principles. Updated 2026-12-03.

## Purpose and scope

Our next-edit prediction (NEP) research asks whether a model anticipates useful, durable development beyond reproducing the immediately following snapshot. Evaluation should distinguish what the model changes, where it changes it, when the change becomes relevant, and whether its effects persist.

Observed developer behavior supplies evidence about these questions. It does not establish every valid alternative edit, the developer’s complete intent, functional correctness, or the work that would have occurred after accepting a prediction.

This document consolidates the evaluation principles developed across our discussions. It complements `trajectory_normalization.md` and `behavioral_segmentation.md`, while defining the essential concepts independently. It provides motivations, metric-design considerations, implementation guidelines, experimental principles, and directions for ablation analysis. Empirical results belong in separately versioned reports.

Methods, thresholds, matching tolerances, clocks, and primary outcomes remain protocol decisions. A metric should enter a reported scorecard only when its implementation supports the interpretation claimed for it.

## 1. Define the evaluation question before selecting metrics

Different evaluation questions require different reference objects and support different conclusions.

| Question | Relevant comparison | Interpretation |
|---|---|---|
| Immediate prediction | Prediction versus the next recorded state or transition. | Agreement with the next observed action at the recording granularity. |
| Future alignment | The same prediction versus subsequent states within a declared window. | Whether a prediction agrees with something observed later. |
| Stable edit prediction | Predicted edits versus reference edits whose effects persist. | Recovery of changes satisfying a declared durability requirement. |
| Retention and survival | Matched edit effects followed through later observations. | How much remains, or when an effect first disappears. |
| Endpoint alignment | Prediction versus a designated later endpoint. | Agreement with that endpoint under its stated meaning. |
| Remaining work | Distance to a reference before and after the prediction. | Change in an explicit offline editing-cost proxy. |
| Developer usefulness | Human judgments or observed interaction outcomes. | Evidence about relevance, acceptance, effort, or disruption. |
| Functional correctness | Execution or other validated behavioral checks. | Correctness within the available specification and execution environment. |

These measurements overlap, but they are not interchangeable. A prediction can match the immediate edit and be short-lived. It can anticipate a later change while being inappropriate to apply immediately. It can reduce textual distance while introducing a behavioral defect.

The **estimand** is the population quantity an analysis intends to estimate. Specify it before aggregation: performance per prediction opportunity, per original trajectory, per developer, per edit, or per unit of editing work. These choices assign different influence to long histories, prolific developers, and large edits.

Heterogeneity does not make an average mathematically invalid. Its interpretation depends on the target population, measurement rule, weights, missingness, and dependence structure.

## 2. Assumptions about clean and normalized trajectories

A usable datapoint comprises **N ordered context snapshots ending at a prediction anchor, followed by an observed future within a sufficiently compatible coding context and objective**.

N is configurable. State whether it counts raw or normalized observations, how contexts are selected, and what span of history they cover.

“Clean” means that the evidence supports the intended comparison. It does not require every snapshot to compile, every edit to be useful, or development to converge monotonically toward the last observation.

| Assumption | Why it matters | Consequence when unsupported |
|---|---|---|
| Compatible artifact identity | Predicted and reference changes must concern the intended file or artifact. | Apparent deletions, rewrites, and persistence failures may reflect unrelated files. |
| Defensible chronology | Immediate targets and anticipation offsets depend on order. | Ties, duplicates, or incorrect ordering can change the prediction task. |
| Adequate observation continuity | Recorded transitions must have an understood relationship to intervening work. | A transition can combine several actions or bridge an unobserved interval. |
| Compatible future context | Later observations must remain relevant to the anchor. | A context departure can invalidate a reference or end interpretable follow-up. |
| Comparable context exposure | Inputs should provide understood amounts of historical information. | Equal snapshot counts can conceal unequal time spans, edit work, or token budgets. |
| Comparable future exposure | Horizon and persistence requirements need explicit units. | The same nominal threshold can represent very different development intervals. |
| Known reference meaning | Supplied outcomes and final observations need validated interpretation. | An endpoint may be unfinished, unrelated, or inconsistent with the observed sequence. |
| Traceable transformations | Normalized observations must map back to source evidence. | Apparent improvements cannot be audited or separated from changed task difficulty. |

For DECODE, interpret identifiers, timestamps, outcome markers, and full-file fields together. The author-maintained documentation describes their intended roles; those descriptions do not independently certify coherent grouping, complete histories, or correct endpoints.

### How unclean data affects evaluation

Data problems can distort scores in either direction.

- Mixed contexts can create false negatives through unrelated targets or false positives through coincidental overlap.
- Duplicate captures can inflate apparent persistence and overrepresent particular states.
- Missing observations can hide reversals or make separated states appear adjacent.
- Truncated files can resemble deliberate deletions and reward destructive predictions.
- Uncertain endpoints can penalize sensible alternatives or reward reproduction of unfinished work.
- Aggressive segmentation can remove contradictory follow-up and make edits appear more durable.
- Eligibility filters can select easier populations while increasing reported averages.

Keep integrity failures, legitimate difficult behavior, uncertain evidence, and unsupported measurements distinguishable. A rollback is behavior; an ordering error is a data problem. Parse failure alone does not distinguish incomplete code from corrupted extraction.

Normalization should improve comparability while preserving substantive behavior. It does not manufacture independent samples or recover unobserved developer actions.

## 3. Autocorrelation and the recording process

Coding trajectories contain several sources of dependence.

**Shared state.** Consecutive files often retain most of their text. Whole-file similarity can therefore remain high when the model predicts none of the relevant edit.

**Related actions.** Consecutive edits may implement one change, propagate a rename, repair an earlier action, or explore alternatives. Several recorded transitions can represent one broader editing episode.

**Overlapping evaluation windows.** Neighboring anchors share contexts and future references. Their scores can be dependent even beyond the dependence in the underlying editing process.

**Repeated observations of one effect.** A persistent edit may receive credit at many anchors or future offsets. More observations do not necessarily represent more distinct predictive achievements.

**Behavior-dependent capture.** Observation density may differ during typing, pauses, bulk operations, and navigation. Uniform resampling does not establish that the resulting sample represents developer activity without bias.

These mechanisms have different consequences:

| Consequence | Evaluation response |
|---|---|
| High similarity from unchanged code | Measure edits relative to the anchor and include a no-change baseline. |
| Overweighting dense histories | Declare anchor selection and aggregation weights. |
| Inflated persistence from repeated captures | Define the persistence clock and examine capture-density sensitivity. |
| Overstated statistical precision | Preserve dependence in uncertainty estimation. |
| Leakage between data partitions | Keep overlapping histories and related source observations together. |
| Repeated credit for one change | Distinguish opportunity-level performance from distinct-effect analysis. |

Autocorrelation in a code representation is not identical to autocorrelation in metric scores. Diagnose the quantities relevant to the analysis, including score sequences and paired model differences.

For a stationary scalar score sequence with sufficiently short-range dependence, the familiar approximation

$$
n_{\mathrm{eff}}
\approx
\frac{n}{1+2\sum_{\ell=1}^{\infty}\rho_\ell}
$$

illustrates why positive serial correlation can reduce information relative to the raw observation count. It should not be applied mechanically to short, irregular, nonstationary coding episodes or to nonlinear pooled metrics.

### What robustness against autocorrelation should mean

A metric cannot generally make dependent observations independent. Robust evaluation combines several protections:

1. Avoid rewarding unchanged scaffold or redundant captures.
2. Use explicit development clocks and population weights.
3. Preserve dependence when estimating uncertainty.
4. Examine sensitivity to anchor spacing and observation granularity.

Do not remove temporal structure merely to reduce correlation. Recent editing behavior is also a legitimate predictive signal.

Capture invariance requires a precise claim. A requirement expressed as “q consecutive recorded states” necessarily depends on recording density. It cannot simultaneously be fully invariant to inserted duplicate captures unless its observation units or counting rule change.

## 4. Desirable theoretical properties of metrics

A useful score measures a defensible construct and behaves predictably under relevant transformations.

| Property | Desired behavior | Qualification |
|---|---|---|
| Construct validity | The score corresponds to the stated question. | Text agreement should not be labeled correctness or usefulness. |
| Sensitivity to consequential differences | Wrong content, location, operation, and unnecessary changes affect credit. | Different failure costs may require separate measurements. |
| Nuisance invariance | Verified irrelevant capture or presentation differences do not dominate. | Invariance must preserve task-relevant distinctions. |
| Location equivariance | Unrelated earlier insertions do not make an otherwise identical edit appear misplaced. | Requires alignment rather than fixed absolute line numbers. |
| Controlled partial credit | Similar but incomplete edits receive bounded, interpretable credit. | Generic shared text should not dominate matching. |
| Resistance to excessive editing | Correct fragments do not erase penalties for unsupported changes. | Recall alone is insufficient. |
| Consistent temporal meaning | Persistence, anticipation, and endpoint agreement use explicit clocks and references. | Longer windows change opportunity and difficulty. |
| Transparent edge cases | Empty edits, absent references, censoring, and unsupported operations have declared treatment. | A default numerical value can silently change the estimand. |
| Stable interpretation across scale | Large files and edits do not dominate accidentally. | Absolute and normalized measurements answer different questions. |
| Statistical estimability | The score can be aggregated and assigned uncertainty consistently. | Nonlinear scores require retaining their underlying quantities. |

An evaluation “metric” need not satisfy the mathematical axioms of a distance function. Symmetry and the triangle inequality are not universal requirements for prediction quality. Conversely, using a valid mathematical distance does not establish that it measures developer value.

Properties can conflict. Exact text matching offers reproducibility but penalizes valid alternatives. Flexible semantic matching accommodates alternatives but introduces annotation uncertainty. State these trade-offs rather than treating one representation as universally superior.

## 5. Edit representation and matching

### Separate file-state similarity from edit accuracy

A whole-file score compares the predicted state with a reference state. An edit score compares changes relative to the anchor.

For anchor state $S_a$, predicted state $\hat S$, and reference state $S_r$, define a declared edit extraction procedure $E$:

$$
P=E(S_a,\hat S),
\qquad
R=E(S_a,S_r).
$$

The extraction procedure determines edit units, boundaries, operations, and coordinates. Different valid diff algorithms can produce different decompositions, especially around repeated text, moves, and adjacent changes.

Block-level F1 depends on how blocks are split or merged. Canonical extraction and granularity sensitivity are therefore part of metric validity.

### Define location for every operation

| Operation | Location evidence |
|---|---|
| Insertion | A gap between anchor elements, including beginning and end positions. |
| Deletion | The removed span in anchor coordinates. |
| Replacement | The replaced anchor span and its associated new content. |
| Move or refactor | A separately supported representation, or an explicit decomposition into simpler operations. |

Insertions have zero-width source spans, so ordinary span-overlap formulas need an explicit gap convention. A deletion cannot be evaluated using added text because its added payload is empty.

Use context and alignment to distinguish repeated occurrences of identical text. Absolute line numbers drift as earlier edits occur.

### Match content, location, and operation jointly

Content-only overlap can reward a correct string in the wrong place. Location-only overlap can reward an incorrect action in the right region.

Joint matching should establish which predicted and reference edits correspond, with declared compatibility rules and partial credit. Where one-to-one correspondence is intended, optimize total admissible credit rather than relying on a greedy pairing.

Do not combine independently optimized content and location matches as though they referred to the same edit pair.

If character-level longest common subsequence supplies content credit, specify the compared payloads, normalization, and denominator. It is different from longest common substring, heuristic sequence matching, and semantic equivalence.

Whitespace treatment also needs justification. Stripping indentation can erase meaningful distinctions in Python. Blank lines, comments, literals, and final newlines should follow declared comparison rules.

## 6. Immediate prediction and intervention

Immediate evaluation should distinguish:

- Full-state exact match.
- Joint edit precision, recall, and F1.
- Content, location, and operation diagnostics.
- Intervention on observed no-edit targets.
- Output validity and coverage.

These are complementary views of one prediction.

### No-change cases

Returning the anchor unchanged is a necessary baseline. It reveals how much apparent performance comes from state persistence and unchanged text.

For edit retrieval:

- No prediction against a positive reference misses the reference edits.
- A prediction against an empty reference introduces false positives.
- Empty prediction and empty reference provide no positive edit evidence.

Do not award perfect positive-edit F1 to every correct abstention. Exact match and intervention measures should capture that behavior.

Define false intervention against the stated reference and horizon. A change absent from the next recorded state may appear later, so immediate false intervention is not proof that the change could never be useful.

Report its denominator explicitly: the relevant population is observed no-edit opportunities, not all predictions.

### Coverage and failures

Keep missing outputs, generation failures, parse failures, invalid patches, and valid abstentions distinguishable.

Failed predictions must remain visible in the requested-opportunity denominator. Conditional scores among valid outputs can be useful, but cannot alone support a comparison when models have different failure rates.

Any fallback or recovery rule belongs to the evaluated system and must be disclosed. Silently converting an invalid output into no-change can conceal a reliability problem.

## 7. Temporal evaluation

Use separate notation for:

- $h$: future offset from the anchor.
- $W$: future search-window size.
- $q$: persistence requirement.

This avoids using “k” for several different concepts.

### 7.1 Hold the prediction fixed

Generate once from information available at an anchor, then score the saved prediction against later observations.

Supplying later context and generating again changes the prediction problem. Prompting explicitly for a farther-ahead state is also a separate condition.

Distinguish three designs:

| Design | What changes |
|---|---|
| Fixed prediction, varying horizon | The reference moves through the future. |
| Rolling prediction | The model receives newer context at later anchors. |
| Interactive rollout | Predictions affect subsequent states under an acceptance or simulation policy. |

A rolling or interactive result cannot be interpreted as farther-ahead accuracy of the original prediction.

### 7.2 Stable next-edit F1

Stable next-edit evaluation asks whether a prediction recovers immediate reference edits whose effects remain through a declared follow-up interval.

For eligible example $i$, let:

- $P_i$ be its predicted edit units.
- $R_i^{(q)}$ be immediate reference units satisfying the persistence rule.
- $C_i$ be admissible matched credit against those stable units.

For equally weighted units, pooled stable F1 can be expressed as:

$$
\mathrm{F1}_{\mathrm{stable}}
=
\frac{2\sum_i C_i}
{\sum_i |P_i|+\sum_i |R_i^{(q)}|}.
$$

Use a consistent unit and weighting system throughout.

Important design principles are:

- Determine reference stability independently of the prediction.
- Apply the temporal reference filter before matching.
- Retain all predicted units in the precision denominator.
- Use a model-independent eligibility population.
- Report sufficient-follow-up coverage and stable-reference prevalence.
- Declare whether the first target state counts toward $q$.

Predicting a real but transient next edit can improve immediate accuracy while harming stable-edit precision. That difference follows from the construct being measured.

### 7.3 Persistence requires tracking edit effects

Text appearing somewhere later is insufficient evidence that an edit survived.

| Edit | Evidence needed for retention |
|---|---|
| Addition | The introduced occurrence remains in its corresponding context. |
| Deletion | The specific original occurrence remains removed under defensible alignment. |
| Replacement | The relevant removal and introduced effect remain appropriately associated. |

Repeated text, shifted locations, partial modifications, and later restoration complicate tracking. Global payload search cannot reliably distinguish these cases.

A general retention score should remain unsupported until alignment handles the operations it claims to measure. Restricted analyses can still be useful, provided their scope and excluded-operation coverage are explicit.

Textual, structural, and semantic retention are separate measurements.

### 7.4 Future-window alignment

Let $s_i(h,q)$ score a fixed prediction against the future at offset $h$, with persistence support $q$ where required. An optimistic window score is:

$$
\mathrm{Future}_i@W
=
\max_{1\le h\le W}s_i(h,q).
$$

This asks whether any eligible future position provides a favorable match. It is not next-step accuracy.

Specify whether the score compares whole states, anchor-relative edits, or another object. Comparing a prediction with accumulated changes from the anchor differs from comparing it with a later local transition.

Additional considerations:

- Larger windows provide more matching opportunities.
- Persistence near the end of the search window requires additional follow-up.
- A maximum of per-example scores is not pooled micro-F1.
- Selecting the best time separately for every predicted block can combine incompatible states that never coexisted.
- Comparisons across $W$ need either common support or explicit reporting of changing eligibility.

Future-window evaluation measures timing tolerance. It does not remove all reference ambiguity.

### 7.5 Anticipation lead

A first durable-match offset can be defined as:

$$
h_i^*
=
\min\{h:\text{a full match begins a qualifying retention run at }h\}.
$$

Report the fraction obtaining such a match alongside the offset distribution. A conditional mean among successful matches can look favorable while most predictions never match.

Distinguish observed non-hits from insufficient follow-up. Express offsets in a declared clock.

A larger offset indicates farther anticipation relative to observed occurrence, but is not automatically better. The prediction may depend on intervening edits or be disruptive when suggested early.

### 7.6 Durability, survival, and restoration

| Concept | Suggested interpretation |
|---|---|
| Durability | Conditional on a first full match, the retained fraction of its effects over later observations. |
| Survival | Conditional on an exact immediate edit match, time or development exposure until the first loss of its effect. |
| Restoration | Reappearance after an observed loss. |
| Reversion | Return toward an earlier state under a declared exact or partial criterion. |

Durability may allow partial retention and recovery. Survival treats the first failure as an event; later restoration does not erase it.

A survival analysis beginning at a later first match is possible, but describes a different population from survival of immediate matches.

Conditional retention measures must accompany unconditional match rates. A model with very few correct predictions can have high survival among those few.

### 7.7 Censoring and observation limits

End of recording, missing observations, incompatible context departures, and uncertain alignment can end interpretable follow-up. They do not establish abandonment.

For fixed-window metrics, use a consistent eligibility policy. For event-time analysis, preserve observed failures and censoring information according to the declared event definition.

Censoring may depend on behavior. A context departure can relate to task completion, abandonment, or navigation. Standard survival procedures do not automatically correct this selection.

Sparse observations establish presence at recorded states, not uninterrupted persistence between them. A recorded loss also need not identify its exact wall-clock time.

### 7.8 Endpoint alignment

Distinguish a fixed-horizon endpoint, the last observed state of an episode, and a supplied dataset outcome.

A variable episode endpoint creates unequal future exposure. A supplied outcome requires validated semantics. Neither should automatically be called the final correct program.

Agreement with an endpoint measures endpoint alignment, not necessarily immediate relevance, durability, or correctness.

## 8. Remaining work and developer value

A transparent offline proxy compares distance to a reference before and after applying a prediction.

For a declared cost function $d$:

$$
B_i=d(S_{a_i},S_{r_i}),
\qquad
A_i=d(\hat S_i,S_{r_i}).
$$

A pooled relative reduction is:

$$
R_{\mathrm{work}}
=
\frac{\sum_i B_i-\sum_i A_i}
{\sum_i B_i}.
$$

Positive values indicate reduced remaining distance. Negative values indicate increased distance and should remain visible.

Specify the editing unit and costs. A line replacement may count as one replacement or as a deletion plus an insertion. Character distance treats bulk deletion, cursor movement, and substitutions differently from realistic editor actions.

Per-example ratios are undefined when baseline work is zero and can be unstable for small denominators. Pooled ratios and averages of individual ratios answer different questions.

No-edit opportunities also matter: unnecessary predictions can introduce work where baseline work was zero. Include that harm in the declared aggregate or report it separately.

Coeditor provides a precedent for comparing line, character-edit, and keystroke-based cost models, while explicitly recognizing their different assumptions. Its interactive simulation does not establish that these quantities equal observed developer time.

Applying a prediction also changes the state from which a developer would continue. The recorded future is not an observed counterfactual response to that prediction. Remaining-work reduction is therefore a replay-based proxy.

## 9. Build a compact, complementary scorecard

Metric selection should prioritize distinct scientific questions over the number of available formulas.

| Role | Candidate measurements |
|---|---|
| Primary outcome | One prespecified measure aligned with the central claim, such as validated stable joint edit F1. |
| Essential safeguards | Coverage, intervention on no-edit cases, and signed remaining-work change. |
| Immediate diagnostic | Joint immediate edit accuracy and exact match. |
| Temporal diagnostics | Future-window alignment, match rate and lead, durability, survival, endpoint alignment. |
| Additional validation | Human assessment, structural evidence, execution results where supported. |

Stable F1, survival, and durability all concern persistence, but use different conditioning populations. Whole-file overlap, token overlap, and edit distance may largely reflect shared scaffold.

Assess redundancy through definitions, error cases, and paired model differences. Correlation alone is insufficient: two correlated metrics can expose different important failures, while low correlation can arise from noise or incompatible denominators.

Do not force independence by residualizing scores or constructing opaque transformations. Several favorable correlated metrics are not several independent confirmations.

Composite scores require explicit value judgments. Without defensible trade-offs among missed edits, disruptive changes, latency, and work reduction, a compact scorecard is easier to interpret.

## 10. Experimental design and leakage control

### Partition according to the intended generalization claim

Generalization to new developers, projects, or future sessions requires different partitions.

At minimum, investigate shared observations, overlapping histories, repeated edit identifiers, duplicated contexts, and closely related source artifacts. A completion-group identifier may not capture all overlap.

Create partitions before deriving overlapping evaluation windows. Keep related segments together where necessary.

A temporal split alone does not guarantee project or developer independence. A developer split does not guarantee that shared code templates are absent.

### Keep future information outside predictor inputs

Future observations can support retrospective cleaning, segmentation, reference construction, and evaluation strata. They must not enter prediction contexts or deployable routing decisions.

If future evidence determines anchor eligibility, the analysis estimates performance on a retrospectively selected population. Disclose that selection.

Fit learned preprocessing, clustering, thresholds, and routing rules using the permitted development partitions.

### Compare on common opportunities

Use shared anchors and references for paired model comparisons.

For context-length studies, anchors with enough history for the largest N provide a common population. Broader coverage under shorter histories can be reported separately.

Hold relevant factors fixed or explain their differences: model checkpoint, training data, token exposure, optimization budget, prompt, decoding, output limits, candidate selection, and acceptance policy.

Longer context can change information, truncation, training throughput, and inference cost simultaneously. These effects need separate interpretation.

### Separate evaluation uncertainty from training variability

A confidence interval across held-out trajectories describes evaluation-sample uncertainty for the trained systems. It does not capture variation from retraining.

When feasible, repeat training across seeds. When only one training run exists, limit conclusions accordingly.

Select checkpoints and tune experimental choices on development data. Repeatedly adapting to test results turns the test set into another development set.

## 11. Ablations and sensitivity analyses

Distinguish **model ablations**, which change the predictor, from **measurement sensitivity analyses**, which change how predictions are evaluated.

| Analysis | Question | Main controls and cautions |
|---|---|---|
| Current state versus historical context | Does history add predictive information? | Shared anchors, controlled context budgets, explicit truncation. |
| More snapshots or wider context | Which additional information helps? | Separate snapshot count, history span, visible region, and token budget. |
| Full snapshots versus diffs | Does representation improve use of the same evidence? | Preserve comparable information and account for token efficiency. |
| Standard versus edit-weighted training | Does emphasizing edited regions improve edit prediction? | Same data and evaluation; monitor intervention and over-editing. |
| Base versus fine-tuned model | What does task adaptation contribute? | Compatible prompts, decoding, output contracts, and checkpoint selection. |
| Alternative generation procedures | How do candidate quality and cost change? | Control candidate count, selection access, and resource budgets. |
| Abstention or gating | Can a policy reduce harmful interventions? | Include missed opportunities and compare with no-change. |
| Cleaning and normalization | Are conclusions sensitive to data construction? | Separate shared-population measurement changes from population changes. |
| Segmentation alternatives | Do boundary decisions alter conclusions? | Examine retained context, follow-up, censoring, and excluded behaviors. |
| Alternative clocks | Does a finding depend on recording density? | Compare snapshot, elapsed-time, and edit-work interpretations. |
| Matching and representation rules | Does credit depend on tolerances or equivalence choices? | Include repeated text, shifts, formatting, and operation-specific cases. |
| Horizon and persistence requirements | Does a gain concern immediate, eventual, or durable agreement? | Keep predictions fixed and distinguish changing support. |
| Weighting and influence | Is an aggregate driven by a few histories or large edits? | Compare appropriate population weights and influence diagnostics. |

A small set of arms identifies only the contrasts it contains. For example, separate experiments changing loss weighting and context length do not identify their interaction unless the combined condition is also evaluated.

Useful baselines and controls include no-change, a compatible repeat-last-edit rule, and carefully designed history perturbations. Shuffling history can create unrealistic inputs, so a performance decline alone does not establish how history is used.

Target-aware oracle selection can bound a restricted policy family. It must remain labeled as diagnostic and cannot be compared as a deployable method.

When cleaning changes the evaluation population, report both shared-support comparisons and coverage changes. A higher score after excluding difficult histories does not by itself demonstrate better measurement.

Known corrupt references should not become an alternative ground truth merely to enable a raw-versus-clean comparison.

## 12. Practical implementation properties

A useful metric should justify its computational, maintenance, and data requirements.

| Property | Practical guideline |
|---|---|
| Algorithmic simplicity | Prefer a transparent definition that handles the relevant failure modes. |
| Efficient common implementation | Consider ordinary cases and difficult long, repetitive files. |
| Available libraries | Reuse established primitives while validating their semantics and defaults. |
| Interpretability | Explain a score using concrete predictions, references, and counts. |
| Modest data requirements | Match claims to available text, metadata, execution context, and annotations. |
| Reproducibility | Version comparison rules, dependencies, parsers, and tie-breaking. |
| Auditability | Retain source mappings and intermediate evidence needed to explain credit. |
| Extensibility | Add structural or semantic evidence without silently changing existing measures. |

### Available building blocks

| Need | Candidate tools | Important limitation |
|---|---|---|
| Readable sequence differences | Python `difflib`. | Heuristic alignment and junk handling influence results; its human-readable diffs need not be minimal. |
| Exact sequence-distance primitives | RapidFuzz Levenshtein and LCS implementations. | Units, costs, and normalization still need explicit selection. |
| Global edit assignment | SciPy `linear_sum_assignment`. | Compatibility rules, unmatched edits, and edge credit remain evaluator responsibilities. |
| Syntax-aware representations | Tree-sitter and language-specific parsers. | Parsing does not establish semantic equivalence or correctness. |
| Dependence-aware resampling | Cluster-preserving resampling; `arch` for suitable time-series bootstrap designs. | The resampling unit and assumptions must fit the data. |
| Survival estimation | `lifelines`. | Event definitions, censoring assumptions, and dependence remain research decisions. |

These capabilities are documented by their maintainers. They supply implementation primitives, not a ready-made NEP evaluation protocol.

A heuristic sequence matcher should not substitute silently for exact LCS. Likewise, a parser that produces a tree containing error nodes does not establish syntactic validity.

### Efficiency

Reuse immutable snapshots, hashes, extracted edits, and alignments across models. Avoid repeatedly processing unchanged code.

Bounded future windows can avoid unnecessary all-pairs comparisons. Precompute model-independent reference properties where possible. Retain original observation mappings when deduplicating computation.

Exact sequence algorithms can become expensive on long inputs despite optimized implementations. Benchmark runtime and memory on representative and difficult cases.

Do not silently truncate evaluation evidence to meet a resource limit. Mark affected measurements unsupported and report their coverage.

### Prediction contracts and parsing

Separate prediction requests, raw responses, parsed predictions, applied states, metrics, and analysis.

The output contract must handle empty files, embedded fences, trailing newlines, truncation, and malformed patches. Preserve raw responses so parser behavior can be audited.

A rule inheriting final-newline status from the anchor restricts what the model can express. Final-newline-only reference changes can remain misses under raw exact match; that limitation needs explicit treatment.

Parser repairs must use a fixed policy without reference access. Improved parsing can increase valid-output coverage without improving edit accuracy.

Cache identity should include the relevant data, prediction, preprocessing, parser, and metric versions. Cached outputs should not be counted as fresh inference latency.

## 13. Aggregation and statistical inference

### Preserve the aggregation quantities

Retain per-example predicted units, reference units, matched credit, work costs, eligibility, and failure status.

Pooled F1 is a ratio of pooled quantities. It is generally different from the average of per-example F1 values. Pooled work reduction likewise differs from an average of per-example reductions.

Report weighting explicitly:

- Anchor weighting describes the selected prediction opportunities.
- Trajectory weighting gives histories equal influence.
- Developer weighting describes an average across developers.
- Edit- or work-weighting emphasizes larger amounts of change.

Segmentation must not silently increase a source history’s influence.

### Use paired, dependence-aware comparisons

Evaluate systems on shared opportunities, then estimate uncertainty for their difference.

Resample a plausible independent source unit while preserving related observations and both models’ predictions together. This may require developers, projects, overlap groups, or another structure beyond individual trajectories.

Recompute nonlinear pooled metrics in each resample. Do not bootstrap already averaged window scores when the target statistic is pooled F1.

Clustered-data methodology explains why ignoring within-group dependence can substantially overstate precision. Applying it to NEP still requires a defensible grouping structure and enough independent groups.

Block bootstrap methods may suit some long within-sequence analyses. Their availability does not make them appropriate for every collection of short, irregular episodes.

### Examine heterogeneity and influence

Useful conditional views include language, edit magnitude, operation, file size, observation density, available context, and independently defined behavioral patterns.

Report subgroup support and uncertainty. Overlapping tags do not form mutually exclusive strata.

The source model behind an original completion is provenance, distinct from the NEP predictor being evaluated. Performance differences across source groups can reflect user mix and task difficulty.

Inspect whether a few developers, trajectories, or unusually large edits dominate paired gains. Such checks qualify an aggregate without automatically authorizing exclusions.

Prespecify a limited primary analysis. Treat broad horizon sweeps, many strata, and alternative definitions as exploratory unless the inferential procedure accounts for their selection.

## 14. Validation, reporting, and reusable evidence

### Validate definitions with meaningful cases

Evaluator checks should protect its scientific interpretation.

Important cases include:

- Perfect edits, correct abstentions, and missed edits.
- Correct content at the wrong location or with the wrong operation.
- Insertions at file boundaries, deletions, replacements, and empty files.
- Repeated text, shifted locations, partial retention, loss, and restoration.
- Insufficient follow-up, missing observations, and uncertain alignment.
- Invalid, duplicate, missing, or truncated model outputs.
- Greedy matching that differs from globally optimal matching.
- No-change work reduction and harmful unnecessary edits.
- Leakage through contexts, metadata, or partition overlap.

Property checks can complement examples. Survival should not increase after its first-failure event. A maximum-based future-window score should not decrease as the window expands when predictions and eligibility are fixed. An implementation claiming duplicate-capture invariance should satisfy that claim under controlled duplication.

### Keep reports reproducible

Use linked tabular outputs for deterministic scores, counts, eligibility, statuses, behavioral labels, and configuration identity. CSV is suitable for scalar measurements; full code, diffs, and lengthy evidence can remain referenced artifacts.

Human-readable reports should derive from those records. Preserve drill-down from aggregate results to examples and source observations.

At minimum, report:

| Reporting element | Required interpretation |
|---|---|
| Population | Source data, partitions, selection rules, and excluded coverage. |
| Prediction condition | Context, model, prompt, decoding, budgets, and output contract. |
| Metric definition | Units, references, matching rules, clocks, thresholds, and direction. |
| Support | Requested opportunities, valid outputs, eligible follow-up, and unsupported cases. |
| Aggregation | Weights, pooling rules, and underlying counts or costs. |
| Uncertainty | Pairing, resampling unit, independent-group support, and seed variability. |
| Sensitivity | Prespecified contrasts and exploratory alternatives. |
| Evidence limits | Which claims concern text agreement, persistence, correctness, or utility. |

Use independently reviewed ordinary cases alongside targeted stress cases. Representative samples help estimate prevalence; stress cases expose failure modes.

LLM judgments need explicit rubrics, evidence, uncertainty, and human checks. They should not be treated as an independent gold standard simply because they produce consistent explanations.

## 15. Concise research grounding

The literature supplies precedents and general methodology. The proposed NEP temporal measures and their implementation choices still require project-specific validation.

| Source | Relevant contribution | Transfer limit |
|---|---|---|
| Lu et al., *Next Edit Prediction* | Separates exact, partial, location, and model-judged evaluation of predicted edits. | Its reference construction and matching rules do not directly resolve real-trajectory timing or persistence. |
| DECODE author documentation | Describes captured developer-edit data and field roles. | Documentation does not independently verify every assembled history or endpoint. |
| Wei, Durrett, and Dillig, *Coeditor* | Studies context-dependent, multi-round editing and several editing-cost proxies. | Commit-derived simulations do not supply observed responses to arbitrary NEP predictions. |
| Cameron and Miller, *A Practitioner’s Guide to Cluster-Robust Inference* | Explains uncertainty under within-group dependence and the importance of independent-group support. | Regression-focused results are not a direct validation of a particular NEP bootstrap. |
| Maintainer documentation for sequence, assignment, parsing, bootstrap, and survival tools | Establishes available computational primitives and their behavior. | Library availability does not establish construct validity or appropriate assumptions. |

Sources: [Next Edit Prediction](https://arxiv.org/html/2508.10074v2), [DECODE documentation](https://huggingface.co/datasets/jtliang/decode), [Coeditor](https://arxiv.org/html/2305.18584v2), and [Cameron and Miller](https://cameron.econ.ucdavis.edu/research/Cameron_Miller_JHR_2015_February.pdf). The distinctions and transfer limits above are methodological recommendations for this project.

## 16. Questions to carry into further work

- Which central claim should determine the primary outcome?
- Which clocks make anticipation and persistence interpretable for the intended use?
- What alignment evidence supports retention across each claimed edit operation?
- How much apparent performance comes from unchanged code, repeated captures, or repeated credit for one effect?
- Which conclusions survive reasonable changes in normalization, matching, weighting, and follow-up?
- Which independent source units support the generalization and uncertainty claims?
- Which additional measurements change a scientific conclusion enough to justify their cost?
- What human or executable evidence would connect offline improvements to developer usefulness?

## References

[^nep]: Lu, R., Huo, Y., Zhang, M., Li, Y., and Lyu, M. R. (2025). *Next Edit Prediction: Learning to Predict Code Edits from Context and Interaction History*. [Paper](https://arxiv.org/html/2508.10074v2).

[^decode]: Liang, J. T. DECODE dataset card. [Author-maintained documentation](https://huggingface.co/datasets/jtliang/decode). Consulted 2026-12-03.

[^coeditor]: Wei, J., Durrett, G., and Dillig, I. (2024). *Coeditor*. [Paper](https://arxiv.org/html/2305.18584v2); see the multi-round editing evaluation and editing-cost definitions.

[^cluster-inference]: Cameron, A. C., and Miller, D. L. (2015). *A Practitioner’s Guide to Cluster-Robust Inference*. [Author-hosted paper](https://cameron.econ.ucdavis.edu/research/Cameron_Miller_JHR_2015_February.pdf).

[^difflib]: Python. *difflib — Helpers for computing deltas*. [Official documentation](https://docs.python.org/3/library/difflib.html). Consulted 2026-12-03.

[^rapidfuzz-levenshtein]: RapidFuzz. *Levenshtein*. [Official documentation](https://rapidfuzz.github.io/RapidFuzz/Usage/distance/Levenshtein.html). Consulted 2026-12-03.

[^rapidfuzz-lcs]: RapidFuzz. *Longest Common Subsequence*. [Official documentation](https://rapidfuzz.github.io/RapidFuzz/Usage/distance/LCSseq.html). Consulted 2026-12-03.

[^scipy-assignment]: SciPy. *linear_sum_assignment*. [Official documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html). Consulted 2026-12-03.

[^tree-sitter]: Tree-sitter. *Introduction*. [Official documentation](https://tree-sitter.github.io/tree-sitter/). Consulted 2026-12-03.

[^arch]: arch. *Time-series Bootstraps*. [Official documentation](https://bashtage.github.io/arch/bootstrap/timeseries-bootstraps.html). Consulted 2026-12-03.

[^lifelines]: lifelines. *Estimating univariate models*. [Official documentation](https://lifelines.readthedocs.io/en/latest/Survival%20analysis%20with%20lifelines.html). Consulted 2026-12-03.


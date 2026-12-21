# Data engineering for next-edit prediction

## 1. Purpose and scope

This guide supports the development and justification of data engineering methods for a next-edit prediction (NEP) project. The project uses recorded coding trajectories: sequences of code snapshots captured while developers work.

The main research question is:

> How often do correctly anticipated edits persist across later observations, and does measuring persistence change how models compare?

The contribution is an evaluation of predictions over time. Immediate matching and later persistence measure different properties. A model may predict the next observed edit accurately while anticipating changes that are soon removed. Another model may make fewer immediate matches but anticipate more durable changes.

The data pipeline should make those comparisons interpretable. It does not need to reconstruct every developer intention. It needs enough evidence to identify relevant observations, follow edit effects, and describe what remains uncertain.

This guide gives principles, examples, recommended methods, and evidence requirements. It does not report empirical findings or prescribe a universal accuracy threshold. Proposed methods must be evaluated on the project's data before adoption.

## 2. General philosophy

### Work backward from the research question

Start by defining what the analysis should estimate. Identify the data properties required to estimate it. Select preprocessing and modeling methods to address specific threats to that measurement.

For example, mixing observations from different files can make an edit appear to disappear. This creates a reason to investigate artifact continuity. Uncertainty about the developer's precise local objective may have no effect on whether the same edit remains observable.

Every substantial transformation should have a stated purpose. Reducing file count, producing uniform segments, lowering variance, or increasing model scores is insufficient on its own.

### Separate the question from the hoped-for result

The hypothesis that persistence changes model rankings is worth testing. It must remain a hypothesis.

Do not select cleaning rules, boundary thresholds, horizons, or exclusions because they produce a ranking reversal. Choose them using their measurement meaning and development-set evidence, then freeze the primary protocol before the final comparison.

An unchanged ranking can still be informative. A ranking that changes only under particular assumptions should be reported with those assumptions.

### Define observable targets carefully

Developer intent is a latent construct: it is not directly observed in code snapshots. Intent can also be overlapping, evolving, and meaningful at several levels.

Some annotation disagreements can be reduced by improving instructions, providing enough context, or fixing boundary indexing. Other disagreements may remain because several interpretations fit the evidence. More powerful models or forced human consensus do not necessarily resolve that ambiguity.

An operational definition states exactly how the project will make a measurement from available evidence. For example:

> An edit persists through a specified horizon if its tracked textual effect remains in the corresponding artifact at every required observed state.

This definition still needs an implementation, matching rules, and validation. It is more directly testable than a claim to recover the developer's true intention.

### Preserve meaningful behavior

Exploration, rollback, repair, temporary syntax errors, refactoring, and abandoned alternatives can be central to persistence analysis. They should not be removed simply because they make trajectories irregular.

Clean data means that the evidence supports the intended comparison. It does not mean that every state compiles, every edit is useful, or development moves smoothly toward a correct final state.

### Keep uncertainty visible

Distinguish what is observed, what is inferred, and what is unknown. Missing evidence must not silently become a negative result or a successful persistence outcome.

Uncertainty can be handled through flags, abstention, restricted analyses, sensitivity analysis, or bounds. It does not always require resolving a disputed semantic label.

### Use the least complex adequate method

Complexity should address a demonstrated failure. A more elaborate classifier or segmentation algorithm is useful when it improves consequential decisions and justifies its additional cost.

Simple methods are easier to inspect, reproduce, and challenge. Simplicity alone does not establish validity, just as complexity alone does not establish quality.

### Match the claim to the evidence

Observed persistence is evidence about durability under a declared representation and observation process. It does not establish functional correctness, developer acceptance, or productivity.

Persistent code may be incorrect. Temporary edits may be useful intermediate work. Offline comparisons cannot establish what would have happened if a developer had accepted a model's prediction.

The project can motivate persistence as a useful evaluation dimension while keeping claims about real-world benefits appropriately qualified.

## 3. Core terms

| Term | Meaning in this project |
|---|---|
| Snapshot | A recorded code state with source identifiers, chronology, and other available metadata. |
| Transition | The change between consecutive recorded snapshots. It may combine several unobserved developer actions. |
| Candidate trajectory | An ordered collection assembled using dataset identifiers and metadata. Group membership alone does not prove a single file or objective. |
| Prediction anchor | The observation at which the predictor receives its input and makes a prediction. |
| Immediate match | Agreement with the next declared reference edit under the matching rule. This is different from functional correctness. |
| Artifact continuity | Evidence that observations concern the same file or another explicitly supported unit of edit tracking. |
| Intent phase | An interval interpreted as pursuing a local objective. Its boundary does not automatically end valid follow-up. |
| Persistence horizon | The amount of subsequent observation used to assess whether an edit effect remains. Its units must be stated. |
| Censoring | Follow-up ends before the outcome at the requested horizon can be established. |
| Estimand | The population quantity the analysis aims to estimate, including its units, eligibility, and weighting. |

## 4. Define the measurement contract before choosing methods

A measurement contract is a short specification of the comparison the data must support. It should be understandable without inspecting implementation code.

| Decision | What must be specified |
|---|---|
| Target population | Which source histories, languages, artifact types, and recording conditions the results describe. |
| Prediction opportunity | How anchors are selected and what historical information is available at each anchor. |
| Immediate reference | What counts as the next observation or edit, including how duplicate captures are handled. |
| Edit representation | Whether edits are additions, deletions, replacements, blocks, tokens, or another declared unit. |
| Matching | How content, location, operation, and partial matches determine credit. |
| Persistence | Whether the measure concerns uninterrupted observed survival, retained fraction, or presence at a later endpoint. |
| Horizon clock | Whether follow-up uses raw captures, distinct observed states, elapsed time, or cumulative edit work. |
| Eligibility and missingness | Which cases support the requested measurement and how unsupported outcomes are represented. |
| Aggregation | Whether influence is assigned per anchor, original trajectory, developer, edit, or unit of work. |
| Uncertainty | Which independent source units support inference and which alternative preprocessing decisions will be examined. |
| Scope of claims | Whether the analysis concerns textual retention, structural retention, inferred semantics, or another explicitly supported property. |

A useful initial scope is observed textual persistence in histories with defensible artifact continuity and supported edit alignment. Broader semantic or cross-file tracking can be added when evidence supports it.

Different clocks answer different questions. Five raw captures can represent repeated text in one history and substantial editing in another. Elapsed time includes inactivity. Edit work includes reversals and depends on observation granularity.

Keep the immediate prediction task separate from horizon experiments. Replacing the next raw capture with the next textually distinct state changes the target. If that alternative is used, name and report it explicitly. Compact storage can preserve the original logical observation sequence without changing the target.

Sparse recordings establish presence at observed states. They cannot establish that an edit remained continuously present between recordings.

Retrospective annotation may use later observations. Predictor inputs must contain only information available at the anchor. If future observations determine which anchors qualify, the evaluation describes that retrospectively selected population; disclose that selection.

## 5. What sufficiently good data looks like

| Requirement | Engineering implication |
|---|---|
| Defensible chronology | Validate ordering, record ties and missing intervals, and avoid inventing an order without evidence. |
| Compatible artifact identity | Use available identity evidence and distinguish confirmed continuity from inference or uncertainty. |
| Trackable effects | Follow corresponding edit occurrences and locations rather than searching globally for matching strings. |
| Preserved behavior | Retain reversals, repairs, temporary code, and non-adjacent returns. |
| Explicit observation units | Retain the relation between raw captures and any compact or resampled representation. |
| Understood follow-up | Separate observed loss from recording cutoff, missing observations, and loss of artifact observability. |
| Comparable evaluation | Apply declared rules to shared prediction opportunities and retain model failures in the appropriate accounting. |
| Known coverage | Describe what remains eligible and how exclusions vary across relevant properties and behaviors. |
| Traceability | Map every derived state, segment, reference, and score back to source observations. |

Applying identical preprocessing to all models is useful, but it does not eliminate bias. The same rule may affect models differently because they predict different kinds of edits.

For this project, a fair comparison means that score differences can be interpreted under declared prediction conditions, references, eligibility, and weights. Residual differences in exposure and coverage should remain visible.

## 6. Separate continuity decisions from intent descriptions

For persistence analysis, the central question is often:

> Can the relevant edit effect still be observed and tracked in subsequent states?

A new local objective does not necessarily prevent that measurement.

Suppose a prediction correctly adds validation to `parse_record()`. The developer then edits `render_table()` in the same file. Later snapshots still contain `parse_record()`, so they can provide evidence about whether the validation remains.

If the developer removes that validation from the same observable file, it is an observed loss under the textual definition. Calling the removal a new intention does not justify hiding it.

If the recording instead switches to another file, the absence of the validation in that file is uninformative about its survival. Follow-up may need to stop or become unknown until the original artifact is observed again.

Keep these decisions separate:

| Output | Purpose |
|---|---|
| Continuity assessment | Decide whether observations support tracking the relevant artifact or effect. |
| Behavioral description | Describe refactors, rollbacks, local objective shifts, formatting activity, and similar events. |
| Integrity or uncertainty flag | Record ambiguous identity, suspected truncation, ordering uncertainty, or missing evidence. |
| Evaluation action | Continue tracking, end follow-up, mark an outcome unsupported, or exclude a case under a stated rule. |

A behavioral label does not automatically authorize an evaluation action. In particular, a boundary defined as “new intent or different file region” should not automatically truncate persistence.

Two forms of `A → B → A` require different treatment:

- Within one artifact, the sequence can be a trial followed by a rollback. Preserve the temporary state and restoration.
- If A and B are different artifacts, preserve separate contiguous episodes. A link between the two A episodes can describe a return, but it must not invent uninterrupted observation across B.

Boundary indexing must be explicit. State whether a boundary marks the transition into a new episode or the first snapshot belonging to it. Derive segments from one consistent convention so transition labels and partitions cannot contradict each other.

## 7. Build a traceable deterministic foundation

Preserve immutable raw records. Store derived measurements, annotations, and decisions separately, joined by stable identifiers.

The exact storage schema can vary. It should preserve at least the following information:

| Record type | Information to retain |
|---|---|
| Observations | Source identifiers, timestamps, raw code, available artifact metadata, and source locators. |
| Transitions | Before/after observation identifiers, measured changes, feature availability, and uncertainty flags. |
| Annotations | Label, scope, evidence, alternatives, annotation source, model or reviewer identity, and configuration version. |
| Segments and links | Boundary convention, membership, decision reasons, and links between non-adjacent episodes. |
| Evaluation manifest | Anchor, input context, immediate reference, future observations, horizon eligibility, and missingness reasons. |
| Transformations and runs | Original-to-derived mappings, transformation reasons, dataset versions, code/configuration identity, and cached-output provenance. |

Useful inexpensive features include absolute and relative edit magnitude, aligned edit locality, changed-symbol overlap, time gaps, exact or partial restoration, and patterns across neighboring transitions.

Define units and denominators. A small relative change in a large file can still be a substantial edit. Line churn can overstate a one-character change. Time gaps can reflect inactivity rather than an objective shift.

Use explicit missingness indicators. A failed parse does not mean that structural change is zero. A missing timestamp does not mean a zero-length gap.

Apply transformations conservatively:

- Consecutive identical captures can be stored compactly if multiplicity, timing, and source membership remain recoverable.
- An identical state after an intervening change is a return, not a duplicate to erase.
- Formatting equivalence needs language-aware justification. Indentation and whitespace inside strings can affect behavior.
- Suspected truncation should remain flagged until evidence distinguishes it from deliberate deletion.
- Supplied outcomes and final snapshots require validation of their meaning. Neither is automatically the correct or accepted endpoint.
- Removing a doubtful observation does not establish that the states on either side were directly consecutive.

## 8. Use LLM labels as weak supervision

An LLM can provide a useful operational reference where deterministic evidence is insufficient. Training a cheaper classifier on those labels is reasonable when the same decision must be applied across a large corpus.

The justification is that the pipeline applies a documented rubric at manageable cost. Agreement with the teacher is evidence of fidelity to that reference. It is not direct evidence of accuracy about private developer intent.

Before labeling at scale:

1. Define the decision and its downstream use.
2. Give the annotator enough context for that decision.
3. Require source evidence and allow uncertainty.
4. Check ordinary examples, proposed cuts, and sampled non-cuts.
5. Investigate whether disagreements affect edit tracking or follow-up.

Local diffs can make annotation efficient, but a local window may omit evidence needed to distinguish a refactor, file switch, or return. Expand context for ambiguous cases. Do not claim whole-trajectory interpretation when only part of the trajectory was examined.

Separate uncertainty from event categories. “Unknown continuity” is different from “refactor.” Retain both when relevant.

Teacher confidence is not automatically a calibrated probability. Repeated prompts or several LLMs can share the same bias. Agreement can demonstrate reproducibility without establishing validity. Do not convert confidence into training weights without explaining and checking that choice.

A small team audit is feasible without hiring professional annotators. It can assess rubric adherence, identify clearly unsupported decisions, and preserve disputed cases as unresolved. Forced consensus is unnecessary.

Use both representative and targeted review:

- Representative sampling helps describe how often problems occur in a defined population.
- Targeted cases expose failure modes such as refactors, related-file switches, temporary syntax errors, rollbacks, and long gaps.

Targeted cases do not estimate population error rates. A small pilot can identify important problems without supporting a precise claim that the annotator is accurate across the whole dataset.

Do not train only on easy, high-confidence examples and assume equal performance elsewhere. Record which parts of the population lack reliable supervision.

## 9. Choose model complexity through diagnosed needs

Start with a transparent baseline. Assess whether a learned model adds useful information.

| Method | Appropriate starting role | Evidence needed to increase complexity |
|---|---|---|
| Deterministic rules | Resolve decisions supported directly by metadata or simple evidence. | Repeated consequential failures that combining features could address. |
| Regularized logistic regression | Combine inexpensive features into a boundary or continuity score. | Systematic failures that persist after checking definitions, context, and feature sufficiency. |
| A small tree model | Test a specific nonlinear relationship or interaction. | Held-out improvement on relevant decisions that justifies added complexity. |
| Sequence constraints or dynamic programming | Address inconsistent local decisions through a declared sequence objective. | Evidence that the objective improves useful segmentation without concealing important follow-up. |

Binary logistic regression is suitable for a boundary/no-boundary decision. An uncertainty band can support abstention. Multinomial logistic regression is suitable for several mutually exclusive operational classes. Overlapping behavioral descriptions usually belong in separate tags.

Log transformations, a small number of justified interactions, or neighboring-transition features may improve a simple model. Fit learned scaling and other feature transformations on training data.

Check feature sufficiency before changing model families. A teacher that reads complete code may distinguish cases that a student seeing only time gaps and churn cannot distinguish. More classifier complexity does not supply missing evidence.

Logistic regression coefficients can help explain a score, but correlated features complicate interpretation. They should not be described as causal effects or proof of semantic validity.

Dynamic programming can find an optimum for its specified objective. That does not establish that the objective recovers developer intent. A minimum segment length chosen only to create longer evaluation horizons can also merge genuinely incompatible observations.

There is no requirement to try every model family. A more complex model earns its place by correcting consequential failures, generalizing to held-out histories, preserving understood coverage, and justifying its cost.

## 10. Validate at three levels

### Mechanical and structural validity

Use known cases and property checks to test what the pipeline claims to preserve.

| Case | Expected behavior |
|---|---|
| Same-artifact trial followed by rollback | Preserve the temporary effect and its later loss. |
| Loss followed by restoration | Uninterrupted survival ends at first loss; later restoration is recorded separately. |
| Duplicate capture inserted | Respect the declared clock. A raw-capture metric may change; a claimed duplicate-invariant measure should not. |
| Unrelated lines inserted earlier | Alignment should track corresponding edits despite shifted line numbers. |
| Identical text in two locations | Matching should distinguish occurrences and avoid duplicate credit. |
| Addition, deletion, or replacement | Track the operation's relevant effects, including the continued absence of a deleted occurrence. |
| Move to another function in the same observable file | Continue tracking effects that remain observable. |
| Confirmed switch to another artifact | Do not interpret absence from the new artifact as deletion from the original one. |
| Observation cutoff or insufficient future | Record unsupported follow-up instead of assigning success or failure by default. |
| Incomplete code or parse failure | Preserve the observation and mark unavailable measurements appropriately. |

These checks validate mechanics and stated invariances. They cannot certify every semantic judgment.

Restrict the analysis to edit operations that the implementation can support. For example, addition-only tracking may be a defensible first analysis, but it must report that scope and excluded coverage.

### Agreement with an operational reference

Evaluate classifiers on held-out complete histories, respecting overlaps and other source relationships.

Useful measurements include boundary precision and recall, per-class results, macro-F1, localization errors, and abstention coverage. Overall accuracy can be misleading when most transitions are continuations.

If approximate boundary matching is used, specify its tolerance and use one-to-one matching. Several nearby predictions should not all receive credit for one reference boundary. Examine whether a seemingly small location error changes usable follow-up.

Describe these scores as agreement with the stated reference. Student-teacher agreement, reviewer agreement, and accuracy on objectively established cases are different evidence.

Review some agreements as well as disagreements. Teacher and student can agree on the same mistake.

### Consequences for the research result

Check how decisions affect persistence estimates, model contrasts, usable coverage, and represented behaviors.

A missed artifact switch can create a false disappearance. An unnecessary cut can hide a real disappearance. Their costs depend on the evaluator. A universal preference for either boundary precision or boundary recall is insufficient.

Inspect whether errors concentrate on particular languages, edit sizes, refactors, or models' predicted edit types. A small overall disagreement rate can still be consequential if it concentrates on observations that drive the comparison.

## 11. Keep conditional retention and durable prediction distinct

The research question contains two useful measurements:

- Persistence conditional on an immediate match asks what happens to edits the model correctly anticipated.
- Durable prediction performance asks how often the model supplies successful durable predictions across the declared opportunities, with appropriate accounting for misses and unnecessary edits.

Conditional retention alone can favor a model that makes very few easy matches.

For illustration, suppose each of 100 shared anchors contains one binary edit opportunity, all outcomes have sufficient follow-up, and there is no partial credit:

| Model | Immediate matches | Matches that persist | Retention among immediate matches | Durable matches per opportunity |
|---|---:|---:|---:|---:|
| A | 80 | 40 | 50% | 40% |
| B | 60 | 48 | 80% | 48% |

Model A leads on immediate matching. Model B produces more durable matches in this example. These are illustrative counts, not project findings.

For multi-edit predictions, define the corresponding precision, recall, F1, or other score explicitly. Filtering the reference to stable edits should not silently remove unsupported predictions from the precision denominator.

Keep predictions fixed when varying follow-up. Giving a model later context and generating again creates a different prediction condition.

## 12. Account for recording frequency when constructing data

Saved snapshots are observations, not equal units of developer work. The recording process affects how data engineering constructs targets, selects prediction opportunities, and defines future windows.

These are three separate construction decisions:

| Component | Data engineering concern | Required decision |
|---|---|---|
| Prediction target | The next capture may contain a tiny change or several combined edits. | Define which observed state becomes the target and retain the amount of change and elapsed time from the anchor. |
| Prediction anchors | Densely recorded stretches produce more examples and can gain more influence. | Define anchor selection and weighting explicitly. |
| Future window | A fixed number of captures represents different amounts of time and editing across histories. | Define the window clock and record the actual exposure available. |

### Construction rules

1. **Preserve raw observations and their provenance.** Retain source identifiers, timestamps, ordering, and raw code. Every derived example must map back to its original observations.

2. **Make target selection explicit.** “Next raw capture,” “next distinct state,” and “next observed state after a declared interval” are different target-construction policies. Do not switch between them silently during deduplication or resampling.

3. **Use observed states.** If targets or windows are selected using time or edit-work thresholds, apply a fixed selection rule and record the actual interval achieved. Recorded states may overshoot a threshold. Do not invent intermediate code to obtain uniform intervals.

4. **Define anchor sampling and weights separately.** Record why each anchor was selected and how much influence it receives. Equal weighting across trajectories does not remove overrepresentation of dense stretches within a trajectory. Splitting one trajectory into more segments must not silently increase its total influence.

5. **Keep raw and normalized clocks traceable.** For each constructed window, retain the relevant raw observation count, retained-state count, elapsed time, and declared edit-work measure. These quantities are not interchangeable. Time includes pauses, and observed edit work depends on capture granularity.

6. **Preserve reversals and missingness.** Consecutive duplicate captures may be stored compactly while retaining multiplicity and timing. Preserve `A → B → A` as a change followed by restoration. Removing observations can hide temporary changes; it must not imply that retained states were directly consecutive.

7. **Separate descriptive boundaries from window eligibility.** Store intent cuts and session identifiers as attributes. They should not automatically truncate future windows. Record separately when artifact identity, edit alignment, or available observations no longer support the requested follow-up.

### Information each constructed example should retain

Retain the anchor and context identifiers, target identifier, target-selection policy, observed target-change magnitude, window-selection policy, actual future exposure, source-group membership, applicable weight, and eligibility or uncertainty reasons.

Version the construction rules so that examples can be reproduced.

### Validate the constructed data

Check target-size distributions, anchor counts and weights by source, available follow-up, and coverage before and after each transformation. Investigate whether construction choices disproportionately remove particular languages, edit sizes, reversals, or other behaviors.

Uniform-looking examples are not the objective. Each construction rule should address a stated comparability problem, preserve relevant behavior, and make any remaining differences visible.

## 13. Carry uncertainty into the analysis

### Use bounds when outcomes remain unknown

Some uncertainty can be handled without deciding every disputed label.

For a binary persistence outcome at a fixed horizon, let:

- N be the number of immediately matched edits in the declared analysis.
- K be the number known to persist under the operational definition.
- F be the number known to disappear.
- U be the number with unresolved outcomes.

Here, N = K + F + U. If N is positive and the resolved outcomes are reliable, the persistence proportion lies between K/N and (K + U)/N. With no immediate matches, this conditional proportion is undefined and its support should be reported as zero.

For example, 70 known survivors, 20 known losses, and 10 unresolved outcomes give bounds of 70% to 80%.

These are ambiguity bounds. They do not include sampling uncertainty or correct errors in supposedly resolved outcomes. They apply to the declared binary quantity and fixed denominator. Nonlinear metrics such as pooled F1 require their own justified calculation.

### Examine reasonable preprocessing alternatives

Choose a small set of plausible alternatives on development data. Examples include:

- Alternative placements of genuinely ambiguous boundaries.
- Different justified evidence requirements for artifact continuity.
- Explicitly different observation clocks or duplicate-capture policies.
- Alternative supported matching rules for difficult edit alignment.

Keep known integrity failures out of otherwise plausible variants. An obviously unrelated file sequence is useful as a stress case, not as an equally valid measurement policy.

Where possible, hold anchors, predictor inputs, saved predictions, and the analysis population fixed. This isolates the measurement effect. If a policy changes eligibility, also report coverage and results on common support: the examples eligible under all compared policies.

Common-support analysis does not recover excluded populations. Policy-specific results still describe different populations, and their composition must be explained.

Do not sample uncertain boundaries as independent coin flips without evidence for that uncertainty model. Target systematic alternatives such as refactors being mistaken for file switches.

### Separate sampling uncertainty from methodological uncertainty

Sampling uncertainty concerns the source histories observed. Methodological uncertainty concerns reasonable choices in preprocessing and measurement.

For model comparisons, preserve pairing: both models' results for a related source unit should stay together during resampling. Preserve dependence among overlapping windows, repeated observations, and linked trajectories.

Choose a defensible resampling unit, such as independent developers or overlap groups. Counting additional segments does not create additional independent sources. Few independent groups limit what uncertainty estimates can establish.

Report sampling intervals within a declared pipeline and sensitivity across plausible pipelines separately. Do not pool pipeline variants as though they were independent observations.

Context departures and recording cutoffs can be informative: they may relate to the behavior being measured. Do not assume standard censoring corrections remove this problem automatically. State the assumptions of any survival model or weighting correction.

## 14. Decide what performance is sufficient

There is no universal classifier threshold that makes this pipeline acceptable. An accuracy of 85%, a macro-F1 of 0.90, or strong teacher agreement cannot establish adequacy without considering failure types and downstream effects.

Before the final comparison, define:

1. The integrity conditions that must hold.
2. The measurement scope the implementation supports.
3. The coverage needed to support the intended population claim.
4. The consequential errors the audit must investigate.
5. The amount of methodological sensitivity compatible with the claim.

For example, if reasonable boundary choices move the model contrast by two percentage points, a half-percentage-point ranking difference cannot be presented as resolved. These numbers illustrate the logic; they are not recommended universal thresholds.

Stability across variants is useful evidence but cannot rule out a shared faulty assumption. Consider it alongside source audits and mechanical validation.

A method is sufficient to proceed when the evidence supports its stated scope, important limitations are visible, and remaining uncertainty is compatible with the strength of the conclusion.

If uncertainty remains consequential, narrow the supported population, report bounds, revise the claim, or improve the specific failing component. Do not add complexity solely to avoid acknowledging a limitation.

Stop expanding the model search once a method meets the declared requirements and further complexity lacks a clear, tested purpose.

## 15. Record the justification for consequential decisions

A short decision record makes a method easier to defend and reproduce. Use it for material transformations, exclusions, boundary rules, and model choices.

| Item | What the record should explain |
|---|---|
| Measurement threat | The concrete problem and how it could distort the research answer. |
| Proposed method | The transformation, rule, or learned decision being considered. |
| Evidence and assumptions | What supports the method and what remains inferred. |
| Alternatives | At least one reasonable alternative, where one exists. |
| Validation | Known-case checks, representative audits, reference agreement, and downstream sensitivity as relevant. |
| Coverage | Which observations or behaviors are retained, excluded, or unresolved. |
| Failure modes | Known counterexamples and how they are handled. |
| Decision | Adopt, revise, reject, or retain as unresolved, with a stated reason. |
| Reproducibility | Data, code, configuration, prompt, and annotation versions needed to reconstruct the decision. |

For example, a defensible duplicate-capture decision would state which captures are redundant for which analysis, retain timing and multiplicity, preserve non-adjacent returns, and check the effect on the declared horizon clock. “Duplicates are noise” would be too broad.

A defensible logistic-regression decision would show which operational judgment is predicted, why the features contain relevant evidence, what held-out failures remain, and whether those failures could explain the reported model difference. “Logistic regression is interpretable” would be incomplete.

## 16. Recommended execution order

1. Write the measurement contract and define the primary scope. Choose the quantity to estimate before choosing a classifier.
2. Identify overlapping histories and other dependencies. Establish training, development, and final evaluation partitions before tuning rules.
3. Build the deterministic foundation, raw-to-derived mappings, and evaluation manifest. Keep quality flags separate from behavioral labels.
4. Run a focused annotation and source-review pilot. Investigate cuts, non-cuts, ordinary cases, and consequential edge cases.
5. Determine whether a classifier is needed. If so, start with regularized logistic regression and explicit abstention.
6. Validate mechanics, reference agreement, coverage, and downstream effects. Add complexity only to address diagnosed failures.
7. Choose a limited primary analysis and a small set of justified sensitivity analyses using development evidence. Freeze the protocol.
8. Evaluate the saved model predictions on the final partition. Report immediate matching, conditional persistence, durable prediction performance, support, and paired uncertainty.
9. Release the configuration, manifests, decision records, and drill-down evidence allowed by the data's access conditions. State which findings are confirmatory and which remain exploratory.

If the final evaluation reveals a substantial method failure, document it. Revisions informed by final results require a fresh held-out evaluation or a clear statement that the revised findings are exploratory.

## 17. Questions the method should be able to answer

| Likely question | Evidence a defensible answer should contain |
|---|---|
| How can the analysis be valid without true intent labels? | A defined observable target, validated tracking mechanics, source evidence, and explicit treatment of ambiguity. |
| Why is this segmentation needed? | A specific measurement threat and evidence that the chosen boundaries address it without hiding relevant behavior. |
| Why use an LLM teacher? | A documented rubric, useful coverage, evidence-based audit, and a clear distinction between teacher fidelity and validity. |
| Why is logistic regression enough? | Adequate features, grouped held-out results, examined consequential failures, and an explanation of why more complexity is unnecessary. |
| Could cleaning create the result? | Prespecified rules, population and coverage accounting, common-support comparisons, and sensitivity to reasonable alternatives. |
| Could censoring hide reversals? | Rules that preserve observed losses, separate observability from intent changes, and describe unresolved follow-up. |
| Are the results statistically independent? | A dependency analysis, explicit weighting, and uncertainty estimation that respects related observations. |
| What if plausible rules change the ranking? | The range of results, the choices responsible, and a suitably qualified or restricted conclusion. |
| Does durability establish productivity? | A clear distinction between observed retention and benefits requiring functional or human evidence. |

A master's-level justification should make the reasoning inspectable: the question, assumptions, method, alternatives, validation, and limits should connect. The strength of the project comes from that chain of evidence and an honest account of uncertainty.


# Behavioral segmentation of coding trajectories

Research context and decision principles. Updated 2026-12-03.

## Purpose and scope

Our next-edit prediction (NEP) research evaluates predictions against subsequent development, including anticipation, location, and persistence. The observed future is useful only when its relationship to the prediction context is understood. Behavioral segmentation studies which observations belong to a coherent episode, where continuity changes, and which editing patterns should inform conditional evaluation.

This document consolidates the Trajectory Cleaning Research discussion and the principles in **llm-assisted-trajectory-analysis.md**, including general considerations for univariate and multivariate boundary evidence. It supplies concepts, literature, evidence requirements, and unresolved questions. Empirical findings belong in separately versioned analysis reports. It selects no implementation, algorithm, numerical threshold, or operational pipeline. The companion **trajectory_normalization.md** examines comparability and measurement in more detail; this document is independently usable.

## 1. Distinguish the analytical questions

| Question | Analytical object | What a result means |
|---|---|---|
| Temporal segmentation | One ordered trajectory or episode. | A partition into contiguous intervals, with an explicit boundary convention. |
| Context linking | Possibly non-adjacent intervals. | Evidence that work returns to a related file, concern, or objective. |
| Behavioral characterization | A transition, phase, episode, or trajectory. | Scoped labels or continuous summaries of how editing proceeds. |
| Clustering | A collection of observations or segments. | Groups similar under a declared representation and distance; temporal contiguity is not automatic. |
| Stratified evaluation | A defined evaluation population. | Conditional scores for interpretable subsets, with explicit weights and coverage. |

These questions are related but not interchangeable. A cluster assignment does not inherently locate a temporal boundary. A coherent segment can contain several behaviors. Strata can be defined without clustering, and continuous heterogeneity does not require discrete groups.

A snapshot is the recorded full file at an observation. A transition is the change between consecutive recorded snapshots, not necessarily one atomic edit. Dataset identifiers define candidate groups; they do not certify file identity or intent. An episode is a contiguous interval with sufficiently compatible coding context and objective. An intent phase is a narrower interpretation of local work.

For this project, a usable evaluation datapoint contains N ordered context snapshots ending at a prediction anchor and an observed future with adequate horizon and persistence support. N is configurable and may refer to raw or normalized states. Segmentation should preserve opportunities to form such datapoints, rather than maximizing the number of short, apparently homogeneous fragments.

## 2. The theoretical role of coherence

An observed coding trajectory reflects several latent and observed processes: developer goals, file navigation, exploration, repairs, AI interactions, recording frequency, and data extraction. Boundaries are therefore hypotheses about continuity at a particular level, not physical facts recoverable from a universally valid score.

Different notions of coherence can disagree:

- **File coherence:** observations concern the same file or identifiable artifact.
- **Context coherence:** work remains within a related concern, region, or dependency neighborhood.
- **Intent coherence:** changes support a compatible objective or line of investigation.
- **Behavioral coherence:** editing follows a similar statistical pattern, such as local additions or repeated reversals.

A developer can retain one objective while moving between functions, or change objectives within the same function. A large refactor can preserve intent while replacing much of the text. Different files can share nearly identical templates. File, syntax, topic, and task similarity cannot substitute for one another without validation.

Segmentation addresses a trade-off. Too few cuts can combine unrelated futures and invalidate comparisons. Too many cuts can remove important dependencies, truncate persistence evidence, discard valid prediction opportunities, and create selection toward easy fragments. A one-snapshot segment may identify a foreign observation correctly while remaining unusable for a particular horizon.

Behavioral uniformity is not always desirable. Exploration, correction, and rollback may be central to the NEP task. The scientific objective is to make the meaning of each evaluation unit defensible and describe relevant heterogeneity, rather than make every sequence look like monotonic completion of a known goal.

## 3. Evidence requirements for boundary claims

Possible relationships between change features and continuity should be treated as research hypotheses. Evidence must distinguish the boundary type being studied, the source of its annotation, and the population to which the claim is intended to apply.

| Question | General research direction |
|---|---|
| Do time gaps or change magnitudes indicate discontinuity? | Compare them with independently reviewed continuity judgments and investigate counterexamples such as pauses, bulk edits, and refactors. |
| Can one measure identify different boundary types? | Distinguish file changes, shifts in concern, and local intent changes before pooling their labels. |
| Can a detector recognize reversals? | Consider partial undo and near recurrence as well as exact restoration. |
| Does a phase form a useful evaluation unit? | Assess coherence alongside available context and future support; finer partitions are not automatically better. |
| Does a sample represent the intended population? | Examine eligibility filters, resource exclusions, annotation failures, and dependence among observations. |
| Do recommendations establish boundaries? | Distinguish a proposed intervention from a verified continuity judgment and from a measured error rate. |

Without reliable file identity, a file switch remains an inference that needs supporting evidence. A broad context-switch category should not silently become synonymous with a confirmed file change. Define label scope before comparing its associated feature distributions.

Reference alignment is a separate axis. Interpret identifiers, timestamps, and supplied references using dataset documentation, including DECODE's field definitions where applicable [S1]. Disagreement with a supplied reference or absence of a marker is not sufficient to establish a temporal boundary. Neither a field name nor the final observation proves a correct or accepted endpoint.

## 4. Boundary, event, and recurrence

A point event is different from a sustained change in the process. A bulk paste, formatting pass, or one-time refactor can create an extreme transition while the same line of work continues afterward. A context change can instead produce small immediate edits followed by a persistent change in the symbols, locations, or concerns being edited. Inspect the surrounding pattern, not only the size of one diff.

Examples clarify the distinction:

- A → B → A within one file can be a trial followed by a rollback. Splitting every reversal would erase the behavior being studied.
- Work in file A → an excursion to file B → return to file A can justify three contiguous episodes plus a relationship between the A episodes.
- A change in imports followed by work in a function may remain one coherent task.
- A near-total replacement may be a real rewrite, a file switch, or a truncated capture; magnitude alone cannot decide.

Recurrence links preserve relationships without inventing adjacency. Joining separated episodes into one continuous sequence creates an unobserved transition across the interruption unless a different task definition explicitly accounts for that gap.

Boundary indexing also matters. A transition into a new phase requires both a before-state and an after-state. A partition, an annotation, and a prediction context may use different endpoint conventions. Distinguish phase membership from any shared context snapshot supplied to a prediction. Coverage and overlap should be intentional and auditable rather than accidental consequences of inconsistent labels.

## 5. Representing large code histories efficiently

Large snapshots share much unchanged text. Comparing complete files can overemphasize their common scaffold and underrepresent changes in a small active region. Whole-file embeddings may group programming languages, frameworks, or application topics more strongly than editing behavior.

Compact representations can preserve different evidence:

| Representation | Useful information | Main limitation |
|---|---|---|
| Raw or conservative text differences | Exact additions, removals, literals, and intermediate syntax. | Formatting noise and moved code can inflate distance. |
| Token-level differences | Finer edit magnitude and lexical continuity. | Tokenization of broken code and identifier changes requires explicit interpretation. |
| Changed regions and symbols | Locality, repeated concerns, and overlap between edits. | Locations shift; the same symbols can appear in related but distinct files. |
| Structural changes | Moves, nested context, and syntactic edit relationships. | Parsing may fail; structural similarity is not semantic equivalence. |
| Temporal and process features | Gaps, work magnitude, reversals, recurrence, and capture density. | The recording process can drive the pattern. |
| Semantic descriptions or embeddings | Possible continuity through rewrites or changing vocabulary. | Cost, model uncertainty, topical confounding, and reproducibility limits. |

Falleri et al.'s source differencing work demonstrates why structural edit actions can add information beyond line changes [S2]. Transfer to incomplete IDE states still needs validation. Unsupported structural analysis should be marked unavailable rather than converted to zero change or a quality failure.

State features and transition features serve different purposes. Two similar-looking states can be reached through different behaviors, while different-looking files can exhibit the same editing process. Representations for boundary discovery need not be identical to representations for grouping episode behavior.

Efficiency considerations include avoiding repeated interpretation of unchanged code, retaining source pointers for compact summaries, and allowing detailed inspection of ambiguous cases. Local summaries must preserve enough context for whole-trajectory reconciliation and non-adjacent comparisons. Compactness is valuable only relative to the evidence it retains.

## 6. Univariate and multivariate boundary evidence

Boxplots can compare the marginal distribution of a feature such as elapsed time between observations across boundary categories. Their boxes summarize the middle of each distribution; whisker conventions must be stated. Non-overlapping boxes do not imply non-overlapping populations. Overlapping boxes do not rule out useful prediction.

A significance test asks whether a particular distributional difference is supported under its assumptions. It does not establish that the feature identifies boundaries accurately, that a selected threshold generalizes, or that the LLM categories are correct. Dependence among transitions, small numbers of parent histories, multiple comparisons, and category imbalance matter for inference.

For joint evidence from `gap_s` and `normalized_churn`, a two-dimensional scatterplot places each transition at its paired measurements and distinguishes boundary types by label, color, or shape. A logarithmic time axis can reveal differences across orders of magnitude; treatment of zero, tied, missing, or invalid gaps must be declared.

Distinct regions or a separating frontier would suggest useful joint information, even when either marginal distribution overlaps. An apparent frontier might also reflect file size, a single unusual trajectory, or differences in annotation. Illustrative plots require clearly stated data origins and cannot establish empirical separability. Separate boxplots cannot reconstruct covariance or joint separability.

The actionable evidence is performance on independently reviewed, held-out histories: precision, recall, coverage, and the cost of remaining ambiguous cases. High precision and high recall address different failure costs. Class probabilities, if used, need a separate calibration assessment. A cheap multivariate rule may be adequate; requiring expensive inference is an empirical question.

## 7. Method families and their assumptions

The literature and prior discussion motivate a range of approaches. These are analytical possibilities, not an implementation plan.

| Family | Question it can address | Considerations for coding traces |
|---|---|---|
| Local discontinuity measures | Does this transition depart sharply from nearby observations? | Interpretable and inexpensive; vulnerable to one-off bulk edits and template similarity. |
| Before/after or change-point analysis | Does the distribution or pattern change across an interval? | More directly addresses regime changes; requires enough observations and an appropriate feature representation. |
| Penalized global segmentation, including PELT | Which partition balances within-segment fit against added boundaries? | Optimality is relative to a chosen objective. It does not certify intent, and short histories constrain evidence. |
| Kernel change-point methods | Does a similarity-defined distribution change beyond simple scalar means? | Potentially expressive; kernel choice, dependence assumptions, and pairwise computation matter. |
| Temporally constrained clustering | Which neighboring observations or intervals can be grouped coherently? | Adjacency must be explicit; unconstrained clustering can combine distant returns. |
| Joint segmentation and regime clustering, such as TICC | Do recurring multivariate regimes explain the sequence? | Statistical regimes may differ from tasks; model complexity needs adequate sequence support. |
| Change-dependency or diff-hunk grouping | Which fine-grained changes belong to related work? | Helpful for interleaving; a graph of related changes does not automatically define contiguous episodes. |
| Semantic annotation and human interpretation | Which objectives and continuity judgments are supported by the actual code? | Richer evidence but uncertain, expensive, and dependent on context and annotation criteria. |

Truong et al. distinguish the segment cost, the search method, and the constraint on the number of changes [S3]. These choices should be considered separately. In particular, a computationally efficient search does not repair an unsuitable representation or cost.

PELT provides exact optimization for compatible penalized objectives, with linear expected computational cost under stated conditions rather than a universal guarantee [S4]. Kernel change-point work offers richer distributional comparisons, but the cited theoretical treatment assumes independent observations; guarantees cannot be imported unchanged to highly dependent coding snapshots [S5]. Code-change untangling supplies complementary evidence about related work across interleaving [S6].

## 8. Behavioral grouping and the need for strata

The relevant question is whether meaningful heterogeneity remains after defensible integrity and normalization choices, and whether describing it improves interpretation of evaluation. Variation alone does not establish natural clusters or require stratification. A pooled mean can remain useful if its population and weighting are explicit.

Potential behavioral dimensions include:

| Dimension | What it describes | Measurement caution |
|---|---|---|
| Progression and exploration | Continuity, trial alternatives, and partial reversal. | Avoid defining progress solely by similarity to the last snapshot. |
| Locality and dispersion | Concentration within regions, functions, or concerns. | Normalize or contextualize positions in changing files. |
| Edit magnitude and bulk activity | Typical work and unusually large operations. | Absolute and relative change capture different scales. |
| Intermediate-state burden | Unfinished typing and temporary syntactic breakage. | Separate genuine editing from capture artifacts and parser limitations. |
| Recurrence | Returns to previous states or contexts. | Exact restoration misses partial and semantic recurrence. |
| Net displacement relative to work | How much observed work survives as textual difference. | Reversal can lower the ratio without implying waste or failure. |

Candidate patterns can overlap. Multi-label descriptions, continuous conditional analyses, a hierarchy, or a small number of transparent strata may be more faithful than a single exclusive cluster label. Confirmed recording artifacts and unresolved integrity problems should remain distinguishable from legitimate difficult behaviors.

**Clustering is a discovery tool, not a prerequisite for evaluation.** Compact segment-level behavioral summaries offer an interpretable starting representation, while ordered feature sequences may be needed when order carries information lost by summaries. File size, language, context support, and segment length are important controls: clusters dominated by these variables may answer a different question. Correlated features can also give one dimension unintended extra weight.

Ward hierarchical clustering permits inspection of a hierarchy at several resolutions; its objective uses within-cluster squared Euclidean variation [S7]. It still produces a hierarchy when no scientifically useful groups exist and requires suitable numeric features, scaling, and interpretation. Other distances or mixed categorical representations require compatible methods.

HDBSCAN offers density-based grouping and can leave observations unassigned [S8]. Its noise designation is not evidence of corrupt data or a reason to discard rare behaviors. Small samples, feature dimensionality, and density assumptions limit interpretation. Neither this method nor Ward is selected as a default here. TICC addresses the separate possibility of simultaneous temporal segmentation and recurring-regime discovery [S9].

Useful strata should be understandable, adequately supported, stable enough for their purpose, and relevant to the scientific estimand. Lack of stable discrete groups can itself favor reporting continuous behavioral effects. Differences in conditional model performance are descriptive associations, not causal effects of a behavior or segmentation rule.

## 9. Evaluating segmentation and grouping

### Structural and annotation validity

Check whether the intended partition covers the analyzed observations, whether overlaps or gaps follow a declared convention, and whether segment boundaries agree with transition labels. When phase partitions and transition labels are annotated separately, their agreement requires an explicit consistency check. Preserve uncertainty and alternative interpretations where evidence cannot distinguish a file switch, rewrite, or artifact.

LLM confidence categories are evidence descriptions, not calibrated probabilities. Human agreement has a ceiling when intent is unobserved; disagreement should lead to clarified definitions or explicit ambiguity, not forced consensus. Boundary timing may be uncertain over an interval rather than one snapshot.

### Boundary validity

Evaluate false splits and missed boundaries, temporal localization, and the amount of usable context/future support retained. If approximate boundary matching is used, declare its tolerance and matching convention so multiple nearby predictions do not receive duplicate credit. Overall accuracy alone is inadequate when continuations dominate.

Audit both proposed cuts and sampled non-cuts. Include ordinary cases, difficult refactors, related-file changes, reversals, returns, bulk edits, and suspected artifacts. Targeted stress cases and representative samples answer different questions. Boundary review needs source evidence, not only a detector score or an LLM's label.

### Grouping validity

Assess interpretability, representative and borderline examples, sensitivity to scaling and representation, and stability across suitable resamples and annotation alternatives. Internal compactness or a silhouette score cannot establish genuine behavioral classes, and optimizing a within-cluster objective makes some improvement in that objective unsurprising. Stability is useful evidence but can also preserve a shared nuisance factor.

### Downstream and statistical validity

Keep rule development and confirmatory evaluation separate. Do not choose boundaries, clusters, or strata to maximize favorable test-set model differences. Compare coverage and difficulty, not only scores, when policies change. Normalization can alter the behavioral features on which grouping depends, so conclusions should identify the data view used.

Related segments and transitions are dependent. If observation identifiers such as `edit_completion_id` recur across candidate trajectories, investigate overlapping histories, duplicate evaluation, and leakage. Partitioning and uncertainty estimates should respect the actual dependency structure; candidate group identifiers may be insufficient. Retrospective behavioral labels may use the future for offline analysis, but must not enter predictor inputs or be presented as deployable routing decisions without a separate feasibility assessment.

Context departures and observation cutoffs can censor persistence. A short horizon after aggressive splitting may make predictions look durable simply because later contradictory evidence is no longer observed. Segment-level, anchor-level, and original-trajectory weighting should therefore be stated alongside conditional and overall results.

## 10. The role of LLM assistance and reusable evidence

Deterministic measurements can support scalable boundary proposals and behavioral summaries. Human and LLM interpretation can investigate semantic continuity and ambiguous cases. The aim is to establish where inexpensive evidence suffices and where uncertainty remains, not to assume either universal model judgment or universal heuristic replacement.

Semantic analysis should interpret the trajectory as a whole: objectives, local phases, non-adjacent comparisons, partial reversals, recurrent contexts, and reference relationships. Compact local analyses of long histories need reconciliation; a concatenation of snapshot descriptions does not establish global coherence. Supplied outcomes are evidence to inspect, not assumed truth.

Keep four layers distinguishable: measured features, inferred labels, accepted segmentation/linking judgments, and evaluation strata. Record scope, provenance, evidence references, and uncertainty for each. Behavioral tags such as addition, behavior change, refactor, incomplete edit, repair, rollback, and return should remain separate from quality flags such as suspected truncation or ordering ambiguity. A tag does not automatically authorize a cut or exclusion.

Tabular measurements and annotations should support repeatable aggregation; standardized human-readable reports should use the same records. Summaries need explicit denominators, failed/unsupported coverage, and links to representative and ambiguous trajectories. Version datasets, measurement definitions, vocabularies, prompts, model settings, and analytical choices. These reporting principles support implementation choices without fixing a schema or storage design.

## 11. Concise literature review

| Source | Relevant contribution | Transfer limit |
|---|---|---|
| Falleri et al., 2014 [S2] | Source differencing includes syntactic edit actions and moves. | Structural continuity helps interpretation but does not establish a task boundary. |
| Truong et al., 2020 [S3] | Separates change-point cost, search, constraints, and evaluation. | Statistical homogeneity of chosen features is not equivalent to coherent developer intent. |
| Killick et al., 2012 [S4] | PELT efficiently optimizes penalized multiple-change-point objectives. | Objective choice and stated computational conditions remain material. |
| Arlot et al., 2019 [S5] | Kernel change-point detection can identify changes in similarity-defined distributions. | Independence assumptions and sequence length require scrutiny for code histories. |
| Dias et al., 2015 [S6] | Fine-grained code-change untangling uses relationships among changes, including temporal and structural information. | Grouping related work can be non-contiguous; findings do not directly validate temporal episode segmentation in DECODE. |
| Official clustering documentation [S7] and McInnes et al., 2017 [S8] | Document hierarchical variance-based grouping and hierarchical density-based grouping. | Attractive partitions, dendrograms, or noise labels do not establish scientifically useful behavioral strata. |
| Hallac et al., 2017 [S9] | TICC jointly segments and clusters multivariate temporal regimes using structured dependency models. | Recurring sensor-data regimes provide an analogy; short, irregular coding traces need separate validation. |

These sources motivate a methodological vocabulary. None demonstrates that a particular segmentation or clustering algorithm recovers NEP intent in this dataset.

## 12. Questions to carry into further work

- Which level of continuity is required for each evaluation: file, concern, objective, or behavioral regime?
- Which boundaries are genuinely identifiable from the available metadata and code?
- Can joint deterministic signals distinguish boundaries on unseen histories, beyond their marginal associations?
- How often are large changes isolated events rather than sustained context changes?
- What can be inferred about returns and partial reversals without joining interrupted episodes?
- Which phase distinctions add scientific value, and which only fragment context or censor follow-up?
- Does residual variation support stable discrete strata, overlapping tags, or continuous analysis?
- How do boundary uncertainty and grouping uncertainty affect the final model comparison?
- Which evidence justifies the additional inference, annotation, and maintenance cost of a more complex method?

## References

[S1] Liang, J. T., DECODE dataset card. [Author-maintained dataset documentation](https://huggingface.co/datasets/jtliang/decode). Consulted 2026-12-03.

[S2] Falleri, J.-R., Morandat, F., Blanc, X., Martinez, M., and Monperrus, M. (2014). *Fine-grained and Accurate Source Code Differencing*. ASE. [Author-hosted paper](https://www.labri.fr/perso/xblanc/data/papers/ASE14.pdf).

[S3] Truong, C., Oudre, L., and Vayatis, N. (2020). *Selective review of offline change point detection methods*. Signal Processing 167, 107299. [Author-hosted paper](https://www.laurentoudre.fr/publis/TOG-SP-19.pdf).

[S4] Killick, R., Fearnhead, P., and Eckley, I. A. (2012). *Optimal Detection of Changepoints With a Linear Computational Cost*. Journal of the American Statistical Association 107(500), 1590–1598. [Author manuscript](https://arxiv.org/pdf/1101.1438).

[S5] Arlot, S., Celisse, A., and Harchaoui, Z. (2019). *A Kernel Multiple Change-point Algorithm via Model Selection*. Journal of Machine Learning Research 20(162), 1–56. [Paper and journal record](https://jmlr.org/papers/v20/16-155.html).

[S6] Dias, M., Bacchelli, A., Gousios, G., Cassou, D., and Ducasse, S. (2015). *Untangling Fine-Grained Code Changes*. SANER. [Author-hosted paper](https://gousios.org/pub/fine-untangling.pdf).

[S7] scikit-learn. *Clustering: hierarchical clustering and linkage criteria*. [Official methodological documentation](https://scikit-learn.org/stable/modules/clustering.html#hierarchical-clustering). Consulted 2026-12-03; used for method properties, not as evidence of performance on coding trajectories.

[S8] McInnes, L., Healy, J., and Astels, S. (2017). *hdbscan: Hierarchical density based clustering*. Journal of Open Source Software 2(11), 205. [Paper](https://joss.theoj.org/papers/10.21105/joss.00205); [author documentation on parameter interpretation](https://hdbscan.readthedocs.io/en/latest/parameter_selection.html).

[S9] Hallac, D., Vare, S., Boyd, S., and Leskovec, J. (2017). *Toeplitz Inverse Covariance-Based Clustering of Multivariate Time Series Data*. KDD. [Author-hosted paper and research summary](https://web.stanford.edu/~boyd/papers/ticc.html).

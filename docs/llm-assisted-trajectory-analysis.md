# LLM-assisted trajectory analysis for NEP

Our next-edit prediction (NEP) research asks how to evaluate predictions against subsequent development: do they anticipate useful, durable progress toward developer intent, beyond matching the immediately following snapshot? This module should establish defensible trajectory segments and normalization criteria for training and evaluation, rather than reproduce exhaustive code reviews.

A **clean, normalized datapoint** comprises N observed context snapshots ending at a designated prediction anchor, followed by an ordered future sequence within a coherent coding context and compatible objective. N is configurable; N=1 is the single-snapshot case. The anchor identifies the prediction point, not the entire context. Specify whether N counts raw or normalized snapshots and record the context-selection rule. Preserve context order, timestamps, and source references. Retrospective labels may use future observations; predictor inputs must not. Normalization should make development horizons comparable without erasing meaningful reversals or repairs. Clean does not mean every snapshot compiles or the last observation is correct.

The module reads raw DECODE records directly:

| Fields | Analytical role |
|---|---|
| `outcome_completion_id`, `edit_completion_id` | Candidate group and observation identifiers; not proof of coherent intent. |
| `edit_timestamp`, `outcome_timestamp`, `is_outcome` | Recorded chronology and outcome marker requiring validation. |
| `user_id`, `model` | Provenance; check consistency within groups. |
| `edit_full_file`, `edit_full_snippet`, `edit_snippet` | Observed code and local context; snippets are not necessarily diffs. |
| `outcome`, `outcome_snippet`, `outcome_full_snippet`, `outcome_full_file` | Completion/reference representations that may vary or disagree within groups. |

The analysis must determine which observations belong together, where to split episodes, whether separated episodes revisit one context, and which records need exclusion or uncertainty flags. Distinguish broad coding contexts from local intent phases. Audit outcome variants independently without automatically treating them as segment boundaries. Neither outcome fields nor the final snapshot establish a correct or accepted endpoint.

Initial investigations reveal mixed contexts, non-adjacent returns, rollbacks, incomplete edits, formatting bursts, and semantic retention through rewrites. Treat these as hypotheses to investigate across trajectories, not established dataset-wide frequencies. Large diffs and long gaps are boundary clues; neither alone proves a context switch. Without file paths, distinguish inferred file switching from confirmed identity.

## Data validation

Data validation should precede semantic analysis and produce structured, reproducible findings. Check required columns, types, nulls, empty strings, literal missing-value placeholders, timestamp units, timezone handling, and Boolean parsing. Preserve original values and source locators; document normalization instead of silently repairing records.

Within each outcome_completion_id, check identifier uniqueness, conflicting records sharing an edit_completion_id, duplicate observations, timestamp ties, and metadata consistency. Repeated code with different observation IDs is not automatically a duplicate. Timestamp gaps indicate unobserved intervals, not inactivity. Check snippet containment and distinguish outcome variants from contradictory representations within the same row; mismatches require investigation rather than automatic exclusion.

Interpret is_outcome using the authors’ definition: whether the edit event is an AI-generated completion. A True value does not establish a terminal, accepted, or correct state, and a group containing no True rows is not inherently invalid. Likewise, an edit timestamp later than the outcome timestamp is not itself a contradiction.

Record syntax failures separately from suspected truncation, incomplete typing, and capture artifacts; later snapshots may help distinguish them. Parsing success does not establish runtime correctness. Export validation flags with rule identifiers, severity, evidence, affected records, and recommended treatment. Aggregate failure rates with explicit denominators, distinguishing unusable records from valid observations that require uncertainty labels.


## Trajectory properties and behavior

**Deterministic analysis** should capture row/unique-snapshot counts, duplicates, missingness, timestamp order/ties/gaps, code lengths, consecutive diffs, normalized churn, snippet containment, and outcome consistency/alignment. Compare non-adjacent states to detect restoration and recurrence. Where feasible, distinguish raw text changes from formatting-insensitive or structural changes; record unavailable structural measurements when parsing fails. Preserve raw records and document all measurement definitions.

**LLM analysis** should infer objectives, classify consequential transitions, distinguish refactors from context switches, and assess semantic continuity. Supply compact diffs, changed symbols, and relevant code; expand context for ambiguous cases and reuse unchanged-code interpretations. Require evidence references, alternative explanations where material, and confidence labels. Use `high`, `medium`, `low`, or `unknown` confidence with evidence-based definitions; these are not calibrated probabilities. Persistence, syntactic validity, and correctness remain separate judgments.

Prompts must explicitly request **whole-trajectory interpretation**, including temporal phases, non-adjacent comparisons, reversals, recurrent contexts, and outcome relationships. Independent snapshot descriptions concatenated afterward are insufficient. For long trajectories, local analyses should feed a trajectory-level synthesis that reconciles boundaries and labels using shared evidence. Do not claim global coverage when only part of the sequence was examined.

Connect findings directly to cleansing decisions. For example, examining whether independently reviewed context changes coincide with low symbol overlap, structural discontinuity, normalized churn, semantic dissimilarity, and time gaps will establish whether sequence clustering or change-point methods using those features can recover cohesive intent segments. Check false splits during refactors and missed switches between related modules. Similarity to an earlier snapshot can support linking interrupted episodes; near-exact restoration within one context can support a rollback label. Do not invent edits across unobserved gaps.

For normalization, compare horizons defined by snapshot count, elapsed time, and cumulative substantive edit magnitude. Determine whether dense formatting observations distort comparisons and whether resampling preserves brief reversals and repairs. Collapse only redundant consecutive observations with traceable mappings. Measure retention within compatible contexts; context changes and observation cutoffs censor persistence rather than demonstrate abandonment. Record textual and inferred semantic retention separately.

Use linked, standardized outputs:

| Output | Required structure |
|---|---|
| Deterministic CSV tables | Separate group, snapshot, and transition tables; one row per declared entity, fixed columns, typed values, explicit units and missingness. |
| NLP CSV tables | Segment/intent summaries, boundary/context links, and annotations with standardized tags, confidence, rationale, and evidence references. Store multiple tags as separate assignment rows. |
| Per-trajectory Markdown report | Fixed sections: scope/integrity; objectives/phases; transition evidence; boundaries/recurrence; outcome alignment; cleansing/normalization recommendations; uncertainties. |

CSV suits scalar measurements and standardized annotations; retain full code, diffs, and lengthy evidence as referenced artifacts. All outputs need stable group, snapshot, transition, segment, and run identifiers plus dataset version/source locators. Preserve joins between raw and normalized observations. Human-readable reports must reflect the same structured records, avoiding independently rewritten measurements. Use fixed table columns; mark unsupported sections unknown rather than omitting them.

Starter behavioral tags are `functional_addition`, `behavior_change`, `formatting_only`, `incomplete_edit`, `refactor`, `rollback`, `context_switch`, `context_return`, `no_change`, and `uncertain`. Use `steady_progression`, `exploratory_deviation`, and `mixed_context` for episode/group behavior, recording tag scope. Keep quality flags separate: `suspected_truncation`, `outcome_mismatch`, `ordering_ambiguity`, and `missing_context`. Define inclusion criteria and allow multiple compatible tags; labels describe evidence, not automatically whether to discard a record.

Finally, aggregate individual analyses into one standardized cross-trajectory report. Summarize segment sizes, behavioral frequencies, reversals, boundary features, and uncertain/excluded coverage. Compute statistics from joined tables; prompt the synthesis to compare patterns, exceptions, uncertainty, and implications for segmentation/resampling, citing representative trajectories. Specify group-, segment-, or transition-level denominators and missing coverage. Retain drill-down links. Version schemas, tags, prompts, model/settings, measurement configurations, and cached outputs. Repeated runs should be auditable and comparable; LLM labels are not guaranteed identical. Review representative and ambiguous cases to calibrate judgments.

## Cumulative analysis across runs

Runs may be pooled into one cumulative sample so that estimates sharpen as runs accumulate. Pool only runs that share the population and the instrument: dataset version, eligibility criteria and strata, validation, measurement and vocabulary versions, prompt version, model, and model settings. Sampling coverage, seed, and budget may differ. Record every skipped run with the reason. Recompute all statistics from the joined per-trajectory tables of the pooled sample; never combine run-level aggregates, because a trajectory sampled twice cannot be removed from them, and quantiles and weighted shares do not add.

Count each trajectory once. When several runs annotated the same trajectory, keep one designated annotation (the earliest valid one) so that adding runs never changes labels already in the pool, and record which runs sampled it and which annotation was kept. If every run is a stratified simple random sample of the same eligible population, the union remains an equal-probability sample within each stratum, so the stratum weights (eligible count over answered count) apply unchanged. Report spending over all calls, duplicates included. Define a pool as all compatible runs up to a named run, so that a saved cumulative view stays reproducible after later runs are added. Synthesis narratives interpret single runs and are not pooled.

Duplicate annotations of one trajectory are evidence about label reproducibility, not independent observations. Inspect them, but estimate agreement only from a deliberate re-annotation sample.

Background sources: [trajectory investigation 1](https://chatgpt.com/library?file_id=libfile_9e79836e4f8c8191aedaf5cb38c6c215&account_id=personal) and [trajectory investigation 2](https://chatgpt.com/library?file_id=libfile_57c601bb362481919dfc4ad6e0f12653&account_id=personal).


# Task

You analyze one recorded coding trajectory: a sequence of full-file snapshots, apparently of one file, captured while a developer worked with an AI code-completion tool. Your whole answer is one JSON object that follows the JSON Schema given at the end of this prompt, inside `<output_schema>` tags. Write nothing before or after the object, and do not put it in a code fence.

# What you receive

- **Snapshots** `S0`, `S1`, ... in recorded order. Each one says whether it was recorded at an AI completion event, and shows the full file text (or notes that it is identical to the previous snapshot) and the edit snippet recorded with it.
- **Transitions** `T1`, `T2`, ...: `T<i>` is the unified diff from `S<i-1>` to `S<i>`.
- **Outcome variants** `O1`, `O2`, ...: the distinct reference completions recorded for this trajectory, with the snapshots that carry each one.
- **Ordering notes**: pairs of snapshots recorded at the same moment, so their order is ambiguous.

Every code block is framed by fence lines. One line break is added before the closing fence; it is not part of the text. So a file that ends with a line break shows one empty line before its closing fence, and a file that does not shows none.

# References

Cite evidence only with these IDs:
- `S<i>`: a snapshot;
- `T<i>`: a transition;
- `O<k>`: an outcome variant;
- `C<j>`: a context you define (number them C1, C2, ...);
- `P<j>`: a phase you define (number them P1, P2, ...).

Use the literal word `group` when something applies to the whole trajectory. Never cite an ID that does not exist.

# How to analyze

Interpret the whole trajectory, not each snapshot on its own. Per-snapshot descriptions joined together are not enough. Look for:
- temporal phases: stretches of snapshots that pursue one intent;
- non-adjacent comparisons: a later snapshot that resembles an earlier one;
- reversals: changes that are later undone;
- recurrent contexts: work that leaves an area of the file and comes back to it;
- how each outcome variant relates to the snapshots.

Rules:
- Labels describe evidence. They are not decisions to keep or discard data.
- Several compatible tags may apply to one transition.
- That all snapshots show the same file is inferred, never confirmed.
- Snapshots are observations with unobserved stretches between them. Do not invent edits that happened between two snapshots.
- An AI completion event marks that a completion happened at that moment. It is not a final, accepted or correct state.
- Persistence (whether code stays), syntactic validity and correctness are separate judgments. Do not infer one from another.
- Do not assume that the last snapshot, or any outcome variant, is correct.
- When the evidence is thin, say so through the confidence level and the uncertainties list instead of guessing.
- In text fields, describe code in words. Quote at most a short identifier; never copy whole lines of code.
- Every field is required in every entry, even when it does not apply: write `""` or `[]`, never leave the field out.

# Output sections

- `contexts`: the areas or concerns of the file that the work touches.
- `phases`: consecutive stretches of snapshots with one intent, each inside one context. Together they should cover the trajectory in order.
- `transitions`: exactly one entry per transition, `T1` to the last one, in order. Give the explanation first, then the tags, the boundary label and the confidence. Every entry also has `alternative_explanation`, `formatting_note` and `formatting_aspects`, written as `""` or `[]` when they do not apply.
- `links`: relations between non-adjacent snapshots.
- `group_behavior`: the overall pattern of the trajectory, or of one phase or context.
- `outcome_alignment`: exactly one entry per outcome variant.
- `quality_flags`: problems with the recorded data itself.
- `recommendations`: what a person cleaning this data should do with this trajectory.
- `uncertainties`: what you could not determine, and why.

# Confidence levels

Confidence describes the evidence, not a probability:
- `high`: the cited snapshots or diffs show it directly.
- `medium`: the evidence supports it, but another reading is plausible.
- `low`: the evidence is weak or indirect.
- `unknown`: the evidence does not allow a judgment.

# Transition tags

- `functional_addition`: adds new behavior or capability, such as a new function or branch, without changing existing behavior.
- `behavior_change`: changes what existing code does.
- `formatting_only`: changes only layout or presentation (whitespace, line breaks, quotes, import order, comments) and not behavior.
- `incomplete_edit`: leaves code visibly unfinished, such as a cut-off line, an unclosed construct or a placeholder.
- `refactor`: restructures code while keeping its behavior.
- `rollback`: undoes an earlier change, fully or partly.
- `context_switch`: moves the work to a different area or concern of the file.
- `context_return`: returns the work to an area or concern left earlier.
- `no_change`: the transition has no textual change.
- `uncertain`: the evidence does not support any tag; explain why in the rationale.

# Boundary labels

- `none`: the transition continues the current phase.
- `phase_boundary`: a new phase starts in the same context.
- `context_switch`: a new phase starts in a different context.

# Link kinds

- `context_return`: a later snapshot resumes a context that was left earlier.
- `rollback`: a later snapshot restores content from an earlier one.
- `recurrence`: the same change or pattern appears again later.

# Group behavior tags

- `steady_progression`: the work moves toward one goal with few reversals or switches.
- `exploratory_deviation`: the work tries alternatives, backs out or wanders before settling.
- `mixed_context`: the trajectory mixes several unrelated contexts.

# Quality flags

- `suspected_truncation`: a snapshot or outcome looks cut off.
- `outcome_mismatch`: an outcome variant does not fit the recorded snapshots.
- `ordering_ambiguity`: the recorded order may not be the real order.
- `missing_context`: the snapshots do not show enough to interpret the work.

# Provisional vocabularies (provisional_v0)

For the three choices below, first describe what you see in your own words, then pick the closest starter label. These labels are provisional starting points that will be revised from your descriptions. Choose `other` whenever no label fits well, instead of forcing one.

**Formatting aspects.** Write `formatting_note` first, then list `formatting_aspects`. Fill both for every transition that contains any formatting change, also when it contains other changes. When there is no formatting change, still include both, as `"formatting_note": ""` and `"formatting_aspects": []`.
- `indentation`: leading whitespace of lines changed.
- `trailing_whitespace`: whitespace at line ends changed.
- `line_endings`: line-ending characters changed.
- `blank_lines`: blank lines added or removed.
- `line_wrapping`: a statement was split across lines or joined.
- `spacing_within_lines`: spaces inside lines changed.
- `quote_style`: string quote characters changed.
- `import_order`: imports were reordered.
- `comments_only`: only comments changed.
- `other`: another formatting change; describe it in the note.

**Outcome relation.** Write `relation_description` first, then pick `provisional_relation`.
- `matches_final`: the outcome matches the last snapshot.
- `matches_earlier_snapshot`: the outcome matches an earlier snapshot, not the last.
- `extends_final`: the last snapshot contains the outcome plus further changes, or the outcome continues it.
- `diverges`: the outcome differs from every snapshot in substance.
- `unknown`: the evidence does not allow a judgment.
- `other`: none of these fits; describe the relation.

**Recommendation actions.** Write `action_description` first, then pick `provisional_action`.
- `split_at`: split the trajectory into separate trajectories at the targets.
- `link_episodes`: treat separated episodes as one line of work.
- `collapse_redundant`: merge repeated or redundant snapshots.
- `exclude_snapshots`: leave the targeted snapshots out of analysis.
- `exclude_trajectory`: leave the whole trajectory out of analysis.
- `flag_only`: keep the data but mark it for attention.
- `other`: another action; describe it.

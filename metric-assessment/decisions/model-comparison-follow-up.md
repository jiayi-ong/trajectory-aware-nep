# Comparing three models after the two-arm study

The report compares training targets A and B within each unquantized family,
DeepSeek-Coder-1.3B-base and Qwen2.5-Coder-1.5B. Keep the training check
at k=2 and the primary stable F1 at k=4. Use notebook 12
(`12_report_metrics_on_decode.ipynb`) for descriptive persistence estimates
on cleaned training and validation streams.

Three controlled cases in `tests/unit/test_metrics_stability.py` predict the
same next log insertion. Edit F1 is 1 in each case. Stable F1 at k=4 is 1
when the log stays, 0 when removed at step four and 0 when absent at step
three and restored at step four. These checks use no developer data.

## Proposed follow-up

After the two-arm results are fixed, ask whether the ordering of three
base models changes between edit F1 and stable F1 at k=4.

1. Select and record a third unquantized checkpoint and freeze the three
   revisions, prompt, context budget, decoding and parser before scoring.
   Use validation data for setup. Keep any 4-bit runs in a separate experiment.
2. Use the same cleaned anchors with four observed future states for all
   models. Respect the project's developer split and reserve an independent
   holdout for confirmatory claims if the existing test results informed selection.
3. Report coverage and parsing failures per model. Compare both pooled
   scores on the intersection of valid predictions. Report the number of
   anchors and developers retained. Pair comparisons by anchor and resample
   developers jointly across models. Show uncertainty for each pairwise
   difference before interpreting a ranking change.

No three-model inference results are available.

# Cross-trajectory report: run_0001

Pilot: 0.5% stratified sample, trajectory_v1, Opus 5.5 at high effort

Model: claude-opus-5-5 (effort high). Prompts: trajectory_v1 (d96f13e16259), synthesis_v1 (77935e06f4f8).

Per-trajectory reports are local files in the raw run folder; they are not committed.

## Statistics

### coverage

| stratum | n_groups | dropped_too_few_snapshots | dropped_too_long | dropped_validation_error | n_eligible | n_sampled | n_invalid_output | n_max_tokens | n_ok | n_refusal | n_api_error | n_not_attempted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| below_min | 988 | 988 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| [2,4) | 1446 | 0 | 4 | 0 | 1442 | 7 | 1 | 0 | 6 | 0 | 0 | 0 |
| [4,9) | 1682 | 0 | 127 | 0 | 1555 | 8 | 0 | 0 | 8 | 0 | 0 | 0 |
| [9,22) | 1162 | 0 | 408 | 0 | 754 | 4 | 0 | 0 | 4 | 0 | 0 | 0 |
| [22,inf) | 553 | 0 | 408 | 1 | 145 | 4 | 1 | 0 | 3 | 0 | 0 | 0 |
| all | 5831 | 988 | 947 | 1 | 3896 | 23 | 2 | 0 | 21 | 0 | 0 | 0 |

### validation_summary

| population | rule_id | severity | description | denominator_kind | denominator | n_affected | rate |
|---|---|---|---|---|---|---|---|
| all | V_ID_MISSING | error | outcome_completion_id or edit_completion_id is null, empty or a placeholder | rows | 53614 | 0 | 0.0 |
| all | V_TS_UNPARSEABLE | error | edit_timestamp is null or does not parse in the detected representation | rows | 53614 | 0 | 0.0 |
| all | V_TS_MIXED_REPR | error | timestamps mix representations (s and ms, or zone-aware and naive) | dataset | 1 | 0 | 0.0 |
| all | V_CODE_MISSING | error | edit_full_file is null (an empty string is a valid empty file) | rows | 53614 | 0 | 0.0 |
| all | V_BOOL_UNPARSEABLE | error | is_outcome is not in {True, False, "true", "false", "True", "False", 0, 1} | rows | 53614 | 0 | 0.0 |
| all | V_ID_CONFLICT | error | rows share an edit_completion_id but differ in content | groups | 5831 | 1 | 0.0 |
| all | V_ID_DUPLICATE | warning | rows share an edit_completion_id and are identical | groups | 5831 | 0 | 0.0 |
| all | V_ID_CROSS_GROUP | warning | an edit_completion_id appears in more than one group | rows | 53614 | 24920 | 0.465 |
| all | V_TS_TIE | warning | snapshots share an edit_timestamp | groups | 5831 | 361 | 0.062 |
| all | V_META_USER | warning | more than one distinct user_id | groups | 5831 | 0 | 0.0 |
| all | V_META_MODEL | warning | more than one distinct model | groups | 5831 | 0 | 0.0 |
| all | V_SNIPPET_EDIT | warning | edit_snippet or edit_full_snippet is not contained verbatim in edit_full_file | rows | 53614 | 14604 | 0.272 |
| all | V_OUTCOME_ROW | warning | outcome_snippet or outcome_full_snippet is not contained in the same row's outcome_full_file | rows | 53614 | 21037 | 0.392 |
| all | V_NO_AI_COMPLETION | info | no row has is_outcome = True | groups | 5831 | 3167 | 0.543 |
| all | V_EDIT_AFTER_OUTCOME | info | edit_timestamp is later than outcome_timestamp | rows | 53614 | 53614 | 1.0 |
| all | V_SYNTAX_NOT_CHECKED | info | syntax status is not measured in v1 | dataset | 1 | 1 | 1.0 |
| sampled | V_ID_MISSING | error | outcome_completion_id or edit_completion_id is null, empty or a placeholder | rows | 220 | 0 | 0.0 |
| sampled | V_TS_UNPARSEABLE | error | edit_timestamp is null or does not parse in the detected representation | rows | 220 | 0 | 0.0 |
| sampled | V_TS_MIXED_REPR | error | timestamps mix representations (s and ms, or zone-aware and naive) | dataset | 1 | 0 | 0.0 |
| sampled | V_CODE_MISSING | error | edit_full_file is null (an empty string is a valid empty file) | rows | 220 | 0 | 0.0 |
| sampled | V_BOOL_UNPARSEABLE | error | is_outcome is not in {True, False, "true", "false", "True", "False", 0, 1} | rows | 220 | 0 | 0.0 |
| sampled | V_ID_CONFLICT | error | rows share an edit_completion_id but differ in content | groups | 23 | 0 | 0.0 |
| sampled | V_ID_DUPLICATE | warning | rows share an edit_completion_id and are identical | groups | 23 | 0 | 0.0 |
| sampled | V_ID_CROSS_GROUP | warning | an edit_completion_id appears in more than one group | rows | 220 | 97 | 0.441 |
| sampled | V_TS_TIE | warning | snapshots share an edit_timestamp | groups | 23 | 1 | 0.043 |
| sampled | V_META_USER | warning | more than one distinct user_id | groups | 23 | 0 | 0.0 |
| sampled | V_META_MODEL | warning | more than one distinct model | groups | 23 | 0 | 0.0 |
| sampled | V_SNIPPET_EDIT | warning | edit_snippet or edit_full_snippet is not contained verbatim in edit_full_file | rows | 220 | 38 | 0.173 |
| sampled | V_OUTCOME_ROW | warning | outcome_snippet or outcome_full_snippet is not contained in the same row's outcome_full_file | rows | 220 | 85 | 0.386 |
| sampled | V_NO_AI_COMPLETION | info | no row has is_outcome = True | groups | 23 | 18 | 0.783 |
| sampled | V_EDIT_AFTER_OUTCOME | info | edit_timestamp is later than outcome_timestamp | rows | 220 | 220 | 1.0 |
| sampled | V_SYNTAX_NOT_CHECKED | info | syntax status is not measured in v1 | dataset | 1 | 1 | 1.0 |

### segment_sizes

| measure | value | n |
|---|---|---|
| phases_per_trajectory | 1 | 4 |
| phases_per_trajectory | 2 | 2 |
| phases_per_trajectory | 3 | 10 |
| phases_per_trajectory | 4 | 1 |
| phases_per_trajectory | 5 | 1 |
| phases_per_trajectory | 6 | 3 |
| snapshots_per_phase | 1 | 10 |
| snapshots_per_phase | 2 | 21 |
| snapshots_per_phase | 3 | 17 |
| snapshots_per_phase | 4 | 6 |
| snapshots_per_phase | 5 | 2 |
| snapshots_per_phase | 6 | 3 |
| snapshots_per_phase | 7 | 2 |
| snapshots_per_phase | 9 | 1 |
| snapshots_per_phase | 10 | 1 |
| snapshots_per_phase | 11 | 2 |

### tag_frequencies

| scope | tag_kind | tag | stratum | n_assigned | denominator | share | weighted_share |
|---|---|---|---|---|---|---|---|
| group | episode | exploratory_deviation | [2,4) | 1 | 6 | 0.167 |  |
| group | episode | exploratory_deviation | [4,9) | 6 | 8 | 0.75 |  |
| group | episode | exploratory_deviation | [9,22) | 3 | 4 | 0.75 |  |
| group | episode | exploratory_deviation | [22,inf) | 2 | 3 | 0.667 |  |
| group | episode | exploratory_deviation | all | 12 | 21 | 0.571 | 0.531 |
| group | episode | mixed_context | [2,4) | 1 | 6 | 0.167 |  |
| group | episode | mixed_context | [4,9) | 2 | 8 | 0.25 |  |
| group | episode | mixed_context | [9,22) | 2 | 4 | 0.5 |  |
| group | episode | mixed_context | [22,inf) | 2 | 3 | 0.667 |  |
| group | episode | mixed_context | all | 7 | 21 | 0.333 | 0.283 |
| group | episode | steady_progression | [2,4) | 4 | 6 | 0.667 |  |
| group | episode | steady_progression | [4,9) | 6 | 8 | 0.75 |  |
| group | episode | steady_progression | [9,22) | 4 | 4 | 1.0 |  |
| group | episode | steady_progression | [22,inf) | 3 | 3 | 1.0 |  |
| group | episode | steady_progression | all | 17 | 21 | 0.81 | 0.777 |
| group | quality_flag | missing_context | [2,4) | 6 | 6 | 1.0 |  |
| group | quality_flag | missing_context | [4,9) | 8 | 8 | 1.0 |  |
| group | quality_flag | missing_context | [9,22) | 4 | 4 | 1.0 |  |
| group | quality_flag | missing_context | [22,inf) | 3 | 3 | 1.0 |  |
| group | quality_flag | missing_context | all | 21 | 21 | 1.0 | 1.0 |
| group | quality_flag | ordering_ambiguity | [2,4) | 0 | 6 | 0.0 |  |
| group | quality_flag | ordering_ambiguity | [4,9) | 0 | 8 | 0.0 |  |
| group | quality_flag | ordering_ambiguity | [9,22) | 0 | 4 | 0.0 |  |
| group | quality_flag | ordering_ambiguity | [22,inf) | 1 | 3 | 0.333 |  |
| group | quality_flag | ordering_ambiguity | all | 1 | 21 | 0.048 | 0.012 |
| group | quality_flag | outcome_mismatch | [2,4) | 6 | 6 | 1.0 |  |
| group | quality_flag | outcome_mismatch | [4,9) | 8 | 8 | 1.0 |  |
| group | quality_flag | outcome_mismatch | [9,22) | 4 | 4 | 1.0 |  |
| group | quality_flag | outcome_mismatch | [22,inf) | 3 | 3 | 1.0 |  |
| group | quality_flag | outcome_mismatch | all | 21 | 21 | 1.0 | 1.0 |
| group | quality_flag | suspected_truncation | [2,4) | 4 | 6 | 0.667 |  |
| group | quality_flag | suspected_truncation | [4,9) | 5 | 8 | 0.625 |  |
| group | quality_flag | suspected_truncation | [9,22) | 3 | 4 | 0.75 |  |
| group | quality_flag | suspected_truncation | [22,inf) | 1 | 3 | 0.333 |  |
| group | quality_flag | suspected_truncation | all | 13 | 21 | 0.619 | 0.654 |
| outcome_variant | outcome_relation | diverges | [2,4) | 4 | 8 | 0.5 |  |
| outcome_variant | outcome_relation | diverges | [4,9) | 7 | 12 | 0.583 |  |
| outcome_variant | outcome_relation | diverges | [9,22) | 7 | 8 | 0.875 |  |
| outcome_variant | outcome_relation | diverges | [22,inf) | 8 | 15 | 0.533 |  |
| outcome_variant | outcome_relation | diverges | all | 26 | 43 | 0.605 | 0.621 |
| outcome_variant | outcome_relation | matches_earlier_snapshot | [2,4) | 1 | 8 | 0.125 |  |
| outcome_variant | outcome_relation | matches_earlier_snapshot | [4,9) | 2 | 12 | 0.167 |  |
| outcome_variant | outcome_relation | matches_earlier_snapshot | [9,22) | 0 | 8 | 0.0 |  |
| outcome_variant | outcome_relation | matches_earlier_snapshot | [22,inf) | 1 | 15 | 0.067 |  |
| outcome_variant | outcome_relation | matches_earlier_snapshot | all | 4 | 43 | 0.093 | 0.104 |
| outcome_variant | outcome_relation | other | [2,4) | 3 | 8 | 0.375 |  |
| outcome_variant | outcome_relation | other | [4,9) | 3 | 12 | 0.25 |  |
| outcome_variant | outcome_relation | other | [9,22) | 1 | 8 | 0.125 |  |
| outcome_variant | outcome_relation | other | [22,inf) | 6 | 15 | 0.4 |  |
| outcome_variant | outcome_relation | other | all | 13 | 43 | 0.302 | 0.275 |
| transition | behavior | behavior_change | [2,4) | 4 | 9 | 0.444 |  |
| transition | behavior | behavior_change | [4,9) | 27 | 41 | 0.659 |  |
| transition | behavior | behavior_change | [9,22) | 30 | 49 | 0.612 |  |
| transition | behavior | behavior_change | [22,inf) | 25 | 74 | 0.338 |  |
| transition | behavior | behavior_change | all | 86 | 173 | 0.497 | 0.57 |
| transition | behavior | context_return | [2,4) | 0 | 9 | 0.0 |  |
| transition | behavior | context_return | [4,9) | 2 | 41 | 0.049 |  |
| transition | behavior | context_return | [9,22) | 2 | 49 | 0.041 |  |
| transition | behavior | context_return | [22,inf) | 4 | 74 | 0.054 |  |
| transition | behavior | context_return | all | 8 | 173 | 0.046 | 0.042 |
| transition | behavior | context_switch | [2,4) | 2 | 9 | 0.222 |  |
| transition | behavior | context_switch | [4,9) | 9 | 41 | 0.22 |  |
| transition | behavior | context_switch | [9,22) | 9 | 49 | 0.184 |  |
| transition | behavior | context_switch | [22,inf) | 6 | 74 | 0.081 |  |
| transition | behavior | context_switch | all | 26 | 173 | 0.15 | 0.184 |
| transition | behavior | formatting_only | [2,4) | 3 | 9 | 0.333 |  |
| transition | behavior | formatting_only | [4,9) | 1 | 41 | 0.024 |  |
| transition | behavior | formatting_only | [9,22) | 2 | 49 | 0.041 |  |
| transition | behavior | formatting_only | [22,inf) | 6 | 74 | 0.081 |  |
| transition | behavior | formatting_only | all | 12 | 173 | 0.069 | 0.069 |
| transition | behavior | functional_addition | [2,4) | 2 | 9 | 0.222 |  |
| transition | behavior | functional_addition | [4,9) | 15 | 41 | 0.366 |  |
| transition | behavior | functional_addition | [9,22) | 21 | 49 | 0.429 |  |
| transition | behavior | functional_addition | [22,inf) | 38 | 74 | 0.514 |  |
| transition | behavior | functional_addition | all | 76 | 173 | 0.439 | 0.401 |
| transition | behavior | incomplete_edit | [2,4) | 3 | 9 | 0.333 |  |
| transition | behavior | incomplete_edit | [4,9) | 23 | 41 | 0.561 |  |
| transition | behavior | incomplete_edit | [9,22) | 23 | 49 | 0.469 |  |
| transition | behavior | incomplete_edit | [22,inf) | 36 | 74 | 0.486 |  |
| transition | behavior | incomplete_edit | all | 85 | 173 | 0.491 | 0.491 |
| transition | behavior | no_change | [2,4) | 0 | 9 | 0.0 |  |
| transition | behavior | no_change | [4,9) | 0 | 41 | 0.0 |  |
| transition | behavior | no_change | [9,22) | 0 | 49 | 0.0 |  |
| transition | behavior | no_change | [22,inf) | 1 | 74 | 0.014 |  |
| transition | behavior | no_change | all | 1 | 173 | 0.006 | 0.002 |
| transition | behavior | refactor | [2,4) | 2 | 9 | 0.222 |  |
| transition | behavior | refactor | [4,9) | 2 | 41 | 0.049 |  |
| transition | behavior | refactor | [9,22) | 4 | 49 | 0.082 |  |
| transition | behavior | refactor | [22,inf) | 1 | 74 | 0.014 |  |
| transition | behavior | refactor | all | 9 | 173 | 0.052 | 0.073 |
| transition | behavior | rollback | [2,4) | 1 | 9 | 0.111 |  |
| transition | behavior | rollback | [4,9) | 9 | 41 | 0.22 |  |
| transition | behavior | rollback | [9,22) | 6 | 49 | 0.122 |  |
| transition | behavior | rollback | [22,inf) | 3 | 74 | 0.041 |  |
| transition | behavior | rollback | all | 19 | 173 | 0.11 | 0.142 |
| transition | behavior | uncertain | [2,4) | 0 | 9 | 0.0 |  |
| transition | behavior | uncertain | [4,9) | 2 | 41 | 0.049 |  |
| transition | behavior | uncertain | [9,22) | 0 | 49 | 0.0 |  |
| transition | behavior | uncertain | [22,inf) | 1 | 74 | 0.014 |  |
| transition | behavior | uncertain | all | 3 | 173 | 0.017 | 0.019 |
| transition | formatting_aspect | blank_lines | [2,4) | 4 | 9 | 0.444 |  |
| transition | formatting_aspect | blank_lines | [4,9) | 14 | 41 | 0.341 |  |
| transition | formatting_aspect | blank_lines | [9,22) | 12 | 49 | 0.245 |  |
| transition | formatting_aspect | blank_lines | [22,inf) | 18 | 74 | 0.243 |  |
| transition | formatting_aspect | blank_lines | all | 48 | 173 | 0.277 | 0.297 |
| transition | formatting_aspect | comments_only | [2,4) | 2 | 9 | 0.222 |  |
| transition | formatting_aspect | comments_only | [4,9) | 1 | 41 | 0.024 |  |
| transition | formatting_aspect | comments_only | [9,22) | 1 | 49 | 0.02 |  |
| transition | formatting_aspect | comments_only | [22,inf) | 2 | 74 | 0.027 |  |
| transition | formatting_aspect | comments_only | all | 6 | 173 | 0.035 | 0.042 |
| transition | formatting_aspect | import_order | [2,4) | 1 | 9 | 0.111 |  |
| transition | formatting_aspect | import_order | [4,9) | 0 | 41 | 0.0 |  |
| transition | formatting_aspect | import_order | [9,22) | 0 | 49 | 0.0 |  |
| transition | formatting_aspect | import_order | [22,inf) | 0 | 74 | 0.0 |  |
| transition | formatting_aspect | import_order | all | 1 | 173 | 0.006 | 0.01 |
| transition | formatting_aspect | indentation | [2,4) | 1 | 9 | 0.111 |  |
| transition | formatting_aspect | indentation | [4,9) | 3 | 41 | 0.073 |  |
| transition | formatting_aspect | indentation | [9,22) | 2 | 49 | 0.041 |  |
| transition | formatting_aspect | indentation | [22,inf) | 5 | 74 | 0.068 |  |
| transition | formatting_aspect | indentation | all | 11 | 173 | 0.064 | 0.063 |
| transition | formatting_aspect | line_endings | [2,4) | 0 | 9 | 0.0 |  |
| transition | formatting_aspect | line_endings | [4,9) | 1 | 41 | 0.024 |  |
| transition | formatting_aspect | line_endings | [9,22) | 2 | 49 | 0.041 |  |
| transition | formatting_aspect | line_endings | [22,inf) | 0 | 74 | 0.0 |  |
| transition | formatting_aspect | line_endings | all | 3 | 173 | 0.017 | 0.025 |
| transition | formatting_aspect | line_wrapping | [2,4) | 1 | 9 | 0.111 |  |
| transition | formatting_aspect | line_wrapping | [4,9) | 0 | 41 | 0.0 |  |
| transition | formatting_aspect | line_wrapping | [9,22) | 6 | 49 | 0.122 |  |
| transition | formatting_aspect | line_wrapping | [22,inf) | 1 | 74 | 0.014 |  |
| transition | formatting_aspect | line_wrapping | all | 8 | 173 | 0.046 | 0.062 |
| transition | formatting_aspect | other | [2,4) | 1 | 9 | 0.111 |  |
| transition | formatting_aspect | other | [4,9) | 4 | 41 | 0.098 |  |
| transition | formatting_aspect | other | [9,22) | 5 | 49 | 0.102 |  |
| transition | formatting_aspect | other | [22,inf) | 4 | 74 | 0.054 |  |
| transition | formatting_aspect | other | all | 14 | 173 | 0.081 | 0.094 |
| transition | formatting_aspect | quote_style | [2,4) | 0 | 9 | 0.0 |  |
| transition | formatting_aspect | quote_style | [4,9) | 5 | 41 | 0.122 |  |
| transition | formatting_aspect | quote_style | [9,22) | 2 | 49 | 0.041 |  |
| transition | formatting_aspect | quote_style | [22,inf) | 1 | 74 | 0.014 |  |
| transition | formatting_aspect | quote_style | all | 8 | 173 | 0.046 | 0.061 |
| transition | formatting_aspect | spacing_within_lines | [2,4) | 4 | 9 | 0.444 |  |
| transition | formatting_aspect | spacing_within_lines | [4,9) | 1 | 41 | 0.024 |  |
| transition | formatting_aspect | spacing_within_lines | [9,22) | 1 | 49 | 0.02 |  |
| transition | formatting_aspect | spacing_within_lines | [22,inf) | 7 | 74 | 0.095 |  |
| transition | formatting_aspect | spacing_within_lines | all | 13 | 173 | 0.075 | 0.073 |
| transition | formatting_aspect | trailing_whitespace | [2,4) | 2 | 9 | 0.222 |  |
| transition | formatting_aspect | trailing_whitespace | [4,9) | 8 | 41 | 0.195 |  |
| transition | formatting_aspect | trailing_whitespace | [9,22) | 9 | 49 | 0.184 |  |
| transition | formatting_aspect | trailing_whitespace | [22,inf) | 9 | 74 | 0.122 |  |
| transition | formatting_aspect | trailing_whitespace | all | 28 | 173 | 0.162 | 0.182 |

### reversals

| kind | links_per_trajectory | n_trajectories |
|---|---|---|
| rollback | 0 | 6 |
| rollback | 1 | 11 |
| rollback | 2 | 3 |
| rollback | 3 | 1 |
| context_return | 0 | 15 |
| context_return | 1 | 5 |
| context_return | 3 | 1 |

### boundary_features

| boundary_label | feature | n | mean | p10 | p25 | p50 | p75 | p90 |
|---|---|---|---|---|---|---|---|---|
| context_switch | gap_s | 32 | 309877.0 | 22.2 | 40.25 | 187.0 | 2065.25 | 306744.6 |
| context_switch | normalized_churn | 32 | 0.222 | 0.026 | 0.048 | 0.099 | 0.287 | 0.629 |
| context_switch | char_similarity | 32 | 0.842 | 0.551 | 0.718 | 0.943 | 0.985 | 0.992 |
| context_switch | fmt_trailing_substantive_line_work | 32 | 47.812 | 2.0 | 4.75 | 11.0 | 37.5 | 124.6 |
| context_switch | fmt_intraline_substantive_line_work | 32 | 47.75 | 2.0 | 4.75 | 11.0 | 37.5 | 124.6 |
| context_switch | fmt_all_ws_substantive_line_work | 32 | 41.594 | 2.0 | 3.0 | 10.0 | 35.0 | 106.0 |
| context_switch | restores_earlier | 32 | 0.0 |  |  |  |  |  |
| none | gap_s | 129 | 4143.659 | 12.0 | 21.0 | 39.0 | 143.0 | 476.8 |
| none | normalized_churn | 129 | 0.081 | 0.013 | 0.027 | 0.045 | 0.101 | 0.193 |
| none | char_similarity | 129 | 0.953 | 0.864 | 0.951 | 0.986 | 0.996 | 0.999 |
| none | fmt_trailing_substantive_line_work | 129 | 12.0 | 2.0 | 2.0 | 4.0 | 9.0 | 23.2 |
| none | fmt_intraline_substantive_line_work | 129 | 11.969 | 2.0 | 2.0 | 4.0 | 9.0 | 23.2 |
| none | fmt_all_ws_substantive_line_work | 129 | 10.279 | 1.0 | 2.0 | 4.0 | 7.0 | 22.2 |
| none | restores_earlier | 129 | 0.0 |  |  |  |  |  |
| phase_boundary | gap_s | 12 | 35457.083 | 13.3 | 17.5 | 72.5 | 118.0 | 1804.0 |
| phase_boundary | normalized_churn | 12 | 0.097 | 0.014 | 0.024 | 0.065 | 0.112 | 0.247 |
| phase_boundary | char_similarity | 12 | 0.93 | 0.853 | 0.904 | 0.948 | 0.991 | 0.996 |
| phase_boundary | fmt_trailing_substantive_line_work | 12 | 31.667 | 2.0 | 2.0 | 4.0 | 21.0 | 83.4 |
| phase_boundary | fmt_intraline_substantive_line_work | 12 | 31.667 | 2.0 | 2.0 | 4.0 | 21.0 | 83.4 |
| phase_boundary | fmt_all_ws_substantive_line_work | 12 | 27.75 | 2.0 | 2.0 | 3.5 | 19.5 | 68.4 |
| phase_boundary | restores_earlier | 12 | 0.0 |  |  |  |  |  |

### formatting_rules

| rule | stratum | n_transitions | both | rule_only | llm_only | neither |
|---|---|---|---|---|---|---|
| fmt_trailing | [2,4) | 9 | 0 | 0 | 3 | 6 |
| fmt_trailing | [4,9) | 41 | 0 | 0 | 1 | 40 |
| fmt_trailing | [9,22) | 49 | 0 | 0 | 2 | 47 |
| fmt_trailing | [22,inf) | 73 | 0 | 0 | 6 | 67 |
| fmt_trailing | all | 172 | 0 | 0 | 12 | 160 |
| fmt_intraline | [2,4) | 9 | 1 | 0 | 2 | 6 |
| fmt_intraline | [4,9) | 41 | 0 | 0 | 1 | 40 |
| fmt_intraline | [9,22) | 49 | 0 | 0 | 2 | 47 |
| fmt_intraline | [22,inf) | 73 | 0 | 0 | 6 | 67 |
| fmt_intraline | all | 172 | 1 | 0 | 11 | 160 |
| fmt_all_ws | [2,4) | 9 | 2 | 0 | 1 | 6 |
| fmt_all_ws | [4,9) | 41 | 1 | 0 | 0 | 40 |
| fmt_all_ws | [9,22) | 49 | 2 | 0 | 0 | 47 |
| fmt_all_ws | [22,inf) | 73 | 2 | 0 | 4 | 67 |
| fmt_all_ws | all | 172 | 7 | 0 | 5 | 160 |

### formatting_aspects

| aspect | n_assigned | n_transitions_with_change |
|---|---|---|
| blank_lines | 48 | 172 |
| comments_only | 6 | 172 |
| import_order | 1 | 172 |
| indentation | 11 | 172 |
| line_endings | 3 | 172 |
| line_wrapping | 8 | 172 |
| other | 14 | 172 |
| quote_style | 8 | 172 |
| spacing_within_lines | 13 | 172 |
| trailing_whitespace | 28 | 172 |

### outcome_relations

| provisional_relation | n | denominator | share | weighted_share |
|---|---|---|---|---|
| diverges | 26 | 43 | 0.605 | 0.621 |
| matches_earlier_snapshot | 4 | 43 | 0.093 | 0.104 |
| other | 13 | 43 | 0.302 | 0.275 |
| no_entry | 0 | 43 | 0.0 | 0.0 |

### recommendation_actions

| provisional_action | n_recommendations | n_groups_with_action | denominator_groups |
|---|---|---|---|
| collapse_redundant | 4 | 4 | 21 |
| exclude_snapshots | 4 | 4 | 21 |
| flag_only | 33 | 21 | 21 |
| link_episodes | 3 | 3 | 21 |
| other | 3 | 3 | 21 |
| split_at | 9 | 9 | 21 |

### uncertainty

| table | confidence | n | share |
|---|---|---|---|
| contexts | high | 36 | 0.766 |
| contexts | medium | 11 | 0.234 |
| segments | high | 41 | 0.631 |
| segments | low | 1 | 0.015 |
| segments | medium | 23 | 0.354 |
| links | high | 161 | 0.735 |
| links | low | 6 | 0.027 |
| links | medium | 52 | 0.237 |
| annotations | high | 467 | 0.732 |
| annotations | low | 11 | 0.017 |
| annotations | medium | 160 | 0.251 |
| recommendations | high | 22 | 0.393 |
| recommendations | low | 3 | 0.054 |
| recommendations | medium | 31 | 0.554 |
| annotations | uncertain_tag | 3 | 0.009 |

### cost_summary

| metric | value |
|---|---|
| calls | 23.0 |
| calls_invalid_output | 2.0 |
| calls_max_tokens | 0.0 |
| calls_ok | 21.0 |
| calls_refusal | 0.0 |
| calls_api_error | 0.0 |
| input_tokens | 588159.0 |
| output_tokens | 129085.0 |
| cost_usd | 4.934 |
| latency_p50 | 43.796 |
| latency_p90 | 86.231 |
| latency_max | 111.203 |

## LLM interpretation (synthesis_v1)

The sections below are the synthesis model's interpretation of the tables above. They are hypotheses to check against the tables and the per-trajectory reports, not measurements.

### Patterns

Observations first. In the tag_frequencies table, the quality flags outcome_mismatch and missing_context are assigned to every labeled group in every stratum. In the outcome_relations table, diverges is the dominant provisional relation, other is second, and matches_earlier_snapshot is rare. The free-text outcome descriptions agree with this. Almost every outcome variant is described as one of these: a near-copy of the earliest snapshot with a small garble; an unrecorded intermediate state; a hybrid of two snapshots; a malformed completion; or content from another file. The same variant is often attached to every snapshot in the trajectory, including late ones that differ heavily from it. The sampled rows of the validation_summary table show that most sampled groups have no AI completion row (V_NO_AI_COMPLETION). Every row has an edit timestamp later than its outcome timestamp (V_EDIT_AFTER_OUTCOME). This suggests outcomes are attached per group or per row, not per completion event, and are stale with respect to later edits. A second recurring pattern is that several trajectories mix different files or projects under one group: 00d19c68, 05314434, 126b204b, 8e51e368 and db20e49a, and possibly 2e62feb1. These appear as context_switch boundaries. In the boundary_features table, context_switch boundaries have lower median char_similarity, higher normalized_churn, much longer gaps and more substantive line work than unlabeled transitions. Phase_boundary transitions sit between the two. Third, in the tag_frequencies table, incomplete_edit, behavior_change and functional_addition are the most common transition behaviors, and suspected_truncation is flagged in a majority of groups. The summaries repeatedly describe mid-typing states, unterminated strings and tail-cut captures. Fourth, redaction-placeholder inconsistencies recur across trajectories: literal values in some snapshots and placeholders in others. This appears in 1d92224f, 4847ff8c, 95e23283, b745a2e6, bd8daab3, dc6983e3 and 35b7b472. Fifth, rollback links are common in the reversals table, yet the boundary_features table reports restores_earlier as always zero. The labeled rollbacks are therefore partial or near reversions, not exact restorations. Sixth, the formatting_aspects table is dominated by blank_lines and trailing_whitespace. Whitespace-only lines left behind after deletions are a recurring note.

### Exceptions

61ee42d1 is a trajectory with no executable change at all. It only adjusts spacing inside a comment and blank lines, so it is a formatting-only or prompting episode, not coding progress. 99654388 touches a single import line through quote fiddling and a stray package insertion. Its quote_style changes are substantive breakage, not formatting. 85322cff, e849ab8f and 20addb62 are coherent single-context trajectories with no file mixing; their only defect is the outcome reference. In the tag_frequencies table, ordering_ambiguity appears only in the longest stratum, which corresponds to 9ea7fedc, where two snapshots are described as identical and simultaneous. The formatting_only behavior share is noticeably higher in the shortest stratum than in the middle strata. The shortest stratum is also the only one where exploratory_deviation is uncommon. Steady_progression reaches every group in the two longest strata. Within-file context switches in 35b7b472 and c5d7b583 are sub-task shifts inside one file, unlike the cross-file switches elsewhere. bd8daab3 has a low-confidence final phase in which a large shrink could be truncation or a real deletion. Some outcomes do partly match: 9ea7fedc has a variant nearly identical to a recorded snapshot, but it is carried by the following snapshot, which has already deleted that content.

### Uncertainty and coverage

The coverage table shows that only a very small sample of eligible groups was labeled in each stratum. A large share of the longest strata was dropped as too long, so long trajectories are both under-sampled and filtered toward their shorter members. Some calls returned invalid output, and the cost_summary table confirms these as invalid_output calls, not refusals. Per-stratum shares in tag_frequencies therefore rest on very few groups, and the longest strata have the fewest. The weighted and unweighted shares are broadly similar, which suggests reweighting does not change the direction of the conclusions. The validation_summary table shows few hard errors: a single ID conflict in the full population and none in the sample. Several warnings are large, though: cross-group edit IDs (V_ID_CROSS_GROUP), edit snippets not contained in the full file (V_SNIPPET_EDIT), and outcome snippets not contained in the outcome file (V_OUTCOME_ROW). Universal edit-after-outcome timestamps and syntax not being checked further limit how outcome pairing and malformed states can be verified deterministically. In the uncertainty table, contexts, links and annotations are mostly high confidence. Segments are less certain. Recommendations are mostly medium confidence, so the suggested actions should be treated as tentative. The universal missing_context and outcome_mismatch flags may partly reflect the labeling prompt's expectations, and they should be checked against a deterministic outcome-to-snapshot similarity measure.

### Implications for segmentation

Cross-file mixing is the clearest reason to split. Low char_similarity combined with high normalized_churn and a long gap, as profiled for context_switch in the boundary_features table, is a candidate deterministic trigger for a file-change split. The context_switch distributions still overlap with unlabeled transitions, however: the median similarity of context_switch boundaries is high. A threshold on similarity alone would therefore miss within-file context switches, which is acceptable, and could also misfire on large single-file rewrites such as the bulk localization step in 35b7b472. Within-file context switches (35b7b472, c5d7b583, 9ea7fedc, 05314434 after its return to the main class) should usually not end an episode. They are better handled as interleaved phases linked into one line of work, which the link_episodes recommendations and the context_return links support. Phase_boundary transitions look like unlabeled transitions on every deterministic feature in the boundary_features table, so intent-level phases cannot be recovered from these measures. The segment_sizes table shows that phases are short, typically a handful of snapshots, and that single-snapshot phases are common, mostly from foreign-file snapshots. Single-snapshot segments created by file mixing (126b204b, 8e51e368, 00d19c68) should probably be split off into their own trajectories or dropped.

### Implications for resampling and normalization

For resampling, the summaries repeatedly recommend collapsing character-level typing runs into completed token states (c5d7b583, bd8daab3), and merging identical simultaneous snapshots (9ea7fedc, consistent with the V_TS_TIE warning). Truncated captures (35b7b472, 7e90022b, 8e51e368, bd8daab3) should be excluded or marked so their missing tails are not read as deletions. The frequency of suspected_truncation in the tag_frequencies table makes a deterministic truncation check worthwhile. Mid-edit syntactically broken states should be kept for process analysis but marked as non-targets. Because syntax is not checked (V_SYNTAX_NOT_CHECKED), adding a syntax measure would help. For normalization, the formatting_aspects table points to whitespace-only lines, trailing whitespace, blank-line runs and final-newline changes as the main noise to strip before diffing. Redaction placeholders should be normalized to a single token across snapshots, because literal-versus-placeholder swaps are being read as edits (1d92224f, 95e23283, b745a2e6). Quote style and indentation should not be normalized blindly. In 99654388 quote changes break the code, and in 7e90022b indentation changes the meaning of a Python except clause. Semicolons and trailing commas, which fall under the other aspect, are borderline and could be normalized only for languages where they are optional.

### Formatting-rule evidence

The formatting_rules table shows that none of the three rules ever fires on a transition the labeling model did not call formatting_only: rule_only is empty for all of them. The rules are therefore conservative, and their disagreement is entirely missed cases. fmt_trailing never agrees with a formatting_only label; every llm formatting_only transition falls in llm_only. fmt_intraline agrees in only one case, in the shortest stratum, and is otherwise the same as fmt_trailing. fmt_all_ws agrees best: it catches the formatting_only labels in the middle strata entirely and part of them elsewhere, but still leaves llm_only cases in the shortest and especially the longest stratum. The formatting_aspects table suggests why. Besides whitespace aspects (blank_lines, trailing_whitespace, spacing_within_lines, indentation), the labels include comments_only, quote_style, line_wrapping and other changes such as added semicolons or trailing commas. No whitespace-based rule can detect these. 61ee42d1, for example, is formatting-only by the labeling model's reading but includes comment text spacing, and the bulk-edit transitions in 35b7b472 mix in trailing commas. The denominators in formatting_rules and tag_frequencies differ slightly, so one transition was not scored by the rules. Interpretation: fmt_all_ws is the best base rule. Extending it to ignore comment-only changes and optional punctuation would likely close much of the remaining gap. The labeling model's formatting aspects are also attached to many transitions that are not formatting_only, describing incidental whitespace alongside substantive edits.

### Proposed outcome-relation labels

| name | definition | example_group_ids |
|---|---|---|
| near_copy_of_initial_state | The outcome reproduces the first or earliest snapshot, possibly with a small garble, and carries none of the later edits, yet it is attached to later snapshots. | 00d19c68-217b-4039-bc38-df8a8225ff84; 4847ff8c-e025-4da4-a006-7c04540c3df4; 95e23283-b46b-4daf-8cde-2efddd1f5480; c5d7b583-e005-48a2-9753-12860f123d63; dc6983e3-10b7-47f2-bb8e-7cbeb9b0c900; e849ab8f-06f2-4e46-b831-75e601c17bad |
| matches_snapshot_misattached | The outcome matches a specific recorded snapshot closely, but it is carried by a different snapshot, typically a later one, or one from another file. | 9ea7fedc-1361-4473-83fa-f38f9f53d441; 126b204b-ec33-4eb1-9023-7a2550e907b7 |
| unrecorded_intermediate_state | The outcome equals a plausible state between two consecutive recorded snapshots that was never captured itself. | 9ea7fedc-1361-4473-83fa-f38f9f53d441; 35b7b472-a884-4507-b5f7-12a37dafac67 |
| hybrid_of_snapshots | The outcome splices features of two or more recorded states, for example the indentation of one and the body of another, so that it matches none of them exactly. | 7e90022b-0d20-4bae-870e-3860f3f9988c; b745a2e6-a5fa-4afe-8cb9-63e17931ea54; 4847ff8c-e025-4da4-a006-7c04540c3df4 |
| garbled_completion | The outcome is malformed: duplicated lines, stray brackets or quotes, merged identifiers or truncated blocks. It reads like a broken model completion, not a file state. | 61ee42d1-60b9-43e0-9fba-0da35abd577b; 1d92224f-4fa2-4808-896f-c77b1099f54e; 35b7b472-a884-4507-b5f7-12a37dafac67; 20addb62-9a43-4746-9935-c7251bce9617 |
| alternative_or_older_version | The outcome is a coherent version of the same file that the developer never adopted, either an older stage or an alternative fix, and it shares the structure but not the recorded edits. | 85322cff-7480-4b96-9186-e545fe8d4630; 99654388-eae1-48bd-a26d-4f859dcf7d4a; 8e51e368-ede4-43c8-9c96-ff067ca32c2b; 20addb62-9a43-4746-9935-c7251bce9617 |
| unrelated_or_sibling_file | The outcome belongs to a different file, such as an unrelated controller or a sibling class derived from the same code, and does not describe the snapshots that carry it. | 126b204b-ec33-4eb1-9023-7a2550e907b7; 05314434-3a1e-4ff7-a5f9-c811bb837bda; db20e49a-a706-4bf6-823f-3979fb933223 |

### Proposed recommendation actions

| name | definition | example_group_ids |
|---|---|---|
| split_at_file_change | Cut the trajectory where the snapshot content switches to a different file or project, and move the foreign snapshots into their own trajectory or drop them. | 00d19c68-217b-4039-bc38-df8a8225ff84; 05314434-3a1e-4ff7-a5f9-c811bb837bda; 126b204b-ec33-4eb1-9023-7a2550e907b7; 8e51e368-ede4-43c8-9c96-ff067ca32c2b; db20e49a-a706-4bf6-823f-3979fb933223 |
| split_at_subtask | Optionally segment a single-file trajectory where the developer moves to a clearly different sub-task or bulk operation. | 4847ff8c-e025-4da4-a006-7c04540c3df4; 35b7b472-a884-4507-b5f7-12a37dafac67; c5d7b583-e005-48a2-9753-12860f123d63 |
| link_interleaved_phases | Treat non-adjacent phases on the same context as one continuing line of work across an interruption. | 05314434-3a1e-4ff7-a5f9-c811bb837bda; 35b7b472-a884-4507-b5f7-12a37dafac67; 9ea7fedc-1361-4473-83fa-f38f9f53d441 |
| collapse_typing_runs | Merge consecutive character-level or transient whitespace states into their completed token state. | c5d7b583-e005-48a2-9753-12860f123d63; bd8daab3-2706-4e40-8bf5-de04ee5a686c; 61ee42d1-60b9-43e0-9fba-0da35abd577b |
| merge_duplicate_snapshots | Merge snapshots that are identical and share a timestamp. | 9ea7fedc-1361-4473-83fa-f38f9f53d441 |
| exclude_truncated_capture | Drop or mark snapshots whose missing tail is a capture artifact, so that it is not read as a deletion. | 35b7b472-a884-4507-b5f7-12a37dafac67; 7e90022b-0d20-4bae-870e-3860f3f9988c; 8e51e368-ede4-43c8-9c96-ff067ca32c2b; bd8daab3-2706-4e40-8bf5-de04ee5a686c |
| mark_mid_edit_state | Keep syntactically broken or half-typed snapshots for process analysis, but mark them as non-targets. Exclude them where they are pure noise. | 00d19c68-217b-4039-bc38-df8a8225ff84; 7e90022b-0d20-4bae-870e-3860f3f9988c; db20e49a-a706-4bf6-823f-3979fb933223; 99654388-eae1-48bd-a26d-4f859dcf7d4a; 95e23283-b46b-4daf-8cde-2efddd1f5480 |
| reject_outcome_reference | Mark outcome variants as unusable completion targets for the snapshots carrying them, or restrict them to the single snapshot they actually fit. | 85322cff-7480-4b96-9186-e545fe8d4630; e849ab8f-06f2-4e46-b831-75e601c17bad; 1d92224f-4fa2-4808-896f-c77b1099f54e; 126b204b-ec33-4eb1-9023-7a2550e907b7 |
| normalize_redaction | Make redaction placeholders consistent across snapshots and outcomes, and do not count placeholder swaps as edits. | 1d92224f-4fa2-4808-896f-c77b1099f54e; 95e23283-b46b-4daf-8cde-2efddd1f5480; b745a2e6-a5fa-4afe-8cb9-63e17931ea54; 4847ff8c-e025-4da4-a006-7c04540c3df4 |
| privacy_review | Route the trajectory for manual privacy review because unredacted credentials or personal identifiers remain in the file text. | bd8daab3-2706-4e40-8bf5-de04ee5a686c; dc6983e3-10b7-47f2-bb8e-7cbeb9b0c900 |

### Trajectories to review

| group_id | file_key | reason | local_report |
|---|---|---|---|
| 9ea7fedc-1361-4473-83fa-f38f9f53d441 | g_2910c918d75c6882 | Representative of long trajectories. It shows nearly every outcome-relation case (initial-state copy, unrecorded intermediate, misattached match, hybrid). It also contains the only ordering ambiguity, from duplicate simultaneous snapshots. | outputs/llm-trajectory-analysis/run_0001/reports/g_2910c918d75c6882.md |
| 05314434-3a1e-4ff7-a5f9-c811bb837bda | g_701d135ef9d9728e | Representative of cross-file mixing, with a return to the main file and a sibling-file outcome. Useful for testing split versus link decisions. | outputs/llm-trajectory-analysis/run_0001/reports/g_701d135ef9d9728e.md |
| 35b7b472-a884-4507-b5f7-12a37dafac67 | g_1a79c397cb42a454 | Representative of within-file interleaved contexts, plus a bulk step and truncation. Ambiguous whether the bulk localization step should be a separate episode. | outputs/llm-trajectory-analysis/run_0001/reports/g_1a79c397cb42a454.md |
| 61ee42d1-60b9-43e0-9fba-0da35abd577b | g_8d9e199e948c8edb | Ambiguous formatting case. The trajectory consists only of comment spacing and blank-line edits, which are relevant to how formatting_only and the formatting rules should treat comment text. | outputs/llm-trajectory-analysis/run_0001/reports/g_8d9e199e948c8edb.md |
| 99654388-eae1-48bd-a26d-4f859dcf7d4a | g_f7fab12133328809 | Ambiguous. Quote-style changes here are substantive breakage, not formatting, so they test whether quote normalization is safe. | outputs/llm-trajectory-analysis/run_0001/reports/g_f7fab12133328809.md |
| bd8daab3-2706-4e40-8bf5-de04ee5a686c | g_89c8435a1fe464ee | Ambiguous. A low-confidence final phase could be truncation or a real deletion, and privacy issues are flagged. | outputs/llm-trajectory-analysis/run_0001/reports/g_89c8435a1fe464ee.md |
| 2e62feb1-a763-43f9-a12e-f3886e1fc35e | g_f438312afd901074 | Ambiguous. It is unclear whether the first snapshot is a different notebook version or the same file being retargeted. | outputs/llm-trajectory-analysis/run_0001/reports/g_f438312afd901074.md |
| 7e90022b-0d20-4bae-870e-3860f3f9988c | g_8601c2b1ba729194 | Representative of a hybrid outcome. Indentation changes carry meaning here, which argues against normalizing indentation. | outputs/llm-trajectory-analysis/run_0001/reports/g_8601c2b1ba729194.md |

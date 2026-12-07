# Cross-trajectory report: run_0002

Pilot: 1.5% stratified sample, trajectory_v1, Opus 5.5 at high effort

Model: claude-opus-5-5 (effort high). Prompts: trajectory_v1 (d96f13e16259), synthesis_v1 (77935e06f4f8).

Per-trajectory reports are local files in the raw run folder; they are not committed.

## Statistics

### coverage

| stratum | n_groups | dropped_too_few_snapshots | dropped_too_long | dropped_validation_error | n_eligible | n_sampled | n_invalid_output | n_max_tokens | n_ok | n_refusal | n_api_error | n_not_attempted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| below_min | 988 | 988 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| [2,4) | 1446 | 0 | 4 | 0 | 1442 | 22 | 0 | 0 | 22 | 0 | 0 | 0 |
| [4,9) | 1682 | 0 | 127 | 0 | 1555 | 23 | 0 | 0 | 23 | 0 | 0 | 0 |
| [9,22) | 1162 | 0 | 408 | 0 | 754 | 11 | 1 | 0 | 10 | 0 | 0 | 0 |
| [22,inf) | 553 | 0 | 408 | 1 | 145 | 5 | 0 | 0 | 5 | 0 | 0 | 0 |
| all | 5831 | 988 | 947 | 1 | 3896 | 61 | 1 | 0 | 60 | 0 | 0 | 0 |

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
| sampled | V_ID_MISSING | error | outcome_completion_id or edit_completion_id is null, empty or a placeholder | rows | 446 | 0 | 0.0 |
| sampled | V_TS_UNPARSEABLE | error | edit_timestamp is null or does not parse in the detected representation | rows | 446 | 0 | 0.0 |
| sampled | V_TS_MIXED_REPR | error | timestamps mix representations (s and ms, or zone-aware and naive) | dataset | 1 | 0 | 0.0 |
| sampled | V_CODE_MISSING | error | edit_full_file is null (an empty string is a valid empty file) | rows | 446 | 0 | 0.0 |
| sampled | V_BOOL_UNPARSEABLE | error | is_outcome is not in {True, False, "true", "false", "True", "False", 0, 1} | rows | 446 | 0 | 0.0 |
| sampled | V_ID_CONFLICT | error | rows share an edit_completion_id but differ in content | groups | 61 | 0 | 0.0 |
| sampled | V_ID_DUPLICATE | warning | rows share an edit_completion_id and are identical | groups | 61 | 0 | 0.0 |
| sampled | V_ID_CROSS_GROUP | warning | an edit_completion_id appears in more than one group | rows | 446 | 187 | 0.419 |
| sampled | V_TS_TIE | warning | snapshots share an edit_timestamp | groups | 61 | 7 | 0.115 |
| sampled | V_META_USER | warning | more than one distinct user_id | groups | 61 | 0 | 0.0 |
| sampled | V_META_MODEL | warning | more than one distinct model | groups | 61 | 0 | 0.0 |
| sampled | V_SNIPPET_EDIT | warning | edit_snippet or edit_full_snippet is not contained verbatim in edit_full_file | rows | 446 | 79 | 0.177 |
| sampled | V_OUTCOME_ROW | warning | outcome_snippet or outcome_full_snippet is not contained in the same row's outcome_full_file | rows | 446 | 168 | 0.377 |
| sampled | V_NO_AI_COMPLETION | info | no row has is_outcome = True | groups | 61 | 25 | 0.41 |
| sampled | V_EDIT_AFTER_OUTCOME | info | edit_timestamp is later than outcome_timestamp | rows | 446 | 446 | 1.0 |
| sampled | V_SYNTAX_NOT_CHECKED | info | syntax status is not measured in v1 | dataset | 1 | 1 | 1.0 |

### segment_sizes

| measure | value | n |
|---|---|---|
| phases_per_trajectory | 1 | 13 |
| phases_per_trajectory | 2 | 21 |
| phases_per_trajectory | 3 | 10 |
| phases_per_trajectory | 4 | 9 |
| phases_per_trajectory | 5 | 4 |
| phases_per_trajectory | 6 | 2 |
| phases_per_trajectory | 7 | 1 |
| snapshots_per_phase | 1 | 17 |
| snapshots_per_phase | 2 | 72 |
| snapshots_per_phase | 3 | 33 |
| snapshots_per_phase | 4 | 12 |
| snapshots_per_phase | 5 | 13 |
| snapshots_per_phase | 6 | 4 |
| snapshots_per_phase | 7 | 2 |
| snapshots_per_phase | 8 | 3 |
| snapshots_per_phase | 9 | 3 |
| snapshots_per_phase | 11 | 1 |

### tag_frequencies

| scope | tag_kind | tag | stratum | n_assigned | denominator | share | weighted_share |
|---|---|---|---|---|---|---|---|
| group | episode | exploratory_deviation | [2,4) | 6 | 22 | 0.273 |  |
| group | episode | exploratory_deviation | [4,9) | 11 | 23 | 0.478 |  |
| group | episode | exploratory_deviation | [9,22) | 10 | 10 | 1.0 |  |
| group | episode | exploratory_deviation | [22,inf) | 5 | 5 | 1.0 |  |
| group | episode | exploratory_deviation | all | 32 | 60 | 0.533 | 0.523 |
| group | episode | mixed_context | [2,4) | 5 | 22 | 0.227 |  |
| group | episode | mixed_context | [4,9) | 11 | 23 | 0.478 |  |
| group | episode | mixed_context | [9,22) | 4 | 10 | 0.4 |  |
| group | episode | mixed_context | [22,inf) | 1 | 5 | 0.2 |  |
| group | episode | mixed_context | all | 21 | 60 | 0.35 | 0.36 |
| group | episode | steady_progression | [2,4) | 16 | 22 | 0.727 |  |
| group | episode | steady_progression | [4,9) | 22 | 23 | 0.957 |  |
| group | episode | steady_progression | [9,22) | 9 | 10 | 0.9 |  |
| group | episode | steady_progression | [22,inf) | 5 | 5 | 1.0 |  |
| group | episode | steady_progression | all | 52 | 60 | 0.867 | 0.862 |
| group | quality_flag | missing_context | [2,4) | 21 | 22 | 0.955 |  |
| group | quality_flag | missing_context | [4,9) | 21 | 23 | 0.913 |  |
| group | quality_flag | missing_context | [9,22) | 10 | 10 | 1.0 |  |
| group | quality_flag | missing_context | [22,inf) | 5 | 5 | 1.0 |  |
| group | quality_flag | missing_context | all | 57 | 60 | 0.95 | 0.948 |
| group | quality_flag | ordering_ambiguity | [2,4) | 0 | 22 | 0.0 |  |
| group | quality_flag | ordering_ambiguity | [4,9) | 2 | 23 | 0.087 |  |
| group | quality_flag | ordering_ambiguity | [9,22) | 3 | 10 | 0.3 |  |
| group | quality_flag | ordering_ambiguity | [22,inf) | 1 | 5 | 0.2 |  |
| group | quality_flag | ordering_ambiguity | all | 6 | 60 | 0.1 | 0.1 |
| group | quality_flag | outcome_mismatch | [2,4) | 22 | 22 | 1.0 |  |
| group | quality_flag | outcome_mismatch | [4,9) | 23 | 23 | 1.0 |  |
| group | quality_flag | outcome_mismatch | [9,22) | 10 | 10 | 1.0 |  |
| group | quality_flag | outcome_mismatch | [22,inf) | 5 | 5 | 1.0 |  |
| group | quality_flag | outcome_mismatch | all | 60 | 60 | 1.0 | 1.0 |
| group | quality_flag | suspected_truncation | [2,4) | 16 | 22 | 0.727 |  |
| group | quality_flag | suspected_truncation | [4,9) | 17 | 23 | 0.739 |  |
| group | quality_flag | suspected_truncation | [9,22) | 8 | 10 | 0.8 |  |
| group | quality_flag | suspected_truncation | [22,inf) | 5 | 5 | 1.0 |  |
| group | quality_flag | suspected_truncation | all | 46 | 60 | 0.767 | 0.756 |
| outcome_variant | outcome_relation | diverges | [2,4) | 22 | 28 | 0.786 |  |
| outcome_variant | outcome_relation | diverges | [4,9) | 25 | 44 | 0.568 |  |
| outcome_variant | outcome_relation | diverges | [9,22) | 13 | 25 | 0.52 |  |
| outcome_variant | outcome_relation | diverges | [22,inf) | 12 | 17 | 0.706 |  |
| outcome_variant | outcome_relation | diverges | all | 72 | 114 | 0.632 | 0.621 |
| outcome_variant | outcome_relation | extends_final | [2,4) | 1 | 28 | 0.036 |  |
| outcome_variant | outcome_relation | extends_final | [4,9) | 0 | 44 | 0.0 |  |
| outcome_variant | outcome_relation | extends_final | [9,22) | 0 | 25 | 0.0 |  |
| outcome_variant | outcome_relation | extends_final | [22,inf) | 0 | 17 | 0.0 |  |
| outcome_variant | outcome_relation | extends_final | all | 1 | 114 | 0.009 | 0.009 |
| outcome_variant | outcome_relation | matches_earlier_snapshot | [2,4) | 2 | 28 | 0.071 |  |
| outcome_variant | outcome_relation | matches_earlier_snapshot | [4,9) | 4 | 44 | 0.091 |  |
| outcome_variant | outcome_relation | matches_earlier_snapshot | [9,22) | 4 | 25 | 0.16 |  |
| outcome_variant | outcome_relation | matches_earlier_snapshot | [22,inf) | 0 | 17 | 0.0 |  |
| outcome_variant | outcome_relation | matches_earlier_snapshot | all | 10 | 114 | 0.088 | 0.098 |
| outcome_variant | outcome_relation | other | [2,4) | 3 | 28 | 0.107 |  |
| outcome_variant | outcome_relation | other | [4,9) | 15 | 44 | 0.341 |  |
| outcome_variant | outcome_relation | other | [9,22) | 8 | 25 | 0.32 |  |
| outcome_variant | outcome_relation | other | [22,inf) | 5 | 17 | 0.294 |  |
| outcome_variant | outcome_relation | other | all | 31 | 114 | 0.272 | 0.273 |
| transition | behavior | behavior_change | [2,4) | 20 | 33 | 0.606 |  |
| transition | behavior | behavior_change | [4,9) | 73 | 103 | 0.709 |  |
| transition | behavior | behavior_change | [9,22) | 75 | 117 | 0.641 |  |
| transition | behavior | behavior_change | [22,inf) | 59 | 123 | 0.48 |  |
| transition | behavior | behavior_change | all | 227 | 376 | 0.604 | 0.633 |
| transition | behavior | context_return | [2,4) | 0 | 33 | 0.0 |  |
| transition | behavior | context_return | [4,9) | 8 | 103 | 0.078 |  |
| transition | behavior | context_return | [9,22) | 7 | 117 | 0.06 |  |
| transition | behavior | context_return | [22,inf) | 3 | 123 | 0.024 |  |
| transition | behavior | context_return | all | 18 | 376 | 0.048 | 0.054 |
| transition | behavior | context_switch | [2,4) | 8 | 33 | 0.242 |  |
| transition | behavior | context_switch | [4,9) | 22 | 103 | 0.214 |  |
| transition | behavior | context_switch | [9,22) | 13 | 117 | 0.111 |  |
| transition | behavior | context_switch | [22,inf) | 10 | 123 | 0.081 |  |
| transition | behavior | context_switch | all | 53 | 376 | 0.141 | 0.153 |
| transition | behavior | formatting_only | [2,4) | 3 | 33 | 0.091 |  |
| transition | behavior | formatting_only | [4,9) | 7 | 103 | 0.068 |  |
| transition | behavior | formatting_only | [9,22) | 6 | 117 | 0.051 |  |
| transition | behavior | formatting_only | [22,inf) | 10 | 123 | 0.081 |  |
| transition | behavior | formatting_only | all | 26 | 376 | 0.069 | 0.066 |
| transition | behavior | functional_addition | [2,4) | 16 | 33 | 0.485 |  |
| transition | behavior | functional_addition | [4,9) | 42 | 103 | 0.408 |  |
| transition | behavior | functional_addition | [9,22) | 39 | 117 | 0.333 |  |
| transition | behavior | functional_addition | [22,inf) | 40 | 123 | 0.325 |  |
| transition | behavior | functional_addition | all | 137 | 376 | 0.364 | 0.371 |
| transition | behavior | incomplete_edit | [2,4) | 20 | 33 | 0.606 |  |
| transition | behavior | incomplete_edit | [4,9) | 60 | 103 | 0.583 |  |
| transition | behavior | incomplete_edit | [9,22) | 54 | 117 | 0.462 |  |
| transition | behavior | incomplete_edit | [22,inf) | 61 | 123 | 0.496 |  |
| transition | behavior | incomplete_edit | all | 195 | 376 | 0.519 | 0.521 |
| transition | behavior | no_change | [2,4) | 0 | 33 | 0.0 |  |
| transition | behavior | no_change | [4,9) | 2 | 103 | 0.019 |  |
| transition | behavior | no_change | [9,22) | 6 | 117 | 0.051 |  |
| transition | behavior | no_change | [22,inf) | 3 | 123 | 0.024 |  |
| transition | behavior | no_change | all | 11 | 376 | 0.029 | 0.031 |
| transition | behavior | refactor | [2,4) | 2 | 33 | 0.061 |  |
| transition | behavior | refactor | [4,9) | 4 | 103 | 0.039 |  |
| transition | behavior | refactor | [9,22) | 4 | 117 | 0.034 |  |
| transition | behavior | refactor | [22,inf) | 16 | 123 | 0.13 |  |
| transition | behavior | refactor | all | 26 | 376 | 0.069 | 0.054 |
| transition | behavior | rollback | [2,4) | 7 | 33 | 0.212 |  |
| transition | behavior | rollback | [4,9) | 16 | 103 | 0.155 |  |
| transition | behavior | rollback | [9,22) | 13 | 117 | 0.111 |  |
| transition | behavior | rollback | [22,inf) | 19 | 123 | 0.154 |  |
| transition | behavior | rollback | all | 55 | 376 | 0.146 | 0.143 |
| transition | behavior | uncertain | [2,4) | 1 | 33 | 0.03 |  |
| transition | behavior | uncertain | [4,9) | 0 | 103 | 0.0 |  |
| transition | behavior | uncertain | [9,22) | 0 | 117 | 0.0 |  |
| transition | behavior | uncertain | [22,inf) | 3 | 123 | 0.024 |  |
| transition | behavior | uncertain | all | 4 | 376 | 0.011 | 0.007 |
| transition | formatting_aspect | blank_lines | [2,4) | 20 | 33 | 0.606 |  |
| transition | formatting_aspect | blank_lines | [4,9) | 47 | 103 | 0.456 |  |
| transition | formatting_aspect | blank_lines | [9,22) | 40 | 117 | 0.342 |  |
| transition | formatting_aspect | blank_lines | [22,inf) | 35 | 123 | 0.285 |  |
| transition | formatting_aspect | blank_lines | all | 142 | 376 | 0.378 | 0.396 |
| transition | formatting_aspect | comments_only | [2,4) | 3 | 33 | 0.091 |  |
| transition | formatting_aspect | comments_only | [4,9) | 9 | 103 | 0.087 |  |
| transition | formatting_aspect | comments_only | [9,22) | 20 | 117 | 0.171 |  |
| transition | formatting_aspect | comments_only | [22,inf) | 6 | 123 | 0.049 |  |
| transition | formatting_aspect | comments_only | all | 38 | 376 | 0.101 | 0.116 |
| transition | formatting_aspect | import_order | [2,4) | 2 | 33 | 0.061 |  |
| transition | formatting_aspect | import_order | [4,9) | 0 | 103 | 0.0 |  |
| transition | formatting_aspect | import_order | [9,22) | 0 | 117 | 0.0 |  |
| transition | formatting_aspect | import_order | [22,inf) | 0 | 123 | 0.0 |  |
| transition | formatting_aspect | import_order | all | 2 | 376 | 0.005 | 0.006 |
| transition | formatting_aspect | indentation | [2,4) | 4 | 33 | 0.121 |  |
| transition | formatting_aspect | indentation | [4,9) | 12 | 103 | 0.117 |  |
| transition | formatting_aspect | indentation | [9,22) | 5 | 117 | 0.043 |  |
| transition | formatting_aspect | indentation | [22,inf) | 13 | 123 | 0.106 |  |
| transition | formatting_aspect | indentation | all | 34 | 376 | 0.09 | 0.085 |
| transition | formatting_aspect | line_endings | [2,4) | 0 | 33 | 0.0 |  |
| transition | formatting_aspect | line_endings | [4,9) | 6 | 103 | 0.058 |  |
| transition | formatting_aspect | line_endings | [9,22) | 0 | 117 | 0.0 |  |
| transition | formatting_aspect | line_endings | [22,inf) | 0 | 123 | 0.0 |  |
| transition | formatting_aspect | line_endings | all | 6 | 376 | 0.016 | 0.019 |
| transition | formatting_aspect | line_wrapping | [2,4) | 2 | 33 | 0.061 |  |
| transition | formatting_aspect | line_wrapping | [4,9) | 4 | 103 | 0.039 |  |
| transition | formatting_aspect | line_wrapping | [9,22) | 3 | 117 | 0.026 |  |
| transition | formatting_aspect | line_wrapping | [22,inf) | 6 | 123 | 0.049 |  |
| transition | formatting_aspect | line_wrapping | all | 15 | 376 | 0.04 | 0.037 |
| transition | formatting_aspect | other | [2,4) | 4 | 33 | 0.121 |  |
| transition | formatting_aspect | other | [4,9) | 5 | 103 | 0.049 |  |
| transition | formatting_aspect | other | [9,22) | 1 | 117 | 0.009 |  |
| transition | formatting_aspect | other | [22,inf) | 1 | 123 | 0.008 |  |
| transition | formatting_aspect | other | all | 11 | 376 | 0.029 | 0.033 |
| transition | formatting_aspect | quote_style | [2,4) | 1 | 33 | 0.03 |  |
| transition | formatting_aspect | quote_style | [4,9) | 3 | 103 | 0.029 |  |
| transition | formatting_aspect | quote_style | [9,22) | 1 | 117 | 0.009 |  |
| transition | formatting_aspect | quote_style | [22,inf) | 0 | 123 | 0.0 |  |
| transition | formatting_aspect | quote_style | all | 5 | 376 | 0.013 | 0.016 |
| transition | formatting_aspect | spacing_within_lines | [2,4) | 2 | 33 | 0.061 |  |
| transition | formatting_aspect | spacing_within_lines | [4,9) | 4 | 103 | 0.039 |  |
| transition | formatting_aspect | spacing_within_lines | [9,22) | 4 | 117 | 0.034 |  |
| transition | formatting_aspect | spacing_within_lines | [22,inf) | 7 | 123 | 0.057 |  |
| transition | formatting_aspect | spacing_within_lines | all | 17 | 376 | 0.045 | 0.042 |
| transition | formatting_aspect | trailing_whitespace | [2,4) | 10 | 33 | 0.303 |  |
| transition | formatting_aspect | trailing_whitespace | [4,9) | 17 | 103 | 0.165 |  |
| transition | formatting_aspect | trailing_whitespace | [9,22) | 20 | 117 | 0.171 |  |
| transition | formatting_aspect | trailing_whitespace | [22,inf) | 26 | 123 | 0.211 |  |
| transition | formatting_aspect | trailing_whitespace | all | 73 | 376 | 0.194 | 0.189 |

### reversals

| kind | links_per_trajectory | n_trajectories |
|---|---|---|
| rollback | 0 | 32 |
| rollback | 1 | 17 |
| rollback | 2 | 7 |
| rollback | 3 | 4 |
| context_return | 0 | 39 |
| context_return | 1 | 19 |
| context_return | 2 | 2 |

### boundary_features

| boundary_label | feature | n | mean | p10 | p25 | p50 | p75 | p90 |
|---|---|---|---|---|---|---|---|---|
| context_switch | gap_s | 62 | 39547.548 | 15.2 | 35.5 | 138.5 | 1220.75 | 15335.4 |
| context_switch | normalized_churn | 62 | 0.16 | 0.014 | 0.037 | 0.074 | 0.18 | 0.474 |
| context_switch | char_similarity | 62 | 0.894 | 0.672 | 0.87 | 0.968 | 0.993 | 0.998 |
| context_switch | fmt_trailing_substantive_line_work | 62 | 32.435 | 2.0 | 3.0 | 6.0 | 19.75 | 121.9 |
| context_switch | fmt_intraline_substantive_line_work | 62 | 32.435 | 2.0 | 3.0 | 6.0 | 19.75 | 121.9 |
| context_switch | fmt_all_ws_substantive_line_work | 62 | 24.726 | 2.0 | 3.0 | 6.0 | 18.25 | 88.4 |
| context_switch | restores_earlier | 62 | 0.0 |  |  |  |  |  |
| none | gap_s | 275 | 7294.92 | 10.0 | 17.0 | 39.0 | 127.5 | 594.6 |
| none | normalized_churn | 275 | 0.08 | 0.008 | 0.021 | 0.047 | 0.107 | 0.214 |
| none | char_similarity | 275 | 0.954 | 0.869 | 0.955 | 0.986 | 0.996 | 0.999 |
| none | fmt_trailing_substantive_line_work | 275 | 8.567 | 1.0 | 2.0 | 4.0 | 7.0 | 17.6 |
| none | fmt_intraline_substantive_line_work | 275 | 8.56 | 1.0 | 2.0 | 4.0 | 7.0 | 17.6 |
| none | fmt_all_ws_substantive_line_work | 275 | 6.985 | 1.0 | 2.0 | 3.0 | 5.5 | 12.6 |
| none | restores_earlier | 275 | 0.0 |  |  |  |  |  |
| phase_boundary | gap_s | 39 | 31920.744 | 18.0 | 32.5 | 83.0 | 391.5 | 3199.8 |
| phase_boundary | normalized_churn | 39 | 0.143 | 0.018 | 0.05 | 0.083 | 0.218 | 0.304 |
| phase_boundary | char_similarity | 39 | 0.908 | 0.715 | 0.88 | 0.961 | 0.991 | 0.995 |
| phase_boundary | fmt_trailing_substantive_line_work | 39 | 19.718 | 2.0 | 4.0 | 6.0 | 13.5 | 56.0 |
| phase_boundary | fmt_intraline_substantive_line_work | 39 | 19.718 | 2.0 | 4.0 | 6.0 | 13.5 | 56.0 |
| phase_boundary | fmt_all_ws_substantive_line_work | 39 | 15.692 | 1.8 | 3.0 | 4.0 | 8.5 | 47.6 |
| phase_boundary | restores_earlier | 39 | 0.0 |  |  |  |  |  |

### formatting_rules

| rule | stratum | n_transitions | both | rule_only | llm_only | neither |
|---|---|---|---|---|---|---|
| fmt_trailing | [2,4) | 33 | 0 | 0 | 3 | 30 |
| fmt_trailing | [4,9) | 101 | 1 | 0 | 6 | 94 |
| fmt_trailing | [9,22) | 111 | 0 | 0 | 6 | 105 |
| fmt_trailing | [22,inf) | 120 | 1 | 0 | 9 | 110 |
| fmt_trailing | all | 365 | 2 | 0 | 24 | 339 |
| fmt_intraline | [2,4) | 33 | 0 | 0 | 3 | 30 |
| fmt_intraline | [4,9) | 101 | 1 | 0 | 6 | 94 |
| fmt_intraline | [9,22) | 111 | 0 | 0 | 6 | 105 |
| fmt_intraline | [22,inf) | 120 | 1 | 0 | 9 | 110 |
| fmt_intraline | all | 365 | 2 | 0 | 24 | 339 |
| fmt_all_ws | [2,4) | 33 | 1 | 0 | 2 | 30 |
| fmt_all_ws | [4,9) | 101 | 4 | 0 | 3 | 94 |
| fmt_all_ws | [9,22) | 111 | 2 | 0 | 4 | 105 |
| fmt_all_ws | [22,inf) | 120 | 5 | 1 | 5 | 109 |
| fmt_all_ws | all | 365 | 12 | 1 | 14 | 338 |

### formatting_aspects

| aspect | n_assigned | n_transitions_with_change |
|---|---|---|
| blank_lines | 142 | 365 |
| comments_only | 38 | 365 |
| import_order | 2 | 365 |
| indentation | 34 | 365 |
| line_endings | 6 | 365 |
| line_wrapping | 15 | 365 |
| other | 11 | 365 |
| quote_style | 5 | 365 |
| spacing_within_lines | 17 | 365 |
| trailing_whitespace | 73 | 365 |

### outcome_relations

| provisional_relation | n | denominator | share | weighted_share |
|---|---|---|---|---|
| diverges | 72 | 114 | 0.632 | 0.621 |
| extends_final | 1 | 114 | 0.009 | 0.009 |
| matches_earlier_snapshot | 10 | 114 | 0.088 | 0.098 |
| other | 31 | 114 | 0.272 | 0.273 |
| no_entry | 0 | 114 | 0.0 | 0.0 |

### recommendation_actions

| provisional_action | n_recommendations | n_groups_with_action | denominator_groups |
|---|---|---|---|
| collapse_redundant | 13 | 13 | 60 |
| exclude_snapshots | 9 | 9 | 60 |
| exclude_trajectory | 2 | 2 | 60 |
| flag_only | 99 | 60 | 60 |
| link_episodes | 2 | 2 | 60 |
| other | 11 | 11 | 60 |
| split_at | 27 | 27 | 60 |

### uncertainty

| table | confidence | n | share |
|---|---|---|---|
| contexts | high | 107 | 0.823 |
| contexts | medium | 23 | 0.177 |
| segments | high | 76 | 0.475 |
| segments | low | 4 | 0.025 |
| segments | medium | 80 | 0.5 |
| links | high | 342 | 0.702 |
| links | low | 12 | 0.025 |
| links | medium | 133 | 0.273 |
| annotations | high | 1051 | 0.669 |
| annotations | low | 37 | 0.024 |
| annotations | medium | 483 | 0.307 |
| recommendations | high | 67 | 0.411 |
| recommendations | low | 20 | 0.123 |
| recommendations | medium | 76 | 0.466 |
| annotations | uncertain_tag | 4 | 0.005 |

### cost_summary

| metric | value |
|---|---|
| calls | 61.0 |
| calls_invalid_output | 1.0 |
| calls_max_tokens | 0.0 |
| calls_ok | 60.0 |
| calls_refusal | 0.0 |
| calls_api_error | 0.0 |
| input_tokens | 1285099.0 |
| output_tokens | 330118.0 |
| cost_usd | 11.743 |
| latency_p50 | 42.344 |
| latency_p90 | 78.187 |
| latency_max | 132.343 |

## LLM interpretation (synthesis_v1)

The sections below are the synthesis model's interpretation of the tables above. They are hypotheses to check against the tables and the per-trajectory reports, not measurements.

### Patterns

Outcome pairing is the dominant problem. The tag_frequencies table shows outcome_mismatch assigned to every labeled trajectory in every stratum. In the outcome_relations table, diverges is the largest relation, followed by other, with matches_earlier_snapshot well behind and extends_final nearly absent. The free-text descriptions repeat a few shapes. The most common is an outcome that is a near-copy of the first snapshot, often with a small completion or a corruption at that snapshot's edit point, attached to every later snapshot anyway (6cc77d78, 2b5ddd38, f4e93960, aa00a65d, f1ad62f1, 44e3d5ae). Others are garbled splices with duplicated tokens, fused lines, code fences or placeholder markers (e210fde2, 9cc387ae, 7b129e19, 277df106). Some look like older versions of the file than any snapshot (ae8020ff, 4f06d274, b10d86ae), and some fit a different snapshot than the one that carries them (bb7f74f6, 801e17af, 41818a2e). The validation_summary table agrees: V_EDIT_AFTER_OUTCOME applies to every row, so each outcome predates the edits it is paired with, and V_OUTCOME_ROW affects a large share of rows. Data-quality flags are also near-universal. The tag_frequencies table shows missing_context almost everywhere and suspected_truncation in most groups. Truncated captures recur in the summaries (2317320f, 122a3482, 7e90022b, b56e936d, ae8020ff). Among transition behaviors, behavior_change, incomplete_edit and functional_addition dominate, while formatting_only, refactor and no_change are rare. Rollback and context_switch are moderately common. The reversals table shows most trajectories have no rollback link, while a minority have several. The segment_sizes table shows mostly short phases, typically of a few snapshots, with few phases per trajectory. In the boundary_features table, labeled context_switch and phase_boundary transitions have larger median gaps, higher churn and lower character similarity than unlabeled transitions. Interpretation: the snapshot sequences are broadly usable, but the recorded outcomes are mostly anchored to an early state and should not be treated as targets for later snapshots.

### Exceptions

b56e936d is the only extends_final case. Its outcome continues past the point where the first snapshot is cut off, so it is evidence about truncation rather than true extension. ae8020ff O1 is a plausible completion of the first snapshot's unfinished line that the developer then chose not to follow, which is different from corruption. 00087649 and 2b5ddd38 switch to what looks like a different file inside one trajectory, and e1fb1361 ends in snapshots that look corrupted and nearly empty. In 069cd00c, most transitions are a redaction placeholder flipping in a comment, so apparent edits are anonymization artifacts. 4847ff8c and 7d55da73 describe the same notebook, and so do the pairs 2317320f/ae8020ff, 6cc77d78/2b5ddd38 and aa00a65d/b10d86ae. This is consistent with the high V_ID_CROSS_GROUP rate in the validation_summary table and means groups are not independent. bc73dff4 contains a formatter-style reindent across the whole file, unlike the small whitespace touches elsewhere. In 801e17af and 00087649, indentation changes are semantic in Python, so not every indentation aspect is cosmetic. 7b129e19 and e21339c5 are the only trajectories where exclusion of the whole trajectory was suggested. By stratum, the tag_frequencies table shows refactor concentrated in the longest stratum and context_switch more common in short strata. exploratory_deviation appears in every sampled trajectory of the two longest strata but in a minority of the shortest.

### Uncertainty and coverage

The coverage table shows that every below_min group was dropped, that dropped_too_long removes a large part of the two longest strata, and that only a small number of groups were sampled from each stratum. The longest strata have very few labeled trajectories, so their stratum shares in tag_frequencies rest on a handful of cases. One output was invalid, in the [9,22) stratum, and one group was dropped for an ID conflict. Weighted and unweighted shares in tag_frequencies and outcome_relations are close, so stratum weighting does not change the picture. In the validation_summary table, V_TS_TIE affects a larger share of the sampled groups than of the full population, which may matter for ordering. V_NO_AI_COMPLETION affects a large share of groups. V_SYNTAX_NOT_CHECKED means every statement in the summaries that code is syntactically invalid is the labeler's judgment, not a measurement. The uncertainty table shows contexts mostly at high confidence. Segments are split between high and medium, recommendations carry the most low-confidence entries, and uncertain behavior tags are rare. Segmentation and recommendations should therefore be treated as tentative. Because the labeler marks outcome_mismatch everywhere, the universality of that flag could partly reflect labeler disposition. The independent V_OUTCOME_ROW and V_EDIT_AFTER_OUTCOME rates make a real pairing problem likely, though. In the boundary_features table, restores_earlier is zero for every boundary label even though rollback links are common in the reversals table. That measure probably requires an exact restoration and does not capture the partial reversions the labeler describes.

### Implications for segmentation

Split primarily where the file content is replaced wholesale or switches to another file (00087649, 2b5ddd38, 753581ce, b8390b5a). In the boundary_features table these show up as the low-similarity, high-churn tail of context_switch, so a threshold on low character similarity, possibly combined with a long gap, is a reasonable deterministic candidate. Ordinary context switches and phase boundaries overlap heavily with unlabeled transitions in their lower percentiles, so gap and churn alone will not separate them. Intent-level splits, such as a change of strategy (7d55da73, b10d86ae, 52282da2), should be optional sub-episode markers rather than hard cuts. The labeler also proposes link_episodes for work that is interrupted and then resumed (1c9bc050, 4847ff8c). Because phases are short and context returns occur, keep returns to an earlier context within the same episode instead of splitting at every switch. Rollbacks and oscillations, such as renaming back and forth or retrying prefixes (24f0ea0a, dc8d092d), belong inside episodes. Transitions that bundle several unobserved edits (122a3482, 4f06d274, 1cfef3ab, 9cc387ae) should be marked as coarse rather than treated as a single intent. Episode boundaries should also be checked against truncation, because a truncated snapshot can look like a large deletion.

### Implications for resampling and normalization

Collapse identical snapshots, especially same-timestamp pairs (4240a456, a15e2523, 54dff37f, dc8d092d), and snapshots that differ only by whitespace on a blank line (b10d86ae, 2ac229ef). The formatting_aspects table shows blank_lines and trailing_whitespace as the dominant aspects, and the notes describe whitespace-only lines left by editor auto-indentation. Normalizing trailing whitespace, whitespace-only lines and end-of-file newlines would remove much of the noise. Blank-line runs could be normalized more cautiously. Do not normalize indentation in indentation-sensitive languages (801e17af, 00087649), and treat formatter-style reindents (bc73dff4) as a separate normalization event. Detect truncated captures before diffing, so that a missing tail is not read as a deletion (2317320f, 7e90022b, b56e936d). Normalize redaction placeholders and anonymized tokens (069cd00c, ae8020ff, 4847ff8c) so they do not appear as edits. For outcomes, re-anchor each outcome variant to the snapshot whose state and edit point it best matches instead of to its recorded carriers. The validation_summary rows V_EDIT_AFTER_OUTCOME and V_OUTCOME_ROW suggest the recorded carrier assignment is systematically late.

### Formatting-rule evidence

The formatting_rules table shows fmt_trailing and fmt_intraline with identical counts in every stratum, and the boundary_features table gives them identical substantive-line-work values. On this data the two rules are indistinguishable, or one is implemented as the other. Both agree with the labeler mainly on transitions neither treats as formatting-only. Almost all disagreements are llm_only, with no rule_only cases. This means the rules are conservative and miss most transitions the labeler calls formatting_only. fmt_all_ws agrees more often (more both cases) and produces a single rule_only case in the longest stratum, but it still misses many labeler-identified cases. The formatting_aspects table explains part of the gap. Besides whitespace and blank lines, the labeler counts comments_only changes as formatting, which whitespace rules cannot detect: the redaction comment flips in 069cd00c and the comment rewording in 7d55da73 and 54dff37f. quote_style, line_wrapping and line_endings also sit outside whitespace-only rules (2b5ddd38, 6cc77d78, 21017fe3). Two things would sharpen agreement: deciding whether comment-only and redaction changes count as formatting, and adding blank-line and end-of-file-newline handling to fmt_all_ws. The formatting_rules table also uses a slightly smaller transition count than the transition rows of tag_frequencies, so a few transitions are not compared.

### Proposed outcome-relation labels

| name | definition | example_group_ids |
|---|---|---|
| near_copy_of_earlier_snapshot | The outcome is almost identical to an earlier snapshot, usually the first, differing only by a tiny edit or corruption, but it is carried by later snapshots that have moved on. | 2b5ddd38-6123-44f8-beaf-071a8d768759; f4e93960-3faf-415d-8862-a09d2e83e4ac; 6cc77d78-041b-4682-ace1-5317684657c1; ba795bca-a4d4-449d-a5c6-e2b94d0d5963; f1ad62f1-c7e0-4a65-b065-8bbc2f4c36a8 |
| completes_earlier_edit_point | The outcome fills in the unfinished line at an earlier snapshot's cursor position in a coherent way, whether or not the developer later followed it. | ae8020ff-2fe7-441d-91c2-829a353fece0; 801e17af-b057-4fca-b227-81fa2674c7ea; 3e9339fc-18b9-4ae3-8241-685ff35c40af; 21017fe3-5993-459f-8d64-48c010e00623; 00087649-315f-4154-b79b-fe4c47c29043 |
| fits_non_carrier_snapshot | The outcome clearly fits a specific intermediate snapshot other than the snapshots that carry it, which suggests a misattached carrier. | bb7f74f6-cd6d-44c5-8d05-99bc6b2ac3f9; 801e17af-b057-4fca-b227-81fa2674c7ea; 41818a2e-f5ec-435c-a9d1-71bf7de3afd2; a15e2523-5185-446b-8d4f-d4db8b8b4a67 |
| garbled_splice | The outcome contains a corrupted insertion, such as duplicated or fused tokens, repeated file prefixes, code fences or placeholder markers, so it is not a usable completion. | e210fde2-ffae-43d9-8980-223d94adab45; 9cc387ae-f63f-4121-9b8a-bcc456665ba2; 7b129e19-eef1-4374-b253-83619b9eb2e7; 277df106-9dcc-445e-ac04-58763fb81566; 751eebce-6d53-4b98-ae29-5d96ed48bac9 |
| older_file_version | The outcome resembles a version of the file that predates every recorded snapshot. | ae8020ff-2fe7-441d-91c2-829a353fece0; 4f06d274-15bf-43b3-94d1-bad99c9a58a2; b10d86ae-6b66-4425-995a-333e1fd1df9b; 1c9bc050-559d-47c5-9658-13dd36e8603a |
| unrelated_content | The outcome is a substantially different program or adds structures absent from every snapshot, sharing little beyond boilerplate. | 20832bf7-869f-438a-9cde-e87777bd3940; 3150a3f8-bc94-4c32-b7f0-d3d6f8b40930; 826a0d6b-1fa2-460e-9951-be3f9ea26aa3; dc8d092d-1af4-4881-916a-2b45cd7db802 |
| extends_truncated_snapshot | The outcome matches a snapshot up to that snapshot's capture cut-off and continues the file beyond it. | b56e936d-bfb1-4a8b-9546-a2a36593a49b |
| truncated_outcome | The outcome itself stops partway through the file or leaves blocks unclosed, so it cannot be compared in full. | 4240a456-d304-4b3b-823e-e9688ed0fd80; 8a111565-54a4-4a9c-80df-c8dae0be9383; 610741de-ebd1-42cc-8003-17ff15d44278 |

### Proposed recommendation actions

| name | definition | example_group_ids |
|---|---|---|
| restrict_outcome_pairing | Pair an outcome only with the snapshot it actually fits, usually the first, and drop its pairing with the other carriers. | 6cc77d78-041b-4682-ace1-5317684657c1; f1ad62f1-c7e0-4a65-b065-8bbc2f4c36a8; aa00a65d-52fa-48ef-af9a-d00351c82015; 44e3d5ae-3ce3-455d-87b6-40054d4111ad |
| reassign_outcome_carrier | Move an outcome to the intermediate snapshot it matches, instead of the snapshot that recorded it. | bb7f74f6-cd6d-44c5-8d05-99bc6b2ac3f9; 801e17af-b057-4fca-b227-81fa2674c7ea |
| drop_corrupted_outcome | Exclude a garbled or fence-contaminated outcome from reference-completion use altogether. | e210fde2-ffae-43d9-8980-223d94adab45; 9cc387ae-f63f-4121-9b8a-bcc456665ba2; c04e226a-1e3d-45ff-a40b-4c4e81018d72; 4847ff8c-e025-4da4-a006-7c04540c3df4 |
| mark_truncated_capture | Flag snapshots whose tail is missing because of capture truncation, so the missing text is not diffed as a deletion. | 2317320f-562b-4ce5-9443-98a11fbe3514; 122a3482-f583-4237-b20c-933d7d94c123; 7e90022b-0d20-4bae-870e-3860f3f9988c; b56e936d-bfb1-4a8b-9546-a2a36593a49b |
| mark_transient_broken_state | Flag mid-typing or syntactically broken intermediate snapshots so they are not used as clean examples, but keep them in the sequence. | 4240a456-d304-4b3b-823e-e9688ed0fd80; 24f0ea0a-d42b-419f-a21d-4d17e0d0d5f7; f1ad62f1-c7e0-4a65-b065-8bbc2f4c36a8; 2b5ddd38-6123-44f8-beaf-071a8d768759 |
| exclude_corrupted_snapshots | Remove snapshots that look like capture errors, such as nearly empty or duplicated garbage, from edit analysis. | e1fb1361-3c8e-4793-8d57-6d3bbc548990; 3e9339fc-18b9-4ae3-8241-685ff35c40af |
| split_at_file_switch | Cut the trajectory where the file content is replaced wholesale or a different file appears. | 00087649-315f-4154-b79b-fe4c47c29043; 2b5ddd38-6123-44f8-beaf-071a8d768759; 753581ce-c2b3-41ce-9ed6-ad96f71dc512; b8390b5a-a5a5-4e1a-9c5a-f62c2cb5e238 |
| mark_subepisode | Optionally mark a boundary where the developer changes strategy or concern within the same file, without cutting the trajectory. | 7d55da73-f327-436d-8051-6a5515c367b0; b10d86ae-6b66-4425-995a-333e1fd1df9b; 52282da2-b21c-4829-9011-5aca724e6c83; a15e2523-5185-446b-8d4f-d4db8b8b4a67 |
| link_episodes | Join separated phases that pursue the same goal into one line of work. | 1c9bc050-559d-47c5-9658-13dd36e8603a; 4847ff8c-e025-4da4-a006-7c04540c3df4 |
| collapse_redundant | Merge identical snapshots, or snapshots that differ only by whitespace, into one observation. | 4240a456-d304-4b3b-823e-e9688ed0fd80; 54dff37f-52d5-492d-960d-c5509fb527f0; 2ac229ef-b5a7-40a3-851c-f7df3d98ab82; 41818a2e-f5ec-435c-a9d1-71bf7de3afd2 |
| mark_coarse_transition | Flag transitions that bundle several unobserved edits or bulk pastes, so they are not treated as single-intent examples. | 122a3482-f583-4237-b20c-933d7d94c123; 4f06d274-15bf-43b3-94d1-bad99c9a58a2; 1cfef3ab-ea9d-44fe-af9a-bf2f32f7cdc7; 1c9bc050-559d-47c5-9658-13dd36e8603a |
| normalize_redaction_noise | Neutralize anonymization placeholders and redacted tokens before computing edits. | 069cd00c-716d-433b-b1ed-e83663c2418b; ae8020ff-2fe7-441d-91c2-829a353fece0; 4847ff8c-e025-4da4-a006-7c04540c3df4 |
| exclude_trajectory | Leave out tiny trajectories whose only outcome is unusable and whose edits carry little signal. | 7b129e19-eef1-4374-b253-83619b9eb2e7; e21339c5-569a-47a5-8ab8-796d0b5d4f71 |

### Trajectories to review

| group_id | file_key | reason | local_report |
|---|---|---|---|
| 1c9bc050-559d-47c5-9658-13dd36e8603a | g_7f0576ad6eb2895a | Representative long trajectory with many outcome variants of every mismatch type, rollbacks, a context return and possible bulk pastes. | outputs/llm-trajectory-analysis/run_0002/reports/g_7f0576ad6eb2895a.md |
| f1ad62f1-c7e0-4a65-b065-8bbc2f4c36a8 | g_7bd75b8cf815c298 | Representative case of a single outcome that is a near-copy of the first snapshot and is attached to every snapshot of a long trajectory. | outputs/llm-trajectory-analysis/run_0002/reports/g_7bd75b8cf815c298.md |
| 00087649-315f-4154-b79b-fe4c47c29043 | g_1f01831b3a102cbc | Representative file switch inside one trajectory. Useful for calibrating a split rule based on character similarity. | outputs/llm-trajectory-analysis/run_0002/reports/g_1f01831b3a102cbc.md |
| b56e936d-bfb1-4a8b-9546-a2a36593a49b | g_a2b5dd3a7c978ea8 | The only extends_final case. It shows the label actually reflects snapshot truncation, which bears on the label vocabulary. | outputs/llm-trajectory-analysis/run_0002/reports/g_a2b5dd3a7c978ea8.md |
| ae8020ff-2fe7-441d-91c2-829a353fece0 | g_b78b8c6906147b9a | Ambiguous: one outcome is a plausible completion the developer did not follow, while the others are older file versions. It also contains redaction noise and truncation. | outputs/llm-trajectory-analysis/run_0002/reports/g_b78b8c6906147b9a.md |
| 069cd00c-716d-433b-b1ed-e83663c2418b | g_55463c71cb3d0369 | Ambiguous formatting case: redaction flip-flops in a comment are labeled comments_only formatting. This bears directly on the gap between the formatting rules and the labeler. | outputs/llm-trajectory-analysis/run_0002/reports/g_55463c71cb3d0369.md |
| 7d55da73-f327-436d-8051-6a5515c367b0 | g_3df34fbe0b3fa11d | Overlaps with 4847ff8c on the same notebook. Review both to understand cross-group snapshot sharing and how independent the groups are. | outputs/llm-trajectory-analysis/run_0002/reports/g_3df34fbe0b3fa11d.md |
| bc73dff4-0050-45f8-8ee7-076703f1231b | g_970205cb536d34bd | Contains a formatter-style whole-file reindent mixed with content edits. Useful for testing normalization rules. | outputs/llm-trajectory-analysis/run_0002/reports/g_970205cb536d34bd.md |
| 801e17af-b057-4fca-b227-81fa2674c7ea | g_399e9bbadb22b8ab | Ambiguous: an outcome fits a non-carrier snapshot, and an indentation change is semantic rather than cosmetic. | outputs/llm-trajectory-analysis/run_0002/reports/g_399e9bbadb22b8ab.md |
| e1fb1361-3c8e-4793-8d57-6d3bbc548990 | g_1463c97b703df54d | Snapshots that look corrupted and nearly empty, with low-confidence phases. Tests the criteria for excluding snapshots. | outputs/llm-trajectory-analysis/run_0002/reports/g_1463c97b703df54d.md |

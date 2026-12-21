# 04 · Boundary features on streams: findings

Date: 2026-12-07. Notebook: [`notebooks/04_boundary_features_v2.ipynb`](../notebooks/04_boundary_features_v2.ipynb). Tables: `results/04_boundary_features_v2_*.csv`.

Sources and marks:
- Numbers without a mark come from the notebook.
- **run_0002** refers to [`llm-trajectory-analysis/findings/run_0002.md`](../../../../llm-trajectory-analysis/findings/run_0002.md).
- **†** marks run_0002's post-hoc checks (§3.5), which were chosen after looking at the data.

## 1. Question

run_0002 found three promising boundary signals on 376 group transitions:
- the **location jump**, i.e. where the edit happens;
- **ranks within a trajectory**;
- the **near-return margin**.

This notebook asks three questions about them:
1. Do they hold on streams of collapsed states, with intervals that resample whole developers?
2. Does the enclosing function or class, read from the tree-sitter tree, do better than run_0002's regex (§5.4)?
3. Which features should make up notebook 05's boundary score $s(\tau)$?

## 2. Data read

- **Inputs from earlier notebooks:**
  - notebook 01: the observations, the group map and the exploration subset;
  - notebook 02: `parse_flags`, which gives the family and grammar of each snapshot;
  - notebook 03: `collapse_map`, which gives `state_format` and `change_kind`.
- **Labels:** the LLM labels of `run_0001` and `run_0002`, pooled. Only the **train + validation** labels were used: 491 transitions in 71 streams of 61 developers. The test labels were not opened, because this notebook selects features. They are kept for notebook 05's single test check.
- **Config:** `data_engineering/configs/notebooks.yaml`, with the new section `features` (`rank_min_transitions: 3`), `bootstrap_seed` 20261210 and 2,000 resamples.
- **New code** (with unit tests in `tests/unit/test_data_features.py`):
  - `nep_data.edits.changed_block_sizes`: the lines removed and added per changed block. Their sum equals `nep_eval.diffs.line_work`, which is checked in the notebook.
  - `nep_data.scopes.enclosing_scope`: the named functions and classes around a line.
  - `nep_data.features.nearest_earlier_similarity`: the first term of the near-return margin.

## 3. Observations

**State transitions.** A state transition is a step between two neighbouring states of a session: from the last snapshot of one formatting state to the first snapshot of the next. Every feature is therefore computed on a pair of real stream neighbours.
- There are **29,817 state transitions**: 22,366 Python and 7,451 JS/TS.
- 3,851 of the 5,776 sessions have at least one transition, and 2,237 have three or more. The median session has 3.
- 97.7 % of transitions change content. 588 change only comments, which count as content. 103 change only whitespace; these were kept split by notebook 03's near-return rule.

**Edit size and location** (medians; JS/TS and Python are similar)

| Measure | JS/TS | Python |
|---|---:|---:|
| changed lines (line work) | 5 | 5 |
| churn | 0.034 | 0.028 |
| character similarity | 0.989 | 0.991 |
| more than one changed block | 58.5 % | 60.4 % |
| location jump, largest block (lines) | 3.5 | 4.5 |
| jump = 0 | 15.8 % | 14.1 % |
| jump > 50 lines | 10.9 % | 16.3 % |

**Enclosing scope** (tree-sitter, at the middle of the largest block)

| Where the edit lands | JS/TS | Python |
|---|---:|---:|
| module level (no named scope) | 50 % | 46 % |
| one named function or class | 31 % | 37 % |
| nested named scopes | 19 % | 17 % |
| scope differs from the previous step | 19 % | 30 % |

**Near-return margin.**
- It is defined for 87 % of transitions; the others are the first transition of a session.
- It is positive for 24 % of transitions in both families. The median is −0.002 to −0.004.
- The first version of the computation took 744 s. A version that stops a comparison early once it cannot beat the best so far takes 99–106 s, with values that agree to 1e-7.

**Labels as stream intervals** (491 train + validation labels)

| Interval | context switch | none | phase boundary |
|---|---:|---:|---:|
| crosses a session cut | 10 | **13** | 3 |
| no state transition (repeats or reformatting only) | 2 | 27 | 2 |
| one state transition | 67 | 296 | 32 |
| several state transitions | 9 | 24 | 6 |

- **434 intervals are compared**, in 68 streams of 59 developers, and 91 % of them are single steps.
- 56 intervals are tagged rollback. Of these, **34 are labelled `none`**, 11 context switch and 11 phase boundary.

**AUC of each feature** (95 % interval from resampling developers; an interval's feature is its largest value)

| Feature | any boundary vs none (114 / 320) | context switch vs none (76 / 320) | rollback vs other (56 / 378) |
|---|---|---|---|
| gap | 0.634 [0.56, 0.70] | 0.637 [0.56, 0.71] | 0.553 |
| line work | 0.608 [0.56, 0.66] | 0.610 | 0.605 |
| churn | 0.581 [0.53, 0.63] | 0.557 | 0.594 |
| 1 − similarity | 0.624 [0.56, 0.69] | 0.605 | 0.634 [0.55, 0.71] |
| rank of gap | 0.654 [0.58, 0.72] | 0.631 | 0.538 |
| rank of line work | 0.613 [0.55, 0.68] | 0.604 | 0.570 |
| rank of churn | 0.597 [0.54, 0.65] | 0.593 | 0.544 |
| location jump (span) | 0.673 [0.63, 0.72] | 0.707 [0.64, 0.77] | 0.551 |
| **location jump (largest block)** | **0.684 [0.64, 0.73]** | **0.706 [0.65, 0.76]** | 0.530 |
| scope change | 0.594 [0.55, 0.64] | 0.622 [0.55, 0.68] | 0.496 |
| **near-return margin** | 0.545 | 0.531 | **0.685 [0.60, 0.76]** |

On single-step intervals only, every AUC stays within about 0.02 of these values.

**Against run_0002's † values**

| Feature · target | run_0002 † | here | run_0002 inside our interval? |
|---|---:|---|---|
| gap · any boundary | 0.666 | 0.634 [0.56, 0.70] | yes |
| gap · context switch | 0.680 | 0.637 [0.56, 0.71] | yes |
| line work · any boundary | 0.646 | 0.608 [0.56, 0.66] | yes |
| churn · any boundary | 0.630 | 0.581 [0.53, 0.63] | yes |
| 1 − similarity · any boundary | 0.637 | 0.624 [0.56, 0.69] | yes |
| rank of gap · any boundary | 0.686 | 0.654 [0.58, 0.72] | yes |
| rank of line work · any boundary | 0.689 | 0.613 [0.55, 0.68] | **no** |
| rank of churn · any boundary | 0.683 | 0.597 [0.54, 0.65] | **no** |
| location jump (span) · any boundary | 0.699 | 0.673 [0.63, 0.72] | yes |
| location jump (span) · context switch | 0.763 | 0.707 [0.64, 0.77] | yes |
| near-return margin · rollback | 0.746 | 0.685 [0.60, 0.76] | yes |

**How often the yes/no features fire**

| | here | run_0002 |
|---|---|---|
| positive margin: tagged rollbacks vs other intervals | 30/54 (56 %) vs 51/325 (16 %) | 58 % vs 10 % |
| scope change: context switches vs `none` | 38 % vs 12 % (tree-sitter) | 18 % vs 5 % (regex) |

**Out of sample** (logistic models fitted with one developer left out; 369 intervals with every feature defined, in 49 streams of 41 developers; gains are paired, with intervals from resampling developers)

| Model | any boundary vs none (100 positives) | gain | context switch vs all others (68) | gain |
|---|---:|---|---:|---|
| gap | 0.625 [0.55, 0.70] | | 0.591 [0.50, 0.67] | |
| gap + jump | 0.684 | **+0.060 [0.020, 0.100]** | 0.682 | **+0.092 [0.018, 0.161]** |
| s(τ) = gap + margin + rank of line work | 0.636 | +0.012 [−0.012, 0.038] | 0.598 | +0.007 [−0.015, 0.031] |
| s(τ) + jump | 0.685 | +0.049 [0.016, 0.082] over s(τ) | 0.678 | +0.080 [0.004, 0.149] over s(τ) |
| s(τ) + scope change | 0.663 | +0.026 [−0.000, 0.056] over s(τ) | 0.656 | +0.058 [0.003, 0.124] over s(τ) |

- run_0002's gain for gap + jump on context switches was +0.058 [−0.028, 0.141] †.
- In s(τ), fitted on all intervals, the margin's coefficient is **−1.05**. The rank of line work has +0.80 and log gap +0.68.

**Overlap** (Spearman correlations over 25,966 transitions, all splits, no labels)
- The jump correlates with line work (0.51) and with scope change (0.48).
- Log gap correlates with line work (0.48).
- The margin is nearly independent of everything else (|ρ| ≤ 0.22).

**Runtime and memory.** The notebook takes about 7 minutes (406–437 s) and about 1 GB of memory.

## 4. Interpretation

1. **Where the edit happens is the strongest boundary signal, and it adds to gap out of sample.** Confidence: medium.
   - Its gain over gap for context switches now has an interval above zero, where run_0002's did not.
   - *Caveat:* the LLM saw each diff with its `@@` line numbers, so agreement on location is partly shared evidence, not independent validation.
   - Gap is built from information the LLM never saw, because the prompt holds no timestamps (`nep_traj_analysis/prompts.py`, design decision 7). It reaches 0.63.
2. **The near-return margin detects undoing, not boundaries.** Confidence: medium-high.
   - It reproduces run_0002's rollback rate (56 % vs 58 %).
   - Its sign inside a boundary model is negative, because the LLM labels most rollbacks `none`.
   - In run_0002 §5.4's planned boundary score, it therefore adds nothing.
3. **Ranking within a session does not help.** Confidence: medium.
   - The gains are +0.005 to +0.02.
   - run_0002's rank gains, which were selected after looking, fall outside our intervals.
   - Ranks here are taken within sessions, while run_0002 took them within group trajectories. This notebook cannot tell that difference apart from the winner's curse.
4. **The tree-sitter scope finds more scope changes than the regex but separates the classes no better.** Confidence: medium.
   - It fires twice as often in both classes, so the ratio between them stays about 3.
   - It is blind to the half of edits that land at module level.
5. **Every † value shrinks when measured again (11 of 11).** Confidence: high that the direction is real. This is the expected regression for checks chosen after looking. The design also changed (states, sessions, two runs' labels, developer resampling), so the size of the shrinkage cannot be attributed to selection alone.
6. **An overnight session cut is not always a change of task.** Confidence: low to medium (26 cases).
   - The LLM, judging the code alone, labelled half of the cross-session transitions `none`.
   - Session cuts remain hard cuts for context selection, by construction.

## 5. Implications for data engineering

- **Use `transition_features.parquet`** (`outputs/data_engineering/04_boundary_features_v2/`). It has one row per state transition, in all splits. Its columns are:
  - ids: `from_obs`, `to_obs`, stream, session, split, family, `k`;
  - size: `line_work`, churn, similarity, `n_blocks`;
  - location: two locations and their jumps;
  - scope: `scope_depth`, `scope_hash` and `scope_change`;
  - margin: `nearest_earlier` and `margin`;
  - three within-session ranks.
- **Notebook 05's boundary score s(τ) should start from log gap and the location jump** (my recommendation).
  - Location should be tested in two places: in s(τ), and in the segment cost $C(S)$, which is where run_0002 §5.4 puts it. A sequence model with location in both would count it twice.
  - The margin and the ranks should be left out of s(τ). The margin should instead be used to tag rollbacks.
- **Notebook 05's test check is the honest measure.** Every feature here was chosen after looking (run_0002 assumption E). The test labels remain unopened.
- **My calls:**
  - The resampling unit is the developer, the split unit: of the 61 labelled developers, 8 have two streams and 1 has three.
  - The edit location is the middle of the largest changed block; the span midpoint performs the same.
  - A multi-step interval takes the largest value of each feature; the single-step check shows this changes nothing.
  - Ranks are used only in sessions with at least 3 transitions (config).
  - A state transition joins the last snapshot of a state to the first snapshot of the next. This answers notebook 03's question of which snapshot represents a merged state, for the purpose of features.
- **Limitations:**
  - 65 of the 434 intervals, mostly session starts, have no jump or margin and are not in the models. Boundaries right after a session start are therefore not evaluated.
  - The 88 content changes at 0 s ties have gap 0 and an unobserved order (notebook 03). Their gap feature is not meaningful.
  - A scope is identified by its qualified name only. A renamed function counts as a scope change.
- **Open decisions for the researcher:**
  - Should overnight session cuts stay hard segment boundaries for typology (notebook 06), or should segments of the same task be linked across sessions? The LLM's labels suggest half of them continue the same task.
  - Should location features enter the evaluation strata at all, given that the labels saw line numbers?

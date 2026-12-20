# 10 · Evaluation manifest: findings

Date: 2026-12-14; interpretation of this run 2026-12-19. Notebook: [`notebooks/10_evaluation_manifest.ipynb`](../notebooks/10_evaluation_manifest.ipynb).
Tables: `results/10_evaluation_manifest_*.csv`. Code: `src/nep_data/manifest.py`, tested in
`tests/unit/data_engineering/test_data_manifest.py`. Rules: [`protocol.md`](../protocol.md) §1–2, DR-10.

**Status: run `de-v2.0-labels-run_0007`** ([run note](../../../runs/de-v2.0-labels-run_0007/README.md)). The cuts, segments and strata depend on the labels of
`run_0007`. The anchors, targets, weights and exposures do not, and the follow-up status barely does (§3).

## 1. Question

For each prediction opportunity:
- What is observed?
- How far can its follow-up be tracked?
- How much does it weigh?
- Is unresolved follow-up concentrated in a kind of edit that the evaluation will report on?

**Why it matters.** Doc §12 asks for target selection, window exposure, weights and missingness to be explicit and
separate ([`docs/data-engineering.md`](../../../../docs/data-engineering.md)). Doc §13 asks that unresolved outcomes be
bounded, not silently dropped. Follow-up must end only where the observations stop supporting it, never at an intent
cut or a session boundary (protocol §1).

## 2. Data read

- **Distinct states and steps** (04): 40,541 and 37,277.
- **Continuity** (06), `mid_edit` (05) and splits (03).
- **Segments and strata** under three cut variants (09).
- **Windows:** h ∈ {1, 2, 4, 8} distinct states.
- **Target policy:** `next_distinct_state`.
- **Construction version:** `de-v2.0`.

## 3. Observations

**Anchors.**
- **Count.** There are 37,277 anchors, one per distinct step, in 3,212 streams from 1,130 developers. 52 streams have a
  single distinct state and so no anchor. Because of them, 11 developers have none.
- **By split:** train 29,005 (905 developers), validation 4,076 (113), test 4,196 (112).

**Follow-up status (share of windows).**

| h | observed | `uncertain` on path | `ends` on path | censored | observed, alternative policy |
|---:|---:|---:|---:|---:|---:|
| 1 | 95.6 % | 4.5 % | 0.01 % | 0 % | 99.99 % |
| 2 | 85.1 % | 6.9 % | 0.01 % | 8.0 % | 91.4 % |
| 4 | 70.5 % | 10.6 % | 0.02 % | 18.9 % | 79.0 % |
| 8 | 52.6 % | 15.5 % | 0.03 % | 31.9 % | 63.4 % |

- **The independent check holds at every h.** A window is observed exactly when it is full length with no `ends`
  step and (primary policy) no `uncertain` step. Intent cuts and sessions change no status.
- **Many observed windows cross a boundary.** At h = 4, 37 % of windows cross a primary intent cut, and 8,443
  observed windows do so.

**Clocks (observed windows, median, with the 90th percentile in brackets).**

| h | raw captures | elapsed | u (path work) | d (net change) | u/d |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 (1) | 46 s (32 min) | 5 (40) | 5 (40) | 1.0 |
| 2 | 2 (2) | 2.3 min (3.0 h) | 11 (78) | 8 (62) | 1.3 |
| 4 | 4 (4) | 7.0 min (21 h) | 25 (141) | 15 (88) | 1.7 |
| 8 | 8 (9) | 21 min (48 h) | 55 (255) | 26 (122) | 2.1 |

**Weights.**
- **Under `w_anchor`:** the top developer holds 4.5 % and the top 10 hold 19.2 %. The top stream holds 2.1 %.
- **Under `w_developer` and `w_developer_work`:** each developer holds 1/1,130, about 0.09 %.

| Target size (lines) | `w_anchor` | `w_developer` | `w_developer_work` |
|---|---:|---:|---:|
| 1 | 2.6 % | 2.8 % | 1.0 % |
| 2–5 | 49.9 % | 47.7 % | 25.8 % |
| 6–20 | 27.8 % | 27.4 % | 25.7 % |
| 21–100 | 12.3 % | 12.9 % | 22.2 % |
| > 100 | 7.4 % | 9.2 % | 25.3 % |

**Construction audit, h = 4.**

| Group | Observed | Unresolved | Observed, alternative |
|---|---:|---:|---:|
| Python / JS-TS | 70.4 % / 71.3 % | 11.5 % / 8.1 % | 79.6 % / 77.7 % |
| target 2–5 lines | 76.8 % | 6.0 % | 82.1 % |
| target > 100 lines | 27.8 % | 53.4 % | 65.9 % |
| reversal target | 59.8 % | 39.3 % | 96.8 % |

**How much depends on the labels** (train; `results/10_evaluation_manifest_label_dependence.csv`). The continuity rule
was applied again with every label removed:

| h | Observed, with labels | Observed, without | Any status changed |
|---:|---:|---:|---:|
| 1 | 27,720 | 27,717 | 5 |
| 2 | 24,623 | 24,619 | 10 |
| 4 | 20,307 | 20,302 | 18 |
| 8 | 15,020 | 15,014 | 30 |

- **Five steps change continuity,** all in train.
- **Validation and test do not change** at any h.

## 4. Interpretation

1. **The distinct clock and the raw clock almost coincide on clean streams.** Notebook 01's cleaning already removed
   most repeats. Confidence high. Doc §12's concern about recording frequency therefore shows up here as time, not as
   captures. A window of 8 states spans anything from minutes to two days.
2. **Path work grows faster than net change.** At h = 8, the median path does twice the work its net change shows.
   Confidence high. This is the observable side of non-persistence: edits are rewritten or undone within a few
   states. It is why `u_h` (metric 10) and `d_h` are both kept.
3. **Unresolved follow-up is concentrated in large edits and reversals.** Confidence high. These steps rewrite so
   much of the file that the similarity rule (06) cannot tell a rewrite of the same file from a different file. A
   persistence estimate that drops them would describe small edits only. The K/N to (K+U)/N bounds must be reported
   by target-size bin and for reversals.
4. **Windows that cross an intent cut are observed less often, but not because of the cut.** Cut steps are larger and
   more often `uncertain`. The independent check confirms that the cut never enters the status. Confidence high.
5. **The choice of weight changes the question.**
   - `w_developer` describes the typical developer's editing opportunities.
   - `w_developer_work` moves a quarter of the weight to edits of over 100 lines, which is where follow-up is weakest.
   Confidence high.
6. **The labels barely touch what next-state training reads.** Training chooses its anchors by split and follow-up
   status. Other labels, or none, would leave it almost the same anchors. The limits of the labels apply to results by
   cut, segment or type. Confidence high: this is a recount.

## 5. Implications

1. **Evaluation reports carry at least five items:**
   - h;
   - the continuity policy (primary or alternative);
   - the K/N to (K+U)/N bounds;
   - the weight;
   - the target-size bin.
   Persistence for targets over 100 lines, and for reversals, should not be read under the primary policy alone.
2. **Censoring at h = 8 is 32 %.** The anchors near the end of a stream are not a random sample of anchors. Report h = 8
   with that caveat, or restrict it to anchors with full windows and say so.
3. **Elapsed time should be a reporting covariate.** At a fixed h, the elapsed time varies by three orders of
   magnitude.
4. **Training and overall scoring can use this manifest as it is.** The cut, segment and stratum columns are for
   description, under all three variants.
5. **Notebook 11 measures adequacy under these weights and strata.** Notebook 12 exports this manifest beside the
   trajectories.

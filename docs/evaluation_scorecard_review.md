# Evaluation scorecard review for the poster

**Status:** proposal for team review, 2026-12-05. This is a short decision aid for
the existing implementation. The broader rationale is in
[`nep-evaluation.md`](nep-evaluation.md) on `dev`. No real-model result is
reported here.

## The question we can answer now

Given a fixed prediction made at an anchor, how well does it agree with the
next *recorded* file state and edit? This is observed-text agreement, not
functional correctness, developer acceptance, or measured time saved.

| Scorecard role | Existing output | What it measures | Denominator / support | Current decision |
|---|---|---|---|---|
| Reliability, always visible | `coverage` | Valid predictions among scheduled opportunities | Valid / scheduled; failed, missing, and invalid outputs stay in scheduled | Required beside every quality score |
| Immediate edit quality | `edit_f1` | Joint content, location, and operation credit for next observed edit blocks | `2 × sum(match_credit) / [sum(predicted blocks) + sum(reference blocks)]`, on valid rows; undefined if both totals are zero | Candidate main immediate outcome, subject to matching-rule review |
| Full-state check | `em_h1` | Exact equality to the next recorded full file | Exact matches / all scheduled anchors with an observed next state; invalid outputs score zero | Supporting result; no-change is an essential comparator |
| Unnecessary intervention | `fir` | How often a valid prediction edits an observed no-edit target | Edited predictions / valid no-edit opportunities; undefined if none | Required safeguard; always show no-edit prevalence and denominator |
| Offline work proxy | `work_reduction` | Signed change in remaining line-edit distance to the next recorded state | `(sum work_needed − sum work_remaining) / sum work_needed`, on valid positive-work targets | Supporting result only; no-edit harm is shown separately by `fir` |
| Persistence proxy | `stable_f1_h2` | Match to immediate reference blocks still identical in the anchor-to-follow-up diff | `2 × sum(stable_match_credit) / [sum(predicted blocks) + sum(stable reference blocks)]`, on valid anchors with one more observed state | **Exploratory** until `retention_v1` is reviewed; report censored count and stable-reference prevalence |

The five quality rows are **not** a combined score, and their denominators are
not interchangeable. `em_h1` covers invalid outputs as misses; the other
quality rows condition on valid outputs. `stable_f1_h2` has an additional
follow-up requirement. A visual comparison must keep each row's own support
and numerator/denominator visible. The implementation already exports these
fields in `score_table.csv`, `headline_metrics.csv`, and
`stability_diagnostics.csv`.

## What should be on the poster

1. If real, versioned predictions and references are available, show a small
   table for the model and no-change on the same scheduled anchors: coverage,
   `edit_f1`, `em_h1`, and `fir`, with numerator/denominator or eligible count
   next to each result. Add `work_reduction` only with the phrase *offline
   line-work proxy* and its support count.
2. Show `stable_f1_h2` as a **method under review**, not a final performance
   claim, unless the team validates retention across additions, deletions,
   replacements, repeated text, and adjacent later edits. A duplicate
   follow-up capture must not be silently interpreted as elapsed durability.
3. The current CI fixture and dummy generator verify plumbing and hand-derived
   arithmetic. Their scores are not evidence that a real predictor works.
   If model runs are not ready, present the evaluation protocol and baseline
   readiness honestly instead of filling a results panel with fixture values.

## Release gates before interpreting a model comparison

- **Same opportunities:** compare model and baseline on shared anchors and
  references. State the dataset, split, normalization, horizon, parser,
  matching and retention versions. Keep future states out of model inputs.
- **Dependence:** neighboring anchors share history and targets. Report the
  number of independent developers or other chosen clusters; use paired
  cluster resampling for uncertainty and do not describe raw snapshot count
  as an independent sample size.
- **Robustness:** check that a result is not driven solely by one long history,
  repeated captures, or a handful of large edits. Snapshot-based `h2` is not
  a fixed wall-clock interval. Report any segmentation-induced exclusions or
  follow-up censoring before interpreting stable-edit scores.
- **Claims:** textual match and replay work are proxies. Claims about code
  correctness, developer usefulness, or actual time saved require separate
  execution evidence, developer judgments, or an interaction study.

**Decision for the next team sync:** choose the main *immediate* outcome and
confirm whether `retention_v1` remains exploratory or should be replaced by an
alignment rule with explicit operation coverage. This decision can be made
before real model predictions arrive; numerical findings cannot.

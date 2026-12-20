# Normalization decisions for v1

Dec 3, 2026, updated Dec 6 · Draft for the Monday Dec 7 team sync. Nothing here is decided until the team agrees.

This record turns [trajectory_normalization.md](../../../../docs/trajectory_normalization.md) into concrete choices for the v1 export. It covers each axis in §5 of that doc, plus four choices the exporter also makes: eligibility, temporal segmentation, the split and weighting. Each entry gives the rule, what it discards, the evidence so far, what results must disclose, and what is still open.

Status labels:

- **v0**: already implemented in the v0 export.
- **Proposed**: suggested for v1; needs the team's agreement.
- **Open**: needs evidence or a teammate's answer first.

Numbers were first measured on the v0 export (Dec 3). On Dec 6 every analysis was rerun on the official v1 export (gap cuts only, built from commit 02eb7bd), which matches v0 example for example; every count is the same. The linked files are the v1 runs. They are observations, not decisions. The Dec 6 update adds three analyses ([anchor_population.py](../notebooks/anchor_population.py), [coverage.py](../notebooks/coverage.py), counts in [results/](../results/)) and lines the record up with two team documents: Jia Yi's evaluation principles (`docs/nep-evaluation.md` on `dev`) and Ruochen's scorecard review and Stable F1 plan (branch `feat/stable-f1-retention-audit`).

**v0 can be scored now.** Every open choice below is either a filter at scoring time (repeated examples, full context, censoring, weighting) or a side table (edit size, detector settings). The one exception is rebalancing the split. If the split stays, baseline runs on v0 remain valid under every option here. They are also runs on the v1 gap-cut export, which has the same examples.

## The evaluation unit

One example is up to 3 context steps ending at an anchor, plus the next step as the target (horizon h = 1). A step is a recorded snapshot after merging near-duplicates, so both context and horizon are counted in merged steps, not in time or amount of editing. nep_eval makes every step except the last an anchor.

Three v0 rules use observations after the anchor to decide which anchors exist: the merge keeps the last snapshot of a run, the gap cut ends pieces, and the minimum length drops short pieces. The model's input still contains only information up to the anchor. Results therefore describe performance on this retrospectively selected population, and the poster must say so (§1, §6 of the doc).

## Summary

| Axis | v1 rule | Status | Waiting on |
| --- | --- | --- | --- |
| Identity and continuity | One DECODE trajectory is one candidate history; cut at gaps over 2 h | v0 | — |
| ↳ Snapshots shared across trajectories | Score each distinct example once | **Proposed** | Team; Jia Yi (where); Ruochen (estimand) |
| Observation redundancy | Drop exact duplicate events; merge near-duplicate runs | v0 | — |
| Observation granularity | Horizon in merged steps; no resampling | v0 | — (measured; section 3) |
| Text representation | Code exactly as stored; empty or `"None"` written as `""` | v0 | Ruochen (comparison views) |
| Change magnitude | Not changed; edit size carried for strata | **Proposed** | Shuyin (which features) |
| Context exposure | Primary: full-context anchors; short-context reported separately | **Proposed** | Shuyin (context length) |
| Future exposure | h = 1; Stable F1 at k = 2 needs a+2, else censored | **Proposed** | — (Ruochen's branch; section 7) |
| Reference alignment | Target is the next observed snapshot | v0 | — |
| Eligibility | Pieces with at least 4 steps | v0 | — |
| Temporal segmentation | Candidate boundaries recorded, not cut; settings saved; a second export also cuts at them, for comparison | v0 | Team (is the conditional analysis worth a panel?) |
| Split | By developer, seeded hash 70/15/15 | v0 | Team (rebalance?) |
| Weighting | Average over anchors; developer-clustered bootstrap | **Open** | Ruochen |

## 1. Identity and continuity

**Grouping and order (v0).** One `outcome_completion_id` is one candidate trajectory. A shared identifier does not prove a single task (§1). Snapshots are ordered by `edit_timestamp`, then `edit_completion_id`, then raw row. Ties in 361 trajectories are therefore ordered arbitrarily but reproducibly ([pipeline.md](pipeline.md)). No exported v0 step has a 0 s gap: every tied pair was either merged as a near-duplicate or fell in a dropped piece.

**Gap cut (v0).** Pieces are cut wherever consecutive snapshots are more than 2 hours apart.

- *Discards:* continuity across long breaks. No example spans a gap of more than 2 hours, and work that resumes after a break starts a new piece.
- *Evidence:* 5,140 transitions (11%) follow such a gap. The Oct 22 meeting chose to treat 1–3 hour windows as one activity. The cut costs about 17% of anchors at the 4-step minimum ([v1_cutoff_report.csv](../results/v1_cutoff_report.csv)).
- *Disclose:* the cut is an integrity filter, not a claim that a new task starts. A piece that ends at a cut has its follow-up censored.
- *Check:* the cutoff grid already shows anchors kept at 1 h, 2 h, 4 h and no cut.

### Snapshots shared across trajectories (Proposed)

Source: [notebooks/shared_snapshots.py](../notebooks/shared_snapshots.py), counts in [results/shared_snapshots_v1.csv](../results/shared_snapshots_v1.csv).

What we observed:

- 24,920 of 53,603 snapshot rows (46.5%) list a snapshot that also appears in another trajectory. The 53,603 rows hold only 37,740 distinct snapshots. 3,076 of 5,831 trajectories share at least one snapshot, and 1,144 share every one.
- The copies are the same recorded event: for all 9,057 shared snapshot IDs, every copy has the same timestamp and developer. The code matches too, except for 83 IDs whose copies differ in length. That is not truncation (the shorter copy is never the start of the longer one), and it is not line endings or trailing whitespace. A Dec 6 check found each of these IDs has exactly two code versions, and the versions are nearly the same file: 79 of 83 share at least 99% of their lines, and the rest at least 90%. So they are not different files listed under one event. The copies are also no closer to their own trajectory's previous snapshot than to each other (true for only 1 of 83). The cause is still unknown. Under the copy rule below, copies whose code differs are not repeats. This adds 69 distinct train examples and changes nothing in validation or test.
- Of 7,422 pairs of trajectories that share snapshots, 157 hold identical snapshots, 1,429 have one inside the other, and 5,836 partly overlap. When one sits inside the other, the inner trajectory's completion came later in 1,247 of 1,429 pairs, and it most often sits at the outer one's end (624 pairs).
- No snapshot crosses developers or splits, so the developer split prevents leakage between train and test.
- Within each split, many examples repeat with identical context and target. Scoring a repeat gives the model the same input and target again (the prompt does not use `file_id`), so it only repeats a result.

| Split | Examples | Extra copies | Distinct examples | Developers with copies | Extra copies from top 5 developers |
| --- | --- | --- | --- | --- | --- |
| train | 29,134 | 4,167 (14.3%) | 24,967 | 149 of 490 | 43% |
| validation | 2,540 | 391 (15.4%) | 2,149 | 21 of 84 | 81% |
| test | 4,755 | 673 (14.2%) | 4,082 | 31 of 95 | 71% |

303 of the 3,929 pieces contain no example that doesn't also appear in another piece.

Interpretation (a hypothesis, not verified): DECODE seems to record a developer's edit stream in a window around each completion, so completions made close together list the same snapshots. The DECODE dataset card (checked Dec 6) does not settle it. It says only that "each row represents a code edit made to an AI completion", and it describes no recording window, capture rule or overlap between completions. It links no paper.

Why it matters: an average over examples counts this work several times, so a few developers' work gains weight just because DECODE lists it under several completions. Section 2 of the doc warns against exactly this. The team's evaluation docs ask for the same check: `nep-evaluation.md` §3 separates scores per opportunity from scores per distinct effect, and its §10 lists "shared observations, overlapping histories, repeated edit identifiers, duplicated contexts" as the minimum to investigate. Ruochen's release gates require that a result is "not driven solely by … repeated captures".

Options:

- **A. Keep every copy** and state that averages count some work more than once. Simplest, but it goes against §2.
- **B. Score each distinct example once.** Test goes from 4,755 to 4,082 examples. It also saves about 14% of inference.
- **C. Weight each example by 1 / (number of copies).** Same point estimate as B when predictions are deterministic, but every copy still has to be run.
- **D. Rebuild one stream per developer** from overlapping trajectories. This changes the dataset's unit, and DECODE has no file identifier to do it safely. Not for v1.

**Proposal: B.** A side table marks the first copy of each distinct example, and the harness or the scoring step skips the other copies. Report A as a sensitivity check.

- *Copy rule:* two examples are copies only if all of the model's input and the target are the same. At a context of 3 steps, the input is the anchor and the 2 steps before it. Every one of those steps, and the target, must match on both snapshot ID and code. The rule depends on the context length (section 6): a longer context makes copies rarer, because more of the input must match.
- *Built (Dec 6), not yet adopted:* [`seg/copies.py`](../seg/copies.py) writes `copies.parquet` and `copies_params.json` (rule, context length, hashes, counts) into an export folder. It has run on both official v1 exports, and its counts match the table above. The notebooks use the same rule.

| Context cap (steps, anchor included) | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| Test distinct examples (of 4,755 anchors) | 3,709 | 3,926 | 4,082 | 4,195 | 4,279 | 4,348 |
| Test distinct full-context examples | 3,709 | 3,454 | 3,137 | 2,775 | 2,464 | 2,197 |

## 2. Observation redundancy (v0)

- **Exact duplicate events:** 11 rows with the same trajectory and snapshot ID are dropped.
- **Near-duplicate merge:** consecutive snapshots at most 10 s apart with character similarity of at least 0.98 are merged, keeping the last one. A run spans at most 60 s. 1,830 snapshots (3.4%) are merged away.
  - *Discards:* intermediate keystroke-level states. Each step's `merged_snapshots` count keeps the multiplicity.
  - *Disclose:* keeping the last snapshot of a run uses later observations, which is retrospective selection (§6).
  - *Check, if time allows:* rerun the baseline on an export without the merge.
- **Returns are kept:** a state equal to an earlier, non-adjacent state is a return, not a duplicate (§4).

## 3. Observation granularity (v0)

The horizon is the next merged step. Steps are not resampled by elapsed time or amount of editing.

- *Discards:* nothing, but one step can mean seconds of typing in one trajectory and a large rewrite in another (§2, §6).
- *Disclose:* h = 1 means "the next recorded change", not a fixed amount of time or work.
- *Evidence (Dec 6):* over all 36,429 anchors, measured with nep_eval's own diff ([figure](../results/figures/step_size_v1.png), [counts](../results/anchor_population_v1.csv)):
  - **Time:** the median step takes 54 s. 53% take at most 1 minute, 13% take more than 10 minutes and 2% more than 1 hour. Almost none (<1%) take 10 s or less. That floor mostly comes from how DECODE recorded, not from the merge: before any rule, only 4.2% of raw gaps are 10 s or shorter (the 5th percentile is 11 s), and 91% of those are near-identical saves that the merge removes.
  - **Editing:** the median step removes plus adds 5 lines (2 diff blocks). 21% change only 1–2 lines, the 90th percentile is 46 lines, and 9% change more than 50.
  - Time and edit size are only moderately related (rank correlation 0.48), so neither clock stands in for the other.
  - A full 3-step context covers a median of 143 s of history (10th to 90th percentile: 45 s to 27 minutes).
  - Test looks the same as the whole export (median 53 s and 5 lines).
- *Use:* report scores split by step time and edit size, as `nep-evaluation.md` §11 ("alternative clocks") and §13 suggest. Edit size per anchor can be computed at scoring time from the anchor and target, so the export does not need a new field for it.

## 4. Text representation (v0)

Code is exported exactly as stored. Empty states and the literal string `"None"` are written as `""`, with `empty_placeholder` set on the step.

- *Why:* formatting, whitespace and comments can matter to the prediction task (§4), and nep_eval's metrics compare exact characters. Any comparison view, such as ignoring whitespace, belongs to the metrics and must apply equally to predictions, references and baselines (§5).
- *Open:* whether empty states are recording gaps; a step to `""` and back looks like deleting the whole file and restoring it. Also the 83 snapshot IDs whose copies have different code (section 1).

## 5. Change magnitude (Proposed)

The export does not change edit sizes. `seg.features` already computes line similarity, added and deleted lines, and token overlap for every transition.

- *Proposal:* carry per-step edit size in step metadata, so scores can be split by change size and Shuyin can use it for strata. Which features to carry depends on Shuyin's answer.
- *Unchanged targets are rare.* Only 46 of 36,429 anchors have a target identical to the anchor; 22 are in test, from 6 developers. Ruochen's scorecard requires `fir` (edits proposed where the developer made none) as a safeguard, and on v0 it would rest on those 22 anchors. That is too few to estimate, so the poster should show the count rather than a rate. DECODE records a snapshot when code changes, so this is expected; it is not something the export removed.

## 6. Context exposure (Proposed)

The Dec 3 loader check used a context of 3 steps including the anchor, which the two-diff prompt needs; Shuyin still needs to confirm the prompt's context length. The first two anchors of every piece have less context: 7,858 of 36,429 anchors (21.6%).

- *Options:* score only full-context anchors (28,571), or report full-context and short-context anchors separately.
- *Evidence (Dec 6):* early anchors look like the rest. Short- and full-context anchors have nearly the same median step (53 s vs 55 s), the same median edit (5 lines) and the same share of steps over 1 hour (2.3% vs 2.0%). Every piece has at least one full-context anchor, so no trajectory or developer drops out. With option B as well, test keeps 3,137 distinct full-context examples.
- *Team guidance:* `nep-evaluation.md` §10 recommends anchors with enough history for the largest context as the common population for comparisons, with broader coverage under shorter histories reported separately.
- *Proposal:* full-context anchors are the primary population; short-context anchors are reported separately. Both are filters at scoring time.
- *Disclose:* equal step counts are not equal history; the middle 80% of full 3-step contexts cover between 45 s and 27 minutes (section 3).

## 7. Future exposure (Proposed)

Every step except the last is an anchor. The end of a piece, whether at a gap cut or at the end of the recording, censors follow-up; it is not evidence that an edit was abandoned (§6; `nep-evaluation.md` §7.7).

- *Answered by Ruochen's Stable F1 plan (Dec 2, his branch, not yet in `dev`):* k = 2 uses states a+1 and a+2, and a missing a+2 is censored. With h = 1 that is exactly the last anchor of each piece: 3,929 censored anchors overall and 496 in test (416 of the distinct examples), leaving 4,259 test anchors for Stable F1.
- *His scorecard review (Dec 5)* keeps Stable F1 exploratory until the retention rule `retention_v1` is reviewed, and asks for the censored count to be reported. It also warns that a duplicate follow-up capture must not count as elapsed durability; the near-duplicate merge (section 2) already removes most such captures.

## 8. Reference alignment (v0)

The target is the next observed snapshot. DECODE's outcome fields (`outcome_full_file` and related) are not used as targets or filters, and the last snapshot is not treated as accepted final code (§6).

## Eligibility and coverage (v0)

Pieces need at least 4 steps (h + 3 for the two-diff prompt at h = 1).

- *Discards:* 7,042 pieces holding 11,735 raw snapshots. 988 trajectories have only one snapshot. 472 of 1,141 developers have no piece left.
- *Kept:* 3,929 pieces from 2,902 of 5,831 trajectories, 669 developers and 78% of raw snapshots.
- *Disclose:* who is excluded (§8, coverage). [Funnel figure](../results/figures/coverage_funnel_v1.png); [counts](../results/coverage_v1.csv).
- *Kept vs excluded (Dec 6):* excluded trajectories are mostly very short recordings: a median of 2 snapshots over about 1 minute, against 10 snapshots over about 3 hours for kept ones. Their files are a little smaller (median 92 vs 120 lines at the last snapshot). The share kept is similar across the five most common source models (47–57%).
- *"3,896 eligible trajectories" (resolved Dec 6):* this is the sampling pool of Jia Yi's LLM trajectory analysis, not an evaluation population (`llm-trajectory-analysis/configs/run_0001.yaml` on branch `feat/llm-trajectory-analysis`). A DECODE trajectory qualifies if it has at least 2 snapshots and the code of all its snapshots sums to at most 80,000 characters. On raw DECODE these rules give exactly 3,896. On our snapshots they give 3,897, because dropping the 11 exact duplicate events moves one trajectory under the limit.
  - *Not comparable to v0:* the similar size (3,897 trajectories against 3,929 pieces) is a coincidence. Only 2,010 of the 3,897 have a piece in v0. Of the 1,887 that don't, 1,442 have only 2–3 snapshots and can never give a piece of 4 steps. v0 also keeps 892 trajectories that the pool drops for length. Don't quote 3,896 as the size of our data.
  - *For the LLM pilot's findings:* those 892 are 31% of the trajectories v0 keeps, and the pilot cannot sample them. Its results (phase counts, boundary features) say nothing about the v0 trajectories with the most code.

## Temporal segmentation (v0)

The rules-offline detector's boundaries are stored on every step (`rule_segment`). They are not used to cut.

- *Evidence:* the rules are unvalidated. Two AI labelers agreed with each other on all 64 sampled transitions, but a blind human check matched them on only 6 of 12 ([findings/01](../findings/01_ai_labeling_and_human_check.md)). The EDA reported at the Dec 3 meeting also found little separation between the LLM's boundary labels using simple features, on a small sample so far.
- *Why not cut:* cutting at unvalidated boundaries would change which anchors exist, based on weak evidence (§1, §8 robustness).
- *Use:* a conditional analysis on the same anchors, comparing scores where the target step crosses a candidate boundary with scores where it doesn't. Report it as a "candidate segmentation", never as validated.
- *Size (Dec 6, rechecked on v1):* only 604 of 36,429 anchors (1.7%) have a target that crosses a candidate boundary. In test there are 106, from 25 developers, and 67% come from the top 5 of them. Crossing steps are also much larger and slower: in test, a median of 76 changed lines over 14 minutes, against 5 lines over 51 s for the rest. So a raw comparison would mostly measure step size, and test alone gives about 5 developers' worth of evidence.
  - *Same on v1:* the candidate boundaries fall on the same steps in all 3,929 pieces of v0 and v1, so every count in this bullet holds. v0's export had no boundary labels for 15 pieces, from the 18 trajectories its detector run skipped; v1 labels them, and they add no crossing.
  - *If kept:* compare within bands of edit size, present the result as exploratory, and report the developer count beside it.
  - *Question for Jia Yi:* baselines that are not trained on our data (no-change, repeat-last-edit, a zero-shot model) could also be scored on train and validation, which gives 604 crossing anchors from 161 developers. A fine-tuned model can use test only.
- *Detector settings (done Dec 6, for future runs):* `seg.detect` now writes `detect_params.json` next to its outputs. It records the detector, its parameters, the commit, a hash of `detect.py` (the commit alone does not identify uncommitted code), and hashes of its input and outputs. v0's segments came from an earlier run without this file; the v0 manifest still records their hash. The v1 segments have it.
- *Where the rules come from:* the thresholds in [pipeline.md](pipeline.md) were set by hand. They were calibrated on distributions over all of DECODE (for example, 11% of transitions follow a gap over 2 h) and checked against a GPT reading of one trajectory. The 2 h gap comes from the Oct 22 meeting. The rules were never scored against labels, because the human check failed ([findings/01](../findings/01_ai_labeling_and_human_check.md)). They predate `trajectory_normalization.md` and were not revised for it.
- *Official v1 exports (Dec 6, built from commit 02eb7bd):* both exports and their intermediate files were built from committed code; the export manifests and the detector's settings file record that commit. Features were rebuilt from raw DECODE with the current code, and the detector reran on all trajectories (v0's run skipped the 18 labeled and calibration trajectories). The rebuilt snapshots match v0's input byte for byte. The features differ only in Python parsing columns for about 120 of 47,772 transitions (cause not confirmed; probably the Python version, 3.11.17 here). These columns feed no merge or cut, and cannot change a boundary decision.
  - *Gap cuts only:* reproduces v0 example for example. All 36,429 examples have the same context and target, and every developer keeps the same split.
  - *Gap cuts plus detector cuts:* of 3,291 detector boundaries, 2,431 fall on a gap that is cut anyway. The other 860 are all large rewrites, because no other signal reaches the threshold without a gap. These cuts remove 152 of 3,137 distinct full-context test examples (4.8%), and 13 developers lose all their data (3 in test). Every full-context example kept is also in the gap-only version, unchanged. Its scores are therefore the gap-only scores on a subset, and any difference comes from which examples are left out: mostly targets that are large rewrites.
  - *Caution:* the one rule that adds cuts is the one the evidence speaks against. The human check saw major refactors and rewrites but no new workflow, and `trajectory_normalization.md` §4 notes that "low textual retention can coexist with continuity of intent or behavior".

## Split (v0)

Developers are split 70/15/15 by a seeded hash (`nep-v0`). The 49 developers behind the 57 studied trajectories go to train.

- *Evidence:* no snapshot crosses developers or splits (section 1).
- *Open:* validation holds only 7% of anchors (84 developers). Should developers be assigned to balance anchor counts instead?

## Weighting (Open)

v0 averages over anchors. Developers and trajectories with more anchors count more (one developer has 224 trajectories), and repeated examples count again unless option B is adopted. Uncertainty comes from a developer-clustered bootstrap.

- *Open:* Ruochen to decide whether to also report developer-weighted averages (§2).
- *Clustering is consistent with overlap:* `nep-evaluation.md` §13 says the resampling unit may need to keep "overlap groups" together. No snapshot crosses developers (section 1), so every group of overlapping trajectories sits inside one developer, and a developer-clustered bootstrap already keeps it together.

## What the poster must disclose

1. Anchors are chosen retrospectively: the merge, the gap cut and the minimum length use later observations.
2. The horizon counts recorded (merged) steps, not time or work.
3. Coverage: 2,902 of 5,831 trajectories and 669 of 1,141 developers are kept.
4. Boundaries are a candidate segmentation from unvalidated rules.
5. How repeated examples were handled (option B or A).
6. One step is a median of 54 s and 5 changed lines, with a wide spread (section 3).
7. Unchanged targets are too rare in v1 for a reliable `fir` (22 test anchors from 6 developers).

## Questions to settle by the Monday sync

- [ ] Team: adopt option B for shared snapshots? Full-context anchors as the primary population?
- [ ] Team: keep the split as is (so baseline runs on v0 stay valid), or rebalance it?
- [ ] Team: is the candidate-boundary analysis worth a poster panel? Both v1 exports are built (gap cuts only; gap plus detector cuts). The cut version's scores are the gap version's on a subset: 152 fewer full-context test examples, mostly targets that are large rewrites.
- [ ] Jia Yi: should the harness or the scoring step skip copies? Can untrained baselines also be scored on train and validation for the boundary analysis?
- [ ] Ruochen: developer-weighted averages? How to show `fir` with 22 unchanged test targets?
- [ ] Shuyin: the prompt's context length; which per-step features clustering needs.

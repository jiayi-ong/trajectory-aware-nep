# 01 · Trajectory units: findings

Date: 2026-12-07. Notebook: [`notebooks/01_trajectory_units.ipynb`](../notebooks/01_trajectory_units.ipynb). Tables: `results/01_trajectory_units_*.csv`.

Numbers without a mark come from the notebook. **[P]** marks a published DECODE statistic from [`eda/findings/decode_prior_knowledge.md`](../../../../eda/findings/decode_prior_knowledge.md). **run_0002** refers to [`llm-trajectory-analysis/findings/run_0002.md`](../../../../llm-trajectory-analysis/findings/run_0002.md).

## 1. Question

What is the right unit of a DECODE trajectory, and can the structural facts that run_0002 §3.1 found by one-off checks (†) be reproduced from committed code? Concretely: rebuild the rows into snapshots and streams, fix a developer-disjoint split before any fitting, cut streams into sessions, and flag what later notebooks must decide.

## 2. Data read

- DECODE, two Parquet files, 53,614 rows, dataset version `881621221ba0…`.
- The group IDs and boundary links of the LLM runs `run_0001` and `run_0002` (no labels are used here beyond counting groups).
- Config: `data_engineering/configs/notebooks.yaml`, section `units`; `split_seed` 20261207, `subset_seed` 20261208.
- **Splits.** This notebook *creates* the developer-disjoint split. The session cut is fitted on train only. Counts and invariants are computed on all splits; no choice in this notebook used a validation or test outcome. The run_0002 findings that motivated these choices had looked at all the data.

## 3. Observations

**Snapshots and fields**
- 53,614 rows hold 37,740 distinct snapshots: a repeat share of 29.6 %. 9,057 snapshots are held by more than one group; 46.5 % of rows carry such an ID.
- Among the 9,057 shared snapshots, the timestamp, AI-completion flag and developer never differ (0 %). The file text differs for 83 (0.9 %); snippets 81–82 %, completion model 90 %, outcome fields 99.9–100 %.
- The one group that repeats an edit ID inside itself (11 IDs) differs between repeats only in `outcome_timestamp`.
- All 83 text conflicts have exactly two distinct texts, each pair differing in exactly one line that carries a redaction placeholder. 15 differ in the number of placeholders; 68 have the same number.

**Streams**
- 7,422 overlapping group pairs: 5,836 partial, 1,429 nested, 157 identical. None crosses two developers.
- 3,546 streams. 3,076 groups (52.8 %) share a stream with another group; the largest stream joins 65 groups.
- Snapshots per stream: median 4, 90th percentile 22, 99th percentile 130, maximum 917. 763 streams (21.5 %) have one snapshot.
- 9,668 of 47,783 group transitions (20.2 %) skip at least one snapshot of their stream (median 2, 90th percentile 19, maximum 420).
- 1,439 distinct texts appear under more than one edit ID (2,924 IDs): 1,363 inside one stream, 76 across streams of one developer, **0 across developers**.

All of these equal the † values of run_0002 §3.1.

**Merge points** (new in this notebook, §2.5; table `results/01_trajectory_units_merge_adjacency.csv`)
- 34,194 stream transitions: 30,212 (88 %) are kept by a group, meaning some group holds both snapshots. The other 3,982 (12 %, in 445 streams) are created by the merge, meaning no group holds both.
- Median similarity 0.991 (kept) and 0.990 (merge-created); median gap 54 s and 50 s.
- Below 0.5 similarity: 3.2 % of kept transitions and **8.6 % of merge-created ones (+5.4 points)**. The 10th percentile is 0.81 and 0.54. 82 of the 445 streams hold a merge-created transition below 0.5.
- The reading rule, fixed before the run, accepted at most +1 point. **It fails.**
- Checks that are now asserts: a shared ID never differs in timestamp, AI flag or developer; every text conflict is a one-line redaction difference; a transition kept by a group is exactly a group transition that skips no stream snapshot.

**Split** (seeded, developer-disjoint, stratified by snapshots per developer)

| Split | Developers | Streams | Groups | Snapshots | Share of snapshots | Top developer's share | Top 10's share |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 913 | 2,797 | 4,736 | 30,586 | 81.0 % | 5.9 % | 23.1 % |
| validation | 114 | 353 | 485 | 3,212 | 8.5 % | 12.7 % | 53.4 % |
| test | 114 | 396 | 610 | 3,942 | 10.4 % | 20.6 % | 61.2 % |

- No snapshot, stream, group or text crosses splits (asserted).
- LLM-labelled groups: 61 / 11 / 7 in train / validation / test (418 / 70 / 51 labelled transitions).

**Gaps and sessions**
- 34,194 gaps between consecutive stream snapshots; median 54 s. 1,366 are ties (0 s) and 608 are 1–9 s: 5.8 % break the published 10-second capture rule [P §2].
- Of the ties, 1,264 (93 %) are identical to the previous snapshot; of the 1–9 s gaps, 27 are identical, but the median similarity of all short gaps is 1.000 and only 19 fall below 0.9.
- Kernel density of log10 train gaps: typing mode ≈ 30 s, overnight mode ≈ 21 h, valley at **6.95 h** (Scott bandwidth). Half bandwidth: 7.9 h; double: 6.1 h; validation split alone: 5.8 h. Density at the valley is 0.51 of the overnight peak.
- Sessions: 5,776 at the valley, 5,920 at 5 h, 5,728 at 8 h. At the valley, 1,870 sessions have one snapshot and 980 one transition; sessions with ≥ 3 transitions hold 92.9 % of transitions; the longest has 385 snapshots; Σn² = 1.31 million.

**Continuations and subset**
- 2,405 consecutive stream pairs of one developer: 345 (14.3 %) with similarity ≥ 0.9; 331 of these (13.8 % of pairs) start within 1 h or overlap in time. 459 of 641 time-overlapping pairs (72 %) are below 0.5.
- Train streams with ≥ 2 snapshots: 2,201, of which the 286 with ≥ 22 snapshots hold 61 % of the snapshots. The subset draws 50 per length stratum (200 streams, 4,202 snapshots; inclusion probability 0.065–0.175).
- Runtime: under 6 s of computation on all the data; peak working set 3.6 GB.

## 4. Interpretation

1. **A snapshot is one observation; a stream is the independent unit.** Confidence: high. The field check shows that a shared ID is one stored observation; overlap never crosses developers; and identical text never crosses developers. Resampling, cross-validation and splitting must therefore use streams or, better, developers.
   - The ordering check in run_0002 is **not evidence** for this. It found that shared IDs appear in the same order in all 7,422 pairs. But a shared ID has the same timestamp in every copy, and every ordering sorts on (timestamp, ID), so that check could not have failed.
   - "One shared ID = one capture" is inferred from the data. We have not seen DECODE's own definition of `edit_completion_id`.
2. **"A stream is one file" is not shown at the merge points.** Confidence: medium that a problem exists; unknown what causes it.
   - What holds: the links themselves are sound, because a shared ID is one capture. The streams are still valid as leakage and resampling units, because they never cross developers.
   - What is in doubt: the new transitions that the merge creates have almost three times the share of very dissimilar steps (below 0.5).
   - Two explanations remain: (a) a group holds a second file that passed DECODE's header filter, and the merge interleaves the two files; (b) one file changed a lot between two states that no group saw together. This test cannot separate them.
   - This matters for next-edit evaluation. If (a) is true, some anchors would be scored against a snapshot of another file.
3. **The redaction conflicts are harmless for editing history.** Confidence: high (all 83 checked). The kept-copy rule is a privacy choice, not a finding.
4. **The split is sound, but validation and test are concentrated.** Confidence: high for the fact. With 114 developers each, one developer holds a fifth of test. Any test-split metric will be dominated by a few developers, so its uncertainty must come from resampling developers. This is a property of DECODE (heavy-tailed developer activity), not of the seed. Re-drawing until it looks balanced would tune the split to the data.
5. **The overnight cut is robust.** Confidence: medium-high. The valley is shallow and moves by about ±1 h with the bandwidth and the split, but the number of sessions moves by less than 3 %.
6. **Short gaps are duplicate captures or tiny edits, not file switches.** Confidence: high, now on all 1,974 cases (run_0002 had 37). Ties are duplicates that the exact-repeat collapse will merge; 1–9 s gaps are tiny real edits.
7. **Most sessions are tiny, most transitions are in long sessions.** Confidence: high. An unstratified sample of transitions mostly measures long sessions.
8. **Continuation links are a plausible but unproven merge.** Confidence: medium. A short gap plus high similarity marks likely continuations; time alone does not (72 % of overlapping streams are different files).

## 5. Implications for data engineering

- **Use the units built here everywhere:** `observations` (one row per snapshot, with stream, session, split and flags) and `group_obs` (raw row → snapshot → stream position). They live in `outputs/data_engineering/01_trajectory_units/`.
- **Map every LLM label to an interval of stream steps** (notebooks 04 and 05): 20 % of group transitions skip stream snapshots.
- **Fit on train, apply to all.** The session cut is 6.95 h (train valley); notebooks 05 and 06 must likewise fit only on train (and validation for tuning).
- **Resample by developer** in every interval estimate; in evaluation design (notebook 08), report effective sample sizes and consider a per-developer cap on anchors.
- **Collapse ties as exact repeats** (notebook 03). Leave the 1–9 s gaps flagged until notebook 05 tests whether collapsing them moves a boundary.
- **Keep continuation links as links.** Decide on merging after notebook 05.
- **Single-snapshot streams (763) and sessions (1,870)** cannot form an evaluation example; they stay as counts.
- **Open decisions for the researcher**
  - Accept the developer concentration of validation and test, or re-define the split (for example, holding out heavy developers deliberately), knowing that any re-draw is a data-informed choice.
  - Whether to merge continuation links.
  - **How to treat the merge-created transitions below 0.5** (8.6 % of them, about 1 % of all stream transitions).
    - A cheap next test can separate the two explanations. After such a step P → Q, does the stream return to text like P (Q was a second file), or do later states stay like Q (a real large edit)?
    - Until this is decided, notebooks 02–08 use the streams as built.
  - If anyone can read the DECODE dataset card (access needs approval): what exactly is `edit_completion_id`, and how are snapshots assigned to groups?

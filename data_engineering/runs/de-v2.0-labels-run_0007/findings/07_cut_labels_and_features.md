# 07 · Cut labels and features: findings

Date: 2026-12-14; interpretation of this run 2026-12-19. Notebook: [`notebooks/07_cut_labels_and_features.ipynb`](../notebooks/07_cut_labels_and_features.ipynb).
Tables: `results/07_cut_labels_and_features_*.csv`. Code: `src/nep_data/cut_labels.py`, tested in
`tests/unit/data_engineering/test_data_continuity.py`. Rule: [`protocol.md`](../protocol.md) DR-07.

**Status: run `de-v2.0-labels-run_0007`** ([run note](../../../runs/de-v2.0-labels-run_0007/README.md)). The labels are those of `run_0007`. They are repeatable, and
their accuracy is not known.

## 1. Question

What do the teacher's intent-cut labels look like on the distinct steps?
- **Rates.** How often does the teacher cut and abstain?
- **Stability.** How stable is the teacher?
- **Representativeness.** How far do the labelled steps differ from the steps the detector will score?
- **Signal.** How strongly does each declared feature relate to a cut on its own?

**Why it matters.** The detector of notebook 08 learns from these labels. They are weak supervision from one model,
drawn unevenly from reserved developers ([`docs/data-engineering.md`](../../../../docs/data-engineering.md) §8). Their
rate, stability and representativeness bound what the detector can claim.

## 2. Data read

- **Distinct steps** of notebook 04, with notebook 02's member-level locations and notebook 05's syntax.
- **Labels.** `run_0007` (trajectory_v3, 32 windows) has 302 labels. The repeat `run_0008` labels the same windows
  with the same prompt.
- **Weights.** w = 1/π, from the windows' inclusion probabilities.
- **Population.** 32,757 substantive distinct steps, excluding each stream's first substantive step.
- **Bootstrap.** 1,000 resamples of developer clusters, `BOOTSTRAP_SEED` = 20261216.

## 3. Observations

**The labels:**
- **Placement.** 259 of the 302 labels fall on population steps. The rest fall on:
  - non-substantive steps (10);
  - first substantive steps (17);
  - collapsed repeat captures (16).
- **Classes.** Among the 259: 42 yes, 193 no and 24 unclear, from 19 developers. The 235 decided labels come from 18
  developers in 16 developer clusters, and the 42 "yes" among them from 12 developers in 11 clusters
  (counted from the table `cut_features/features.parquet`).
- **Leakage guard.** No labelled developer is in test, and all are reserved (asserted).

**The teacher cuts about one decided step in five, and is stable:**
- **Cut rate.** It is 17.9 % unweighted and 19.0 % weighted. The weighted `unclear` share is 7.2 %.
- **By stratum.** Large JS/TS files have the lowest cut rate (10.8 %) and the highest `unclear` share (19.6 %).
- **Repeat run.** It agrees on 95.8 % of steps, with κ = 0.90 for "yes" and 0.79 for "unclear".

**The labelled steps are not representative on 11 of 19 features** (|SMD| > 0.1):

| Feature | Labelled (weighted) | Population outside test | SMD |
|---|---:|---:|---:|
| large_file | 0.090 | 0.177 | −0.26 |
| blocks_only | 0.284 | 0.398 | −0.24 |
| dissimilarity | 0.043 | 0.070 | −0.22 |
| log_units | 1.021 | 0.932 | +0.19 |
| ai_possible | 0.000 | 0.014 | −0.17 |
| switch_yes | 0.060 | 0.027 | +0.16 |

**Gap, size and dissimilarity carry most of the single-feature signal** (decided labels only):

| Feature | AUC | 95 % interval | Share non-zero, yes / no |
|---|---:|---|---|
| log_gap | 0.82 | 0.77–0.88 | |
| log_line_work | 0.78 | 0.70–0.88 | |
| dissimilarity | 0.76 | 0.66–0.84 | |
| log_units | 0.70 | 0.60–0.82 | |
| prev_log_gap | 0.65 | 0.53–0.72 | |
| valley_pause | 0.62 | 0.57–0.70 | 26 % / 3 % |
| mid_edit | 0.56 | 0.47–0.66 | 38 % / 27 % |
| switch_yes | 0.52 | 0.48–0.56 | 7 % / 3 % |
| ai_seen | 0.47 | 0.45–0.50 | 0 % / 6 % |

## 4. Interpretation

1. **The teacher is a stable instrument at this prompt.** Confidence high for stability.
2. **Whether it is right is open.** The first human round labelled 60 steps of this same run and was rejected: people
   agreed with each other too little (alpha 0.365, 95 % interval 0.086–0.499, against a limit of 0.5 set in advance).
   - On the 34 steps that people settled, the teacher gave their label on 88 %. Always answering "no" would give it on
     82 %.
   - The round neither confirms nor refutes the labels
     (`llm-trajectory-analysis/findings/v3_light_r1.md` on `feat/v3-light-r1`, commit `9bfbe52`).
3. **A cut, to the teacher, mostly follows a pause and a larger, more different edit.**
   - This matches the definition of a new objective.
   - It also means a detector can rely on cheap timing and size features.
   Confidence medium: 42 positives from 12 developers.
4. **The detector will extrapolate most on large files and module-level scripts.** These are underrepresented among
   the labelled steps. Its rates there are the least supported. Confidence high that the shift exists; its effect
   on the cuts is unmeasured.
5. **AI insertions are never cuts here.** An insertion may continue the work it was requested for. Confidence low: 12
   AI-labelled steps among the decided labels.

## 5. Implications

1. **Fit the detector with the declared features and the ladder of notebook 08,** without dropping the weak
   features. The penalty shrinks them, and dropping them now would select on this table.
2. **Report detector results by size band.** Large files are where the labels are thinnest.
3. **Raise the coverage of large files and blocks-only scripts in the next labelling,** if its sampling can still
   change. Otherwise, weight the evaluation of cuts there as least certain.
4. **These labels cannot pass notebook 08's adequacy gate.**
   - About 30 % of 42 "yes" labels go to detector-test, well under the required 40.
   - Every detector result of this run is provisional.
5. **Call the labels the teacher's cuts,** not developers' intent, wherever results are reported.

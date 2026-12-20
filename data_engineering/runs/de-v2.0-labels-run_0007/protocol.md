# Data-engineering protocol: measurement contract, construction rules and decision rules

Date: 2026-12-14. This protocol was written before notebooks 03–12 were run. Notebooks 01 and 02 had already run, on
the labelling branch (`feat/llm-trajectory-analysis`), and the EDA had read every developer. The rules below are
fixed in advance:
- A rule changed after its data has been seen is reported as exploratory, and the change is recorded with its
  reason.
- When the production labels arrive, the label-dependent notebooks (06–12) re-run under the same rules.

It applies the guiding principles of [`docs/data-engineering.md`](../../../docs/data-engineering.md) (the "doc" below)
to DECODE. It builds on the EDA's data-level decisions D1–D10
([`eda/findings/consolidated_findings_and_decisions.md`](../../../eda/findings/consolidated_findings_and_decisions.md),
the "EDA" below).

**Sources.**
- Numbers quoted here come from the EDA, from notebooks 01–02, or from the pilot labels (`run_0007`).
- Results of the archived exploratory round ([`archive/de-exploration-v1/`](../../archive/de-exploration-v1/README.md)) are cited as leads only.

## 1. Measurement contract (doc §4)

| Decision | This project's choice |
|---|---|
| Target population | Recorded editing histories of one file in DECODE: the clean streams of D1–D10. Families are Python, JS/TS and "unknown" (its own stratum). Final claims describe the test split's developers. |
| Prediction opportunity (anchor) | Every distinct state of a stream except its last. The model may see only states at or before the anchor, from the same stream. How many it sees is the evaluation's context cap. |
| Immediate reference | **The next distinct state** of the stream (§2, rule T). |
| Edit representation and matching | The evaluation's (`nep_eval`). Data engineering supplies full texts and keys. |
| Persistence | The evaluation's. Data engineering supplies, for each anchor and horizon, the exposure that was observed and whether tracking is supported. |
| Horizon clock | Distinct states, h ∈ {1, 2, 4, 8}. Raw captures, elapsed time and edit work are recorded beside each window (§2, rule W). |
| Eligibility and missingness | One status per anchor and h: `observed`, `censored_end_of_stream`, `unresolved_artifact_switch` or `unresolved_continuity` (§3, DR-06). |
| Aggregation | Developer-balanced: each developer's anchors carry a total weight of 1, shared equally (§2, rule A). |
| Uncertainty | The resampling unit is the **developer cluster**: the EDA's 30 content clusters (5 shared distinctive lines), and every other developer alone. |
| Scope of claims | Observed textual persistence at recorded states within one stream. It is not functional correctness, intent or productivity. |

**What does not end follow-up** (decision of 2026-12-14):
- Intent cuts describe behaviour and support stratified analysis.
- Session boundaries describe temporal structure.

Neither ends persistence follow-up. Follow-up ends at the declared horizon, or where the observations no longer support
tracking the relevant edit. Observed losses stay losses, and unsupported outcomes stay unresolved.

## 2. Construction rules (doc §12)

**T · Target policy.**
- The target is the next **distinct** state: consecutive captures with identical text are collapsed into one state.
- The collapsed state keeps its member keys, its multiplicity, and its first and last times.
- The raw-capture target can always be recovered, because no capture is lost.
- Why: identical consecutive captures are mostly duplicate records. 1,264 of 1,366 zero-second ties are identical
  (exploration lead). The EDA counts 1,266 developer steps that change nothing. Kept as targets, they would be "no-edit" targets created by
  the recorder.
- Every anchor records `target_policy = "next_distinct_state"`.

**A · Anchor selection and weights.**
- Every distinct state except a stream's last is an anchor (`selection_reason = "every_distinct_state"`). Nothing
  is thinned.
- The weights are separate columns, each summing to 1 per developer:
  - `w_developer` (primary): the developer's anchors share the weight equally;
  - `w_developer_work` (sensitivity): shares proportional to the target's line work;
  - `w_anchor` = 1, for reference only.
- Segments, sessions and cuts never change a developer's total weight.
- Dense stretches of recording still yield more anchors within a developer. Results are therefore also reported by
  **target-size bin**, which is set in advance on the target's line work: 0, 1, 2–5, 6–20, 21–100, > 100.

**W · Window clock and exposure.**
- A window of h steps ends at the h-th distinct state after the anchor (`window_policy = "h distinct states"`).
- For each anchor and h, the observed exposure is recorded:
  - raw captures spanned;
  - distinct states spanned;
  - elapsed seconds;
  - cumulative step line work $u_h = d(x, y_1) + \sum_{\ell=2}^{h} d(y_{\ell-1}, y_\ell)$, the metric-10 progress
    (`nep_eval.diffs.line_work`), where x is the anchor and y₁ … y_h are the distinct states after it;
  - net line work $d(x, y_h)$;
  - dropped capture defects bridged;
  - ties of unknown order on the path.
- These quantities are not interchangeable, so all are kept.

**R · Reversals and missingness.**
- Only consecutive repeats are collapsed, so A → B → A stays a change followed by its restoration.
- A step that bridges a dropped snapshot keeps its count. Bridging is never read as direct succession.

**V · Version.**
- Every anchor and the export manifest carry `construction_version = "de-v2.0"`, together with the provenance hashes
  of the upstream tables.
- A change of rule gives a new construction version. A change of labels gives a new run of the same version (§4).

**Construction audit** (doc §12, "Validate the constructed data").
- At every transformation (notebooks 04, 06, 10 and 12), a table compares before and after on:
  - counts;
  - the target-size distribution;
  - anchors and weights by source;
  - follow-up.
- The groupings are family, size band, target-size bin and reversal presence. Reversal presence means the step's
  target text equals an earlier, non-adjacent state, or the step carries the EDA's A-B-A flags.

## 3. Decision records (doc §15)

Each record names the threat to measurement, the rule, its evidence, an alternative, its validation and what happens
when it fails. The settings are those of each notebook's `parameters` cell.

### DR-01 · Clean streams (adopted: notebook 01)
- **Rule:** the EDA's D1–D10, through `nep_data.clean_streams`. The counts equal EDA notebook 12's.
- **Coverage:** 36,479 of 37,740 snapshots (96.7 %), in 3,265 streams, with 41,834 states and 38,570 steps.
- **Decision:** adopt. The labels are keyed on these steps.

### DR-02 · Locations (adopted: notebook 02)
- **Rule:** member-level units through tree-sitter. The location switch is a feature, not a cut.
- **Coverage:** 89.3 % of substantive steps are mapped.
- **Decision:** adopt. A step's location status, units touched and switch are detector features (DR-08).

### DR-03 · Splits
- **Threat:** leakage between training and evaluation through shared developers or shared content (doc §16.2).
- **Rule:**
  - **Unit.** The developer cluster.
  - **Bins.** Developers are binned by their clean states at the quartiles and the 90th percentile.
  - **Draw.** Within each bin, the units are shuffled once (`SPLIT_SEED`). Test then takes units in that order until it
    holds round(0.10 × the bin's developers). Validation takes the next units the same way. Train takes the rest.
  - **Reserved developers.** Every developer in a labelling run's `reserved_developers.csv`, and that developer's
    whole cluster, is never put in test.
  - **No re-draw.** The draw is not repeated to improve balance.
- **Validation:**
  - No developer, cluster, stream or text crosses splits.
  - No labelled or reserved developer is in test.
  - Shares by family and size band are reported, with the top developer's share per split.
- **Alternative:** re-splitting with more test developers. It is not taken, so the proportions stay the paper's.
- **Failure mode:** test is concentrated in a few heavy developers. The developer-balanced weights and
  cluster resampling address this in analysis.

### DR-04 · States and the observation clock
- **Threat:** duplicate captures create targets that the recorder made, not the developer (doc §7, §12).
- **Rules:**
  - Rule T (collapse of consecutive exact repeats).
  - **Key mapping.** A collapsed step joins the last member of one state to the first member of the next. It is
    therefore exactly one changed clean step, and label keys survive (asserted).
  - **Presentation flags** are set, never collapsed:
    - `fmt_tokens_equal`: `nep_data.formatting`'s token rule. Comments are content, and whitespace inside strings counts;
    - `comment_only`: equal once comments are removed, but not before;
    - the EDA's `whitespace_only`. Its disagreement with `fmt_tokens_equal` is reported.
  - Whether these steps are no-edit targets is the evaluation's diff-policy decision.
  - **Sessions:** `session_id` counts the pauses at or above the EDA's gap valley (25,740 s) so far in the stream. It is
    descriptive. The valley's range (6.10–8.11 h) is shown as a sensitivity.
- **Validation:**
  - The collapse loses no distinct text and no A → B → A return.
  - A duplicate capture inserted in a test stream changes the raw count, but neither the targets nor the windows.
  - The construction audit compares snapshots with states.
- **A coarser clock** was tested and not adopted (DR-04b).

### DR-04b · A coarser clock, tested and not adopted (set after data was seen: exploratory)
- **Threat:** the recorder cuts inside one piece of work. A distinct step then holds part of an edit, and the next
  step finishes or fixes the lines it just wrote (doc §5, "observation granularity"). Such a step is a target the
  recorder shaped, and a persistence measure counts its completion as a loss.
- **Why it is recorded as exploratory.** The test was set on 2026-12-18, after two looks at the data:
  - notebook 04's step sizes (median 5 lines);
  - the training-target design's pilot label check on `de-v2.0-dedb4b9b020f`
    (`docs/superpowers/specs/2026-12-18-sft-training-target-design.md` on `feat/fine-tuning`, §5.12). It found that
    next-step blocks are mostly changed again by y₂. The rule below does not read that check.
- **The clock tested: work states** (`nep_data.states.net_work_keep`).
  - Along a stream, the first distinct state is a work state. A later one is a work state once it differs from the
    last work state by at least L lines (`nep_eval.diffs.line_work`). A work step joins two consecutive work states.
  - Rewriting the same lines does not build net change, so churn stays inside one work step. An excursion under L
    that returns vanishes.
  - Distinct states after a stream's last work state are its tail. They are not forced in as a target.
  - L = 1 keeps every distinct state, so it is rule T's clock.
- **The measure: rework.** For a work step x → y₁ followed by a work step y₁ → y₂:
  - the step's lines are the lines of y₁ that x → y₁ touched, as `nep_data.edits.changed_blocks` gives them (a pure
    deletion touches the line where it happened);
  - its rework is the share of those lines that y₁ → y₂ deletes or replaces (`nep_data.edits.rework_share`);
  - on train, each developer's rework at L is the mean over their work steps that have a next work step, and r(L)
    is the mean over developers.
- **Why a knee, not a minimum.** Rework was assumed to have two sources:
  - boundary rework, where the recorder cut inside one edit. It is about a fixed number of lines per boundary, so as
    a share of a step it falls roughly like c/L;
  - revision, where the developer rewrites code they had finished. It does not fall with L, and it is behaviour
    that the persistence metrics exist to measure.

  Under r(L) ≈ r∞ + c/L, the doubling gain Δ(L) = r(L) − r(2L) is c/(2L), half the boundary rework left at L. A
  minimum would coarsen into revision itself.
- **The decision rule**, applied by a notebook cell:
  - **Grid:** L ∈ {1, 2, 4, 8, 16, 32, 64}. L = 128 is computed only to test 64.
  - **Doubling gain, paired by developer:** Δ(L) is the mean over train developers who have rework at both L and 2L
    of their rework at L minus their rework at 2L. Pairing keeps a change in which developers remain out of the gain.
  - **Adopt** the smallest L with Δ(L) ≤ 0.025, so the boundary rework left is about 5 points or less.
  - **Guard:** an L that keeps fewer than half of train's L = 1 anchors is not adopted. The largest grid L that
    keeps at least half is taken instead, also when no L qualifies.
  - The decision uses point estimates. The constants 0.025 and one half, and the doubling grid, are choices.
- **Evidence** (notebook 04, train; finding 04):
  - **The rule adopts L = 1.** Δ(1) = −0.001 (95 % interval −0.004 to 0.003).
  - **Its first comparison is nearly empty.** L = 2 differs from L = 1 only where a step changes one line: 2.6 % of
    distinct steps. L = 2 keeps 97 % of anchors. Δ(1) therefore cannot show rework in steps of a few lines. From
    L = 2 on, Δ(2) = 0.044 and Δ(4) = 0.002, so a grid that started at 2 would adopt L = 4. That keeps 70 % of
    anchors and lowers r from 0.556 to 0.495.
  - **The c/L premise fails.** Rework rises again past L = 8, paired by developer (Δ(8) = −0.025, Δ(16) = −0.048).
    The fit r∞ + c/L has c = −0.017, and its residuals fall, then rise. r(L) lies between 0.48 and 0.66 at every L.
  - **By block** (`nep_data.edits.blocks_touched`), the next step changes again about half of a step's blocks at
    every L from 1 to 32 (0.50 to 0.58, pooled). The share of steps with every block touched falls from 0.45 at
    L = 1 to 0.35 at L = 4 and 0.22 at L = 32, because larger steps hold more blocks. This view approximates a label
    that keeps only blocks kept exactly; it is not the training design's rule.
  - **Reading** (an interpretation, not tested): the next step changes half or more of what a step wrote, whatever
    the step's size. The rework the training design found is then mostly not a product of where the recorder cut.
- **Decision:** keep the distinct-state clock (L = 1). Rule T, the manifest and the export are unchanged
  (`de-v2.0`). The knee at L = 4 under a grid from 2 is not taken, because it rests on the c/L premise, which the
  evidence rejects, and it buys 4 points of rework for 30 % of anchors.
- **Alternatives:**
  - A grid that starts at L = 2: it adopts L = 4, as above.
  - A grid on cumulative line work (exploration lead, notebook 07). It counts churn and undo as work, so a step can
    net to no change, and no-edit targets return.
  - Merging typing runs by time and location. It needs two thresholds, and it picks run ends with hindsight.
- **Validation:**
  - unit tests on hand-made streams;
  - at L = 1, the work steps equal the distinct steps, and every exact return is visible (asserted);
  - every work step changes at least L lines (asserted);
  - notebook 04 asserts that the adopted L is 1, so a re-run that chose another L stops before the suite builds on it.
- **Failure mode:** rework that the recorder's cuts make in steps of 2–3 lines stays in the targets. The panel's
  L = 4 row measures its size: Δ(2) = 0.044.

### DR-05 · Syntax and mid-edit states
- **Threat:** half-typed states differ in difficulty, and a failed parse is not "no structure" (doc §7).
- **Rule:**
  - Each state is parsed with tree-sitter in its stream's family. For JS/TS the grammar is chosen per state, as in
    `nep_data.locations.grammar_for`. Python states are also checked by `ast`.
  - Redaction tags are neutralised before parsing.
  - A step is `mid_edit` when its target has a syntax error within 2 lines of a changed block
    (`nep_data.edits.changed_blocks`).
  - `error_elsewhere` marks a target whose only errors lie further away.
  - `mid_edit` is an attribute and a detector feature, never a filter.
  - "unknown" family: syntax is unavailable, not "no error".
- **Validation:** known-case unit tests; rates by family and size band; overlap with 02's `unreliable`.
- **Limit:** trajectory_v3 has no incomplete-edit tag, so no teacher comparison exists.

### DR-06 · Continuity (kept apart from intent, doc §6)
- **Threat:** follow-up through a change of artifact would turn absence in another file into a false loss.
- **Rule**, per substantive step:
  - **`ends`** when the teacher labels the step `different_file`. Only labelled steps can get it.
  - **`uncertain`** when the step's similarity is below `LOW_SIM` = 0.5 (the EDA's dissimilar flag) and the teacher
    has not labelled it `same_file`, or when the step's order is unknown at a tie.
  - **`continues`** otherwise.
  - Stitches, bridged drops, y₀ steps and steps untestable for capture keep their flags, but do not change status.
  - A-B-A returns over an `ends` or `uncertain` excursion are linked (`return_link`). A link never asserts that
    observation was uninterrupted.
- **Evaluation action:**
  - After an `ends` step, outcomes are unresolved (`unresolved_artifact_switch`).
  - After an `uncertain` step, the primary status is `unresolved_continuity`. The alternative status, `observed`, is
    stored beside it.
  - The two give the bounds K/N to (K + U)/N (doc §13).
- **Sensitivity:** `LOW_SIM` ∈ {0.4, 0.6}.
- **Validation:**
  - a cross-tab against the teacher's `file_identity`, and against reference labels when given;
  - a seeded audit of 30 `uncertain` steps (`AUDIT_SEED`), coded as one file rewritten, a different file, or cannot
    tell. Only aggregate codes are saved;
  - the construction audit of status by grouping.

### DR-07 · Cut labels and features
- **Threat:** the teacher's labels are weak supervision, drawn non-uniformly from reserved developers (doc §8).
- **Rules:**
  - **Labels.**
    - One label per step: the first run in `LABEL_RUNS` that labels it, among rows with `is_context` false.
    - `REPEAT_RUNS` measure teacher reliability only.
    - Every label key must exist among the clean steps (asserted), and no labelled developer may be in test (asserted).
  - **Target.**
    - `cut` = yes is 1 and no is 0.
    - `unclear` is the teacher-abstention set. It is never read as "no", and it is left out of the fit.
  - **Population.**
    - Substantive steps (`nep_data.locations.substantive`) that are not the first substantive step of their stream.
    - Non-substantive steps are "no cut" by rule.
    - The first substantive step starts the stream's first segment by construction.
  - **Weights.**
    - $w = 1/\pi$, where π is the window's inclusion probability.
    - They are used for population rates and thresholds, not in the fit.
  - **Features**, declared here and never chosen by their AUC:
    - $\log(1+\text{gap})$, and the pause at or above the valley;
    - $\log(1+\text{line work})$, and $1-\text{sim}$;
    - the location switch at member level (yes, and unclear, as indicators against no), $\log(1+\text{units touched})$, blocks only, and location unreliable;
    - `mid_edit`;
    - `from_y0`, and the AI step label (seen, unseen and possible, as indicators);
    - family and size-band indicators;
    - the previous substantive step's log gap and log line work (rung R3 only).
- **Validation (descriptive):**
  - teacher rates by stratum and by position in the window;
  - repeat agreement (κ);
  - representativeness: weighted standardised mean differences between labelled steps and all non-test steps,
    flagged above |0.1|;
  - univariate AUCs and Spearman correlations, with developer-cluster bootstrap intervals.

### DR-08 · Cut detector
- **Threat:** a detector that hides an inadequate signal, or is more complex than its gain warrants (doc §9).
- **Data.**
  - Labelled developer clusters are split by `DETECTOR_SPLIT_SEED` into detector-dev (70 %) and detector-test (30 %).
  - Inside dev, 5 folds are grouped by cluster.
  - Features are standardised on the training folds.
- **Model.** L2-penalised logistic regression. It minimises $-\sum_i \ell_i(\beta) + \tfrac{\lambda}{2}\lVert\beta_{-0}\rVert^2$, and leaves the intercept unpenalised. λ ∈ {0.1, 1, 10, 100} is chosen by the inner grouped CV's log-loss.
- **Ladder:**
  - R0: the label-free rule "cut at a pause at or above the valley";
  - R1: LR on log gap;
  - R2: LR on all the declared features except the previous-step pair;
  - R3: R2 plus the previous-step pair.
  - **Adoption:** the next rung is adopted only when the paired out-of-fold gain in average precision has a 95 %
    developer-cluster bootstrap interval above 0.
  - A depth-3 tree is tried only when the adopted rung's reliability-by-decile table misses by more than 0.10 in
    three or more deciles of one feature.
- **Thresholds.** They match rates of the teacher (weighted by 1/π) on the population that the windows sample: the
  substantive non-first steps of the streams of reserved developers.
  - **Primary t** gives the rate yes / (yes + no).
  - **Sparse $t_\text{hi}$** gives yes / (yes + no + unclear), counting `unclear` as no.
  - **Dense $t_\text{lo}$** gives (yes + unclear) / (yes + no + unclear), counting `unclear` as yes.
  - Each threshold is the matching quantile of the model's p over that population. The teacher's own ambiguity
    therefore bounds how many cuts there are.
- **Held-out report**, once, on detector-test. All figures are agreement with the teacher, computed on the sample
  without weights:
  - precision, recall and F1 of `cut`, and average precision;
  - boundary F1 with ±1-step one-to-one matching inside windows (`nep_data.segmentation.matched_boundaries`);
  - calibration deciles;
  - results by stratum and position;
  - error concentration by y₀, AI step, `mid_edit`, size band and family;
  - the predicted rate on teacher-`unclear` steps.
  - The teacher's repeat agreement and reference agreement are reported as separate kinds of evidence.
- **Adequacy gate:** the results are provisional unless detector-test holds at least 40 `yes` labels from at least
  20 developers.
- **Freeze:**
  - refit the adopted rung on all decided labels and apply it to every substantive step of every split;
  - save `p`, `cut_primary`, `cut_sparse` and `cut_dense`, with the standardised coefficients. The coefficients
    describe the score and are not causal.

### DR-09 · Segments and typology
- **Threat:** strata that are artefacts of the descriptor weights, or more complex than a transparent rule (doc §9).
- **Segments:**
  - cuts accumulated within a stream, for each cut variant;
  - a continuity `ends` forces a cut, because trajectory_v3 defines a cut as a new objective or a different file;
  - pauses and `uncertain` steps do not force cuts.
- **Descriptors:**
  - continuous: length in substantive steps, $\log(1+\text{line work})$, $\log(1+\text{elapsed s})$, distinct
    member units touched, `mid_edit` share and AI-insertion share;
  - flags: return present, and opener (the stream's first segment, or one starting at a valley pause).
  - Before clustering, a continuous descriptor with |Spearman ρ| > 0.8 against an earlier one in this list is
    dropped.
- **Rule strata:** opener / single / single + return / multi / multi + return. "Multi" means length ≥ `MULTI_MIN` = 2.
- **Clustering:**
  - PAM on Gower distances over train percentile ranks, K = 2–8, with CLARA (5 samples of about 2,000 segments).
  - A K qualifies when all of these hold:
    - mean silhouette ≥ 0.25;
    - smallest mean Jaccard ≥ 0.75 over 30 re-clusterings of random halves of train developers;
    - every type holds ≥ 5 % of segments from ≥ 30 developers;
    - the silhouette is ≥ 0.05 above that of descriptor-shuffled copies.
- **Adoption:**
  - no K qualifies → the rule strata;
  - a qualifying K agrees with the rule on ≥ 90 % of train segments after best matching → the rule strata;
  - otherwise → the clusters, named after their medoids, with the rule as a sensitivity stratification.
- **Validation:**
  - the share of steps whose stratum changes between cut variants (the consequence check of doc §10);
  - Cramér's V with family, and with developer against a shuffled baseline;
  - teacher label shares per stratum.
- Tables are fitted on train; validation and test are placed with them, frozen.

### DR-10 · Evaluation manifest
- **Rule:** one row per anchor, holding:
  - **identity:** the anchor key, stream position, stream, developer, cluster and split;
  - **target:** the key, the policy, line work, changed characters, blocks, elapsed seconds, captures merged and the
    target-size bin;
  - **window:** exposure and status for each h (rule W, DR-06), under the primary and alternative continuity
    policies;
  - **weights:** rule A;
  - **attributes:** family, size band, window stream, session, segment and stratum for each variant, `mid_edit`, and
    the next step's AI label;
  - **version:** `construction_version`.
- Intent cuts and sessions never shorten follow-up (asserted).

### DR-11 · Adequacy
- **Rule:** for each split × stratum × family, and for each target-size bin, report:
  - anchors and developers;
  - follow-up by h;
  - the effective sample size under each weight scheme,
    $n_\text{eff} = \dfrac{(\sum_i w_i)^2}{\sum_d \left[(1-\rho)\sum_{i\in d} w_i^2 + \rho\,(\sum_{i \in d} w_i)^2\right]}$.
  - ρ is the ANOVA intraclass correlation by developer of the no-change line-Jaccard stand-in, estimated on train and
    validation.
- **Half-width:** $1.96\sqrt{0.25/n_\text{eff}}$. A cell above 0.10 is descriptive only.

### DR-12 · Export
- **Rule:**
  - one `nep_eval` trajectory per stream with at least 2 distinct states. Its steps are the distinct states, and the
    step metadata carry keys, times, multiplicity, drops bridged, session, segments and strata;
  - the manifest names the target and window policies and `construction_version`, with a content-hash version;
  - `anchors.parquet` is the manifest of DR-10.
- **Validation:**
  - the file loads with `nep_eval.data.load_trajectories`;
  - `select_split(..., "developer_disjoint")` passes;
  - `build_schedule` yields exactly the manifest's anchors.

## 4. Re-running with new labels, and saving a run

| Change | Re-run |
|---|---|
| New label runs | Set `LABEL_RUNS` in notebook 06, which owns the setting (07 reads it from 06's provenance). All its runs share one prompt, so a revised prompt replaces the pilot run. Set `REPEAT_RUNS` (07) to repeats under the same prompt, or none. Then re-run 06 → 12. |
| A new reserved set | It would move developers across the frozen test split, so 07 asserts against it. Re-drawing the split is then a new protocol version. |
| A new rule | Record it here as a new decision version, and note in the findings that it was set after its data was seen. |

**A run is one pass of the suite with one set of labels.** Its ID is `<construction version>-labels-<label runs>`, such
as `de-v2.0-labels-run_0007`. Notebook 13 saves a finished run in four places, all under that ID. The next run
overwrites none of them:
- **documents:** `data_engineering/runs/<run ID>/`, with the notebooks as run, the findings, results, figures,
  settings, this protocol, the run note (`README.md`) and the record (`run.yaml`);
- **data:** `data/processed/de_runs/<run ID>/`, read-only, with every table and label file, and their hashes in
  `run.yaml`;
- **code:** the git tag of the same name;
- **export:** `data/processed/nep_de_v2/<version>/`. Notebook 12 writes a version once. If the version exists, it checks
  that its content is the same and leaves the files untouched, or stops.

**Every run has a run note.** It states which results depend on the labels, the limits of the labels and the methods,
and what the run may and may not be used for.

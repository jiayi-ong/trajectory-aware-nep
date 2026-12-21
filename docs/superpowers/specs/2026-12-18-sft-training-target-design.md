# SFT for the training-target experiment — design

Date: 2026-12-18. Branch: `feat/fine-tuning`.

**Amended** by [`training/decisions/2026-12-19-twenty-hour-design.md`](../../../training/decisions/2026-12-19-twenty-hour-design.md): the training anchors, the learning-rate search, the hours, the scoring settings and the interaction test. Where the two differ, the decision record holds.

Labels used below:
- **[Decided]**: settled in the design conversation.
- **[Proposed]**: a concrete choice made while writing this design, open to correction.
- **[Builder]**: left to whoever implements it.
- **[Deferred]**: deliberately not decided yet, with a stated deadline.

Notation follows `docs/project-context.md`: for an anchor, `x` is the current code state, `y_h` the observed state `h` recorded steps later, and `y_1` the next state.

## 1. Intent

The project asks whether next-edit prediction (NEP) models that look good on conventional, end-state metrics also look good on trajectory metrics, which measure whether predicted edits persist and anticipate later work.

This design builds the training side of one experiment: **does training on trajectory-informed labels change how a model scores on trajectory metrics, compared with how it scores on end-state metrics?** **[Decided]**

The experiment is a 2 × 2: training target (end-state vs trajectory-informed) × metric family (end-state vs trajectory). The quantity of interest is the interaction. Switching the training target should be read by how much each metric family moves, compared on the same anchors. One arm alone cannot be read. For example, a lower trajectory score for the end-state arm could simply mean the trajectory metrics are harder.

A secondary, descriptive use of the same models: do the two metric families order the trained models differently? The existing ranking-flip analysis (`evaluation/methods/ranking_flips.md`) answers this and is reused.

## 2. Goals, non-goals, anti-goals

**Goals**
- A minimal LoRA SFT pipeline, orchestrated by notebooks, for ~1.5B models on one T4 or one L4, on Colab or on a GCP virtual machine with the same notebooks.
- Two training arms that differ only in their labels (§5.1), two model families, and three seeds per arm.
- A small learning-rate search per family and arm, whose winning trial continues as the main run.
- Training that survives Colab disconnects and machine restarts: every run resumes from its storage folder.
- Adapters that the existing `nep_eval` inference, scoring and analysis can evaluate, with two small additions (§9).

**Non-goals**
- Multi-GPU or distributed training.
- Asynchronous collaboration: shared registries, locks or shared study databases. Each GPU runs on its own; coordination is static files in git (§6.3).
- Bayesian or Optuna search. With three trials per arm, a grid is the search.
- Searching LoRA rank, alpha, batch size or schedule shape.
- Models above about 2B parameters, quantized training, or models with non-standard layers.
- Outputs other than one complete next file, such as several future states or diffs.
- Validation by generation. Validation uses loss only, to save GPU time.

**Anti-goals: these would make the work a failure even if it runs**
- The training arm lines up with anything other than the label. Hardware, anchors, data order, budget, prompt, seed and hyperparameter search procedure must all match within a family.
- Anything chosen by test-split results.
- The main metric chosen after any model has been scored (§5.10).
- Silent changes: a different precision, budget, model revision or data table on resume.
- A loss whose value depends on how a step is split into microbatches.

## 3. Constraints

- **Compute [Decided].**
  - **Colab:** one T4 (16 GB, no bf16) and one L4 (24 GB), with 24 hours of training and 12 hours of scoring on each. Colab sessions disconnect, so a 24-hour budget spans several sessions.
  - **GCP:** $100 of credit and a quota of one GPU at a time across the project (`GPUS_ALL_REGIONS = 1`).
- **Where each family runs [Decided].**

  | Family | Training | Scoring |
  |---|---|---|
  | DeepSeek-Coder (T4) | GCP T4 virtual machine, to the 2-pass cap (§5.8). The Colab T4 is the fallback. | GCP T4 |
  | Qwen2.5-Coder (L4) | Colab L4 | Colab L4. If the whole test population does not fit in 12 hours, the family is scored on a GCP L4 instead (§5.10). |

  - **Why the T4 family goes to GCP:** more hours help only where the 2-pass cap does not already bind. On Colab, the L4 family reaches the cap and the T4 family gets about 1.4 passes. On GCP the T4 family also reaches the cap, and it runs without disconnects.
  - **Rules [Decided]:**
    - **One platform per family for training:** all six runs of a family train on one platform. A run never moves between Colab and GCP partway through.
    - **One platform per family for scoring:** all seven models of a family are scored on one platform, at the family's precision. It may differ from the training platform.
    - **Machine type:** on-demand virtual machines, not Spot. The credit covers on-demand, and a stopped Spot machine must be restarted by hand. It is also unconfirmed whether Spot GPUs fall under the one-GPU quota.
    - **Cost control:** the virtual machine is stopped between runs, because a running machine bills even when idle. Billing alerts are set at $50 and $80.
  - **Credit plan [Proposed]**, from the throughput estimates of §5.8 and list prices on 2026-12-18. The T4 costs $0.35 per hour plus a $0.19–0.38 per hour host machine; an L4 machine costs about $0.71 per hour.

    | Use | GPU hours | Cost |
    |---|---|---|
    | GPU test run on the pilot export, before any real run (§8) | ≈ 2 | ≈ $2 |
    | T4 family training (§5.9) | ≈ 32 | $18–24 |
    | T4 family scoring | ≤ 12 | $7–9 |
    | Reserve: more T4 hours if throughput is lower than estimated (§5.9) | | ≈ $15 |
    | Possible: L4 family scoring on GCP (§5.10) | ≤ 12 | ≈ $9 |
    | The 100 GB disk, which bills while the machine is stopped | | ≈ $0.35 per day, so ≈ $5 over two weeks |

    The total is about $55–65. The rest covers estimates that turn out wrong. `gcp.sh delete` ends the disk cost once the results are pulled.
- **Precision [Proposed].** The T4 family uses fp16, because the T4 has no bf16. The L4 family uses bf16.
  - **Why not fp16 on both:** fp16 everywhere was chosen to keep runs comparable across GPUs. One family per GPU (§5.2) removed that need, since families are never compared.
  - **Why bf16 on the L4:** the repository's own Qwen2.5-Coder-1.5B inference config (`evaluation/configs/inference/synth-qwen2.5-coder-1.5b-cap3.yaml`) avoids fp16 because of overflow risk.
  - **What stays fixed:** every run and every scoring pass within a family uses the same precision.
- **Output contract.** The model writes one complete next file after the prompt of `basic_diffs_v1`. `fenced_v1` parses it: the file, then `"\n"`, then the closing fence.
- **Code dependencies.** `main` lacks the retention rule and the temporal metrics. **[Proposed]** Merge `feat/eval-pipeline` into `feat/fine-tuning` before implementation. That branch holds:
  - `retention_v1`;
  - the temporal metrics;
  - the current inference, scoring and analysis notebooks with their Colab setup;
  - the ranking-flip analysis.
- **Data dependency.** The data-engineering export (`data/processed/nep_de_v2/<version>/`) supplies three files:
  - `trajectories.jsonl`;
  - `manifest.yaml`;
  - `anchors.parquet`, with per-anchor follow-up status for h ∈ {1, 2, 4, 8} and the developer-cluster split.

  Its label-dependent notebooks currently run on pilot labels, so the export is provisional. A new export version means retraining.
- **Step size belongs to data engineering [Decided].** Normalizing the edit distance between snapshots is data engineering's job. Training reads the states and the window clock as the export declares them (`target_policy`, `window_policy`). The labels add no normalization of their own: k counts exported steps.
- **Data readiness [Decided].** GPU training waits for three things:
  - the production labels;
  - data engineering's normalization of edit distance between steps;
  - the hand-check of `retention_v1` on DECODE.

  The 24-hour budget leaves no room for a second round, so training starts only on data that is meant to be final.
  - **Note:** in the pilot construction (`de-v2.0`), only exact repeat captures are collapsed. Step sizes are recorded but not normalized. When the production labels arrive, its plan re-runs notebooks 06–12 only, which leaves the states unchanged.
  - **CPU work can start on the pilot export** (`de-v2.0-dedb4b9b020f`), but its outputs are discarded:
    - code and tests;
    - `00_prepare_data`;
    - the label check of §5.12.
- **Provisional retention rule.** `retention_v1` passed the simulator check (sensitivity ≥ 0.986, specificity 1.0). It has not been hand-checked on DECODE, and moved or re-indented code is untested. Any label built on it inherits this status.
- **Project rules.** The rules of `CLAUDE.md` and `docs/project-context.md` apply. These include adapter identity and checksum in provenance, separate random seeds, saving the effective config, and no code text in git.

## 4. Approaches considered

| Question | Options | Chosen and why |
|---|---|---|
| What the experiment leads with | (a) Metric claim: trajectory metrics change model rankings. Needs many diverse models. (b) Training claim: trajectory-informed training changes the balance between metric families. Needs matched arms and seeds. | **(b) [Decided].** It is an intervention, and its models also feed (a) as a secondary analysis. |
| Where model variants come from | Hyperparameter-search variants analysed with ANOVA, or deliberate arms × families × seeds. | **Arms × families × seeds [Decided].** Search variants are near-copies, so their errors are correlated and they inflate the sample size. Filtering on validation narrows the range of scores. ANOVA on per-anchor values does not fit pooled metrics such as micro-F1 and survival, and it does not test disagreement between metric families. |
| Training target of the trajectory arm | (A) `y_1`. (B) Durable next state. (C) `y_h` for mixed h, with h stated in the prompt. Several future states in one output. DECODE-style last state. | **A vs B [Decided].** These are the smallest contrast that keeps the output contract: same input and format, and only the edits in the label differ. C changes the prompt and teaches larger edits; it is the fallback if B proves unusable. Multi-state outputs break the contract. "End-state" here means `y_1`, not the last state of the episode. |
| Variants of B's label, measured on the pilot export (§5.12) | (1) B as defined. (2) B at k = 3, which the metric assessment recommends for stable F1 when capture density varies. (3) A step-size label: keep a block that survives 10 more changed lines. (4) The revised next edit: the next edit's spots as they stand at `y_2`. (5) Undo-only: drop a block only when its spot is back to `x`. | **(1) [Decided].** Options (2)–(4) correct for step size, which belongs to data engineering (§3). Option (5) changed only 8% of pilot examples, so it leaves almost no contrast with A. It also departs from the evaluation's retention rule, which counts any later change as a loss. |
| Hardware | L4 only, or T4 and L4 with one family per GPU. | **T4 and L4 [Decided].** One family per GPU puts the hardware within the family, never across arms. Cost: families cannot be compared with each other. |
| How the GCP machine is set up | (A) Shell scripts calling `gcloud`, plus a boot script on one virtual machine. (B) Terraform for the machine and budget, with the same boot script. (C) A Vertex AI Workbench instance (managed JupyterLab). Vertex AI training jobs were dropped: they need container images and would turn the notebooks into jobs. | **(A) [Decided].** It needs only the `gcloud` already installed. B adds a tool and a state file for one machine. C's idle shutdown watches notebook activity, so it could stop a headless run, and it would still need a boot script to resume. |
| Use of the GCP credit | (1) Run the T4 family on a GCP T4, same GPU and precision. (2) Move the DeepSeek family to a GCP L4: probably cheaper per example, and bf16, but it changes the family's GPU and precision. (3) Spot machines, at about half the price. | **(1), on demand [Decided].** It changes no part of the design, only where the T4 family runs and its hours. Spot was not needed at this budget (§3). |
| Training loop | (1) Own loop extending entropy-rl's `sft.py`. (2) Hugging Face `Trainer` with entropy-rl's callback. TRL `SFTTrainer` was dropped. | **(1) [Decided].** The loss normalisation, data order and resume are part of the method and stay explicit in our code. With `Trainer` they depend on library internals and version: the averaging over gradient-accumulation steps changed in transformers 4.46, and resume replays the sampler. TRL changes quickly. |
| Hyperparameter search | Bayesian search (Optuna TPE), or a fixed grid. | **Three-point learning-rate grid [Decided].** Three trials per arm leave nothing for a Bayesian search to model. |
| Output budget (`max_new_tokens`) | 1,024 tokens: 47% of training anchors fit, and the test population is 1,592 anchors (74 developers). 2,048 tokens: 71% fit, and 2,711 test anchors (90 developers), but examples are about 1.8 times longer and fewer passes fit. | **1,024 with a third seed [Decided].** Shorter examples leave time for three seeds and for more passes over the data. With 4-state follow-up, the test population shrinks only from 54 to 45 developers. The cost: results cover files whose next state is up to about 3,500 characters. |

## 5. Experimental design

### 5.1 Arms [Decided]

| Arm | Label for an anchor | Notes |
|---|---|---|
| A, end-state | `y_1` | The control. |
| B, durable next state | `x` with only the edit blocks of `x → y_1` that are fully retained (ρ = 1 under `retention_v1`) at every offset 1..k. | The label window k is a config value (`label_window_k`), default 2, counted in the export's steps. Blocks of `x → y_1` are always present in `y_1`, so at k = 2 a block is kept if it is still in place at `y_2`. A block the developer revises counts as lost, just as one they undo, as in the evaluation's trajectory metrics. |
| Reference | none (the untrained base model) | Scored only, never trained. |

Building B's label needs one new function: apply a subset of the `diff_v1` blocks of `(x, y_1)` to `x`. It must satisfy two identities: applying all blocks gives `y_1`, and applying none gives `x`.

Consequences of B's labels that must be recorded per example and reported:
- B's label can be a state the developer never had, and it may not parse as code.
- When every next edit is transient, B's label equals `x`, a no-change target. Arm A never has one, because the export collapses repeated states. So B may learn to make fewer edits, and metrics that reward caution would favour it for that reason alone (§5.10).
- Record per example:
  - block counts before and after filtering;
  - whether the label equals `y_1`;
  - whether the label equals `x`.

Stable F1 at k = 2 uses the same rule as B's labels. It is reported as a check that B learned its labels, never as evidence for the claim. Future@W (W = 3, k = 2) partly shares the rule: its first offset is exactly B's label rule.

### 5.2 Model families and hardware [Decided]

| GPU | Family | Base checkpoint |
|---|---|---|
| L4 | Qwen2.5-Coder | `Qwen/Qwen2.5-Coder-1.5B` (base, not instruct) |
| T4 | DeepSeek-Coder | `deepseek-ai/deepseek-coder-1.3b-base` |
| (reserve) | Yi-Coder | `01-ai/Yi-Coder-1.5B` (base), used if a model fails its smoke test |

- Each family is trained and scored entirely on its own GPU type.
- Results are compared within a family only. A difference between families mixes model and hardware, and is not reported as a finding.
- Base checkpoints match the plain-completion prompt, and they avoid each family bringing its own instruction tuning.
- **[Builder]** Pin each model and tokenizer to a full 40-character commit hash before the first run. Confirm these on the model cards:
  - context length;
  - license;
  - whether the model uses grouped-query attention, which drives the KV cache and so the scoring batch size.

  These were filled in from memory, apart from the facts checked for the excluded models.

### 5.3 Seeds [Decided]

- Three seeds per arm per family: 0, 1 and 2.
- A seed fixes both the data order (§5.4) and the LoRA initialisation.
- Both arms of a seed use the same seed, so they share both.
- **What three seeds show.** Whether the arm effect keeps its sign from run to run. They give only a rough idea of the variance between runs.

### 5.4 Training population and data order [Decided]

- **Anchors:** train-split anchors whose status in `anchors.parquet` is `observed` at h = 1 and h = 2. Arm B needs `y_2`.
- **Fit:** both the A and the B example of an anchor must fit the budget:
  - the prompt ≤ `max_input_tokens` after `basic_diffs_v1` drops the oldest diffs;
  - the target, including `"\n"` and the closing fence, ≤ `max_new_tokens`.

  The evaluator can never produce a longer target, so training on one would teach outputs that scoring cannot accept.
- **Round-trip check:** `parse_fenced_v1` applied to the target must return the label exactly. A label holding a line equal to the fence fails this and is excluded.
- **Same budgets as scoring.** `context_cap`, `max_input_tokens` and `max_new_tokens` are read from the scoring inference config, so training and scoring cannot drift apart.
  - `max_new_tokens` is 1,024 **[Decided]**. It binds hardest.
  - `context_cap` and `max_input_tokens` are **[Proposed]** at 3 and 4,096.
- **Measured in the pilot export `de-v2.0-dedb4b9b020f`.** Token counts below assume about 3.4 characters per token; `00_prepare_data` measures them with each tokenizer.
  - **Train:** 24,623 anchors (763 developers) are observed at h = 1 and h = 2. The median `y_1` is 3,915 characters.
  - **Fit at 1,024 output tokens** (≈ 3,500 characters): 11,515 anchors (47%, 518 developers).
- **One list per family.** Token counts depend on the tokenizer, so each family gets its own anchor list. Within a family, both arms use the same list.
- **Exclusions:** counted by reason (follow-up, prompt overflow, target too long, round-trip failure) and saved with the table.
- **Data order:** a seed-determined permutation of the family's anchor IDs, saved as `order.json` in the run folder. Optimizer step `s` trains on positions `16s … 16s+15`. Both arms of a seed read the same file. Resuming continues at the saved position, with no reshuffling, repetition or skipping.
- **Repeat passes.** If a budget ever exceeds one pass, the next pass uses a fresh permutation from a recorded derived seed.

### 5.5 Validation [Decided: what is measured; Proposed: sizes]

- **The subset.** **[Proposed]** 500 validation-split anchors with the same eligibility, drawn once with a recorded seed per family. Both arms use the same anchors, each with its own labels.
- **What is measured:** the negative log-likelihood (NLL) per target token, reported separately for three groups:
  - **changed tokens:** tokens on lines the label inserts or replaces relative to `x`. A deletion leaves no tokens in the label, so the first label token after each deleted run also counts as changed; that is where the model must skip the deleted lines.
  - **copied tokens:** all other target tokens.
  - **all target tokens.**

  Most target tokens copy `x`. So the loss over all tokens flattens early, while the changed tokens are still improving.
- **Selection criterion:** changed-token NLL, measured on each arm's own labels.
- **Check interval:** **[Builder]**, for example every 1,000 training examples.

### 5.6 Learning-rate search [Decided]

- **The grid:** for each family × arm, train with learning rate 1e-5, 3e-5 and 1e-4. Each trial uses seed 0 and 2,000 examples, which are the first 2,000 positions of seed 0's order.
- **The winner:** the lowest changed-token validation NLL at 2,000 examples. Ties go to the lower learning rate.
- **Edge rule, set now:** if the winner is 1e-4, the top of the grid, run one more trial at 3e-4 before committing.
- **Mechanical choice:** a notebook cell applies these rules and writes `search_decision.json`. Nobody picks by eye.
- **The winner continues.** The winning trial is continued as the seed-0 main run, not restarted. The constant learning rate (§5.7) makes a trial exactly the start of a full run.
- **Known limit:** the learning rate that wins after 2,000 examples need not win at the full budget.

### 5.7 Fixed training settings

**[Decided]**
- LoRA rank 16 and alpha 32 (DECODE's values).
- Constant learning rate after a short warm-up.
- Effective batch of 16 sequences per optimizer step.
- Precision per family (§3):
  - T4: fp16 with a gradient scaler;
  - L4: bf16, with no scaler needed.

**[Proposed]**
- LoRA dropout 0, on all linear projections (`q, k, v, o, gate, up, down`). Adapter weights in fp32.
- AdamW with weight decay 0. Gradient-norm clipping at 1.0.
- Gradient checkpointing on.
- Warm-up: a fixed number of steps, the same for every run (for example 30).
- **The loss:** the NLL summed over target tokens, divided by the number of target tokens in the whole optimizer step. This makes the update independent of how the step is split into microbatches. The method is entropy-rl's `sft_step` (Eq. E3.1).
- **Tokenisation:** the prompt and the target are tokenised separately and their token IDs concatenated. The prompt IDs must equal the IDs the inference generator feeds the model, which also tokenises the prompt alone without special tokens. Tokenising the two strings jointly can merge tokens across the boundary, such as a newline followed by indentation.
- **Stopping token:** no end-of-sequence token after the closing fence. Inference stops at the fence.

**[Builder]**
- Microbatch size per GPU, set from memory measurements.
- AdamW betas and epsilon. Record them.

### 5.8 Training budget [Decided: the rule; numbers are estimates]

- **One budget per family.** All six main runs of a family (2 arms × 3 seeds) get the same number of training examples, E.
- **Computing E.** After the smoke test and the search, the notebook computes it:

  ```
  E = floor((hours left − margin) × measured examples per hour ÷ 6)
  ```

  It then writes E to the family's `budget.json` (§6.3) before the seed-0 runs continue.
- **Margin:** **[Proposed]** 2.5 hours, for saves, reconnects and one lost session.
- **Pass cap.** **[Proposed]** E is capped at 2 passes over the family's anchors. Lu et al. (2025) trained 2 epochs; DECODE trained 3. The formula becomes:

  ```
  E = min(formula above, 2 × anchors)
  ```

- **Hours per family.** The L4 family has 24 hours on Colab. The T4 family has **[Proposed]** 32 hours on GCP, enough for the cap to bind (§5.9).
- **Estimates, replaced by measurement.** At the 1,024-token budget the mean example (`x` plus `y_1`) is about 3,100 characters.
  - **L4:** about 9,000 examples per hour, so the 2-pass cap binds (about 23,000 examples per run). The L4 finishes several hours early.
  - **T4:** about 5,400 examples per hour. With 32 hours the cap also binds; with Colab's 24 hours it would reach only about 1.4 passes.
- **Plateau:** recorded, not waited for. **[Proposed]** A run has plateaued if changed-token validation NLL improved by less than 1% relative over its last 3 checks.
- **How the result is reported.** Each run records `plateaued: yes/no`. If runs did not plateau, the claim is stated as holding at this training budget.

### 5.9 Run order per GPU [Decided]

| Phase | Runs | Estimated hours (L4 on Colab / T4 on GCP) |
|---|---|---|
| 0. Smoke test (§8) | one | 0.5 / 0.5 |
| 1. Search | 3 learning rates × 2 arms, plus at most 1 extra trial per arm | 1.7 / 3 |
| 2. Seed-0 pair | A and B winners, continued to E | 4.6 / 7.8 |
| 3. Seed-1 pair | A and B from scratch to E | 5 / 8.5 |
| 4. Seed-2 pair | A and B from scratch to E | 5 / 8.5 |
| Margin | | 2.5 / 2.5 |

The hours are estimates from §5.8. Both families reach the 2-pass cap. The GPU test run of §8 comes earlier, on the pilot export.

- Both runs of a pair finish before the next pair starts.
- If the budget runs out mid-pair, the incomplete pair is excluded from the analysis; it is never half used.
- **The GCP reserve (§3)** buys more hours for the T4 family on GCP, so that a slower-than-estimated machine does not cut a pair short. It is never used to finish an L4 run on another platform.

### 5.10 Scoring [Decided, with deferred settings]

- **Where:** each family is scored on its own GPU type and on one platform (§3), at the family's precision, with greedy decoding and the same prompt and budgets as training.
- **Models per family:** seven, the untrained base plus the six main runs.
- **The test population.** **[Proposed]** Test anchors whose `y_1` target fits the output budget under the family's tokenizer, with the same fit rule as training, and that meet `min_follow_up`.
  - **Why limit it:** a target that does not fit can only end in a truncated, invalid output for every model. Such an anchor costs the full output budget and says nothing about the arm effect.
  - **Disclosure:** the population is limited by file size, and this must be stated.
  - **Measured in the pilot export:** 1,592 of 4,196 test anchors fit (74 of 112 developers). Of these, 1,159 (45 developers) are observed at h = 4.
- **Score everything if it fits.** The scoring time is measured on the first model, with 15% to spare.
  - **If it fits in 12 hours,** every anchor is scored.
  - **If it does not fit on the Colab L4,** the L4 family's scoring moves to a GCP L4, provided the credit covers the measured time. The first model's Colab outputs are discarded, so all seven models are scored on one platform.
  - **Otherwise,** a subset is drawn once, before any model is scored, with a recorded seed. It is spread across all test developers and is the same for all seven models of a family.
- **[Deferred, deadline: before the first scoring run]** Four settings live in the scoring config:
  - `primary_trajectory_metric`;
  - `primary_end_state_metric` (**[Proposed]** default: edit micro-F1 at h = 1);
  - `min_follow_up`, which follows from the trajectory metric;
  - the subset sampling rule (uniform, or proportional to `w_developer`), used only if a subset is needed.

  Scoring refuses to start until all four are set and committed, and it records the commit hash. Changing them afterwards means generating all outputs again. Options discussed for the trajectory metric:
  - stable F1 at k = 4, preferred;
  - stable F1 at k = 2, circular for B;
  - durability at H = 4, which rewards predicting fewer edits.
- **Constraint on the trajectory metric [Proposed].** It must not be one of the metrics the metric assessment calls conditional: durability, survival, rollback, line burden, or lead values among hits. These metrics reward a model that edits less (finding P6, the conditional trap), and B's labels teach fewer edits (§5.1). Stable F1 and Future@W qualify. They also count missed edits, so editing less costs recall.

### 5.11 Analysis [Decided: reuse existing methods]

- **Arm comparison:** A vs B within each family and seed, paired on the same anchors (`evaluation/methods/paired_tests.md`).
  - Each seed's difference is reported separately, with its developer-cluster bootstrap interval.
  - **[Proposed]** An arm effect is claimed only where its sign agrees across all three seeds.
- **The interaction:** **[Proposed]** the paired A − B difference on the main end-state metric and on the main trajectory metric, with the flip class of the ranking-flip analysis (`evaluation/methods/ranking_flips.md`). It answers directly whether B is worse on the next state but better on durability.
  - **No difference-of-differences statistic.** The two metrics have different scales, and putting them on a common scale would add assumptions of its own.
  - **No new analysis code is needed.**
- **Manipulation check:** stable F1 at k = 2, which should favour B.
- **Training curves:** reported per run.
- **Report alongside the scores:**
  - per-family exclusion counts;
  - plateau flags;
  - the number of history diffs dropped per family;
  - **[Proposed]** per arm, the predicted blocks per example and the share of predictions that leave the file unchanged. They show how much of a difference between arms comes from editing less.

### 5.12 Label check before training [Decided: run it; Proposed: how and the stop rule]

It runs on CPU, on the training population of §5.4, with the evaluation's own functions (`diff_v1`, `retention_v1`, `match_v1`). It never reads the test split.

- **What it reports:**
  - **The two shares the stop rule reads:**
    - the share of examples whose B label differs from `y_1`. Only on these examples are the two arms trained differently.
    - the share whose B label is the unchanged file `x`.
  - **Blocks dropped:** the share of next-step blocks that B drops.
  - **What happens to next-step blocks by `y_2`:** unchanged, undone (the spot is back to `x`), partly kept, or replaced.
  - **Step size:** the line work per step, from `y_1` to `y_2`.
  - **Oracle scores:** `y_1` and B's label scored as predictions, on anchors observed through `y_4`. The metrics are edit F1 at h = 1, stable F1 at k = 2, 3 and 4, and Future@W. They bound how far the arms can separate on each metric.
- **Stop rule, set before the check runs on the production export [Proposed].** Stop and revisit before any GPU time is spent if either condition holds:
  - **No contrast:** B's label differs from `y_1` on fewer than 10% of training examples.
  - **Mostly abstention:** B's label is the unchanged file on more than 25% of training examples. Arm B would then mostly learn to make no edit. On the pilot export this followed from step size, so it goes back to data engineering, not into the label (§3).
- **Pilot result** (`de-v2.0-dedb4b9b020f`: 11,515 training anchors that fit 1,024 tokens, 518 developers). It is kept as context only; the production export decides.
  - **Step size:** the median step from `y_1` to `y_2` changes 4 lines, and 80% change fewer than 10.
  - **Next-step blocks at `y_2`:**
    - 45% unchanged;
    - 45% partly kept;
    - 5% undone;
    - 5% replaced.

    The partly kept blocks are mostly the same code revised. In a sample of 2,736, the median content similarity is 0.72, and 35% grew.
  - **B at k = 2:**
    - it differs from `y_1` on 85% of examples;
    - it is the unchanged file on 52%;
    - it drops 55% of blocks.

    The pilot would fail the abstention condition.
  - **Oracle scores, `y_1` vs B** (9,316 anchors, 400 developers):

    | Metric | `y_1` | B |
    |---|---|---|
    | edit F1 at h = 1 | 1.00 | 0.61 |
    | stable F1 at k = 4 | 0.49 | 0.84 |
    | Future@W | 0.48 | 0.59 |

## 6. Components and layout

### 6.1 Where things go [Builder, following the repository's existing areas]

| Path | Contents |
|---|---|
| `training/README.md` | What the area does, the run order, how to resume. |
| `training/configs/<family>.yaml` | Model and revision, data version and paths, LoRA, learning-rate grid, seeds, `label_window_k`, budgets and margin, validation size and seed, path to the scoring inference config. |
| `training/configs/scoring.yaml` | The four deferred scoring settings of §5.10. |
| `training/decisions/<family>/` | The decision files of §6.3, copied from the storage root and committed. |
| `training/notebooks/00_prepare_data.ipynb` | CPU. Builds each family's example table (§6.2), the validation subset and the exclusion counts. |
| `training/notebooks/01_label_check.ipynb` | CPU. The label check and stop rule of §5.12. |
| `training/notebooks/02_train.ipynb` | GPU. One cell per phase of §5.9: smoke test, search trials, search decision, E, then the main runs. Each cell skips the work that is already finished, so after any disconnect the whole notebook is run again. At the end it writes `runs_complete.json` under the family's storage folder. |
| `training/notebooks/03_score.ipynb` | GPU. Runs `nep_eval` inference and scoring for the next unscored model of the family's seven (§5.10), then stops; re-run until done. When all seven are scored, it writes `scoring_complete.json`. It makes scoring unattended, like training. |
| `training/gcp/` | The GCP machine (§6.5): `gcp.env`, `gcp.sh`, `startup.sh`, `run_job.sh`. |
| `src/nep_train/` | The tested step functions the notebooks call (§6.4). The package name is a builder call. |

Notebooks follow the conventions of the existing evaluation notebooks:
- a settings cell;
- a Colab-only setup cell (mount Drive, clone the branch);
- one markdown cell and one code cell per step;
- clean linear execution from a fresh kernel.

**Running on Colab or GCP [Decided: no code differs].** The same notebooks run on both. Only settings differ:
- **The storage root and the family** are read in the settings cell from the environment variables `NEP_STORAGE_ROOT` and `NEP_FAMILY`, with the Colab values as defaults. The cell prints both. On Colab the storage root is a Drive folder; on GCP it is a folder on the virtual machine's persistent disk, which survives a restart. Example tables, run folders, adapters and scoring outputs live under it.
- **The setup cell** detects whether it runs on Colab and does nothing elsewhere. On GCP, the boot script installs the code and the environment (§6.5).
- **On GCP, notebooks run headless** inside `tmux`, through a small `nbclient` runner that saves each executed copy (§6.5). Resuming works as on Colab: the notebook is run again.

### 6.2 Example tables [Proposed]

- **One table per family,** because token counts depend on the tokenizer. It is written under the storage root (§6.1) as Parquet with a `provenance.json`. It holds code text, so it never goes in git.
- **One row per (anchor, arm):**
  - `example_id`, `trajectory_id`, `developer_id`, `split`, `arm`;
  - `prompt_text`, `target_text`, `label_sha256`;
  - `prompt_tokens`, `target_tokens`, `dropped_diffs`;
  - `n_blocks`, `n_kept`, `label_equals_next`, `label_equals_current`;
  - `retention_version`, `excluded_reason`.
- The table's hash is part of each run's identity (§7).

### 6.3 Coordination between GPUs [Decided: static files only]

- Each GPU trains one family independently: the L4 family on Colab, the T4 family on GCP (§3).
- **The run plan** is not a file. A function derives it from the family config and the decision files: run IDs in the order of §5.9. The notebook prints it.
- **Decision files.** The notebook writes them under the family's storage folder, in `decisions/`, because a GCP machine cannot commit:
  - `smoke.json`, with the measured throughput;
  - `search_<arm>.json`, the search decision per arm;
  - `budget.json`, with E and its inputs.

  After each `pull` or Drive download they are copied to `training/decisions/<family>/` and committed.
- Shared, all in git:
  - the code commit;
  - the family configs;
  - the committed decision files.
- Run IDs come from the cell they fill:
  - `<family>-<arm>-s<seed>` for main runs;
  - `<family>-<arm>-s0-lr<value>` for search trials.
- If a run ID exists twice, a rule set in advance picks one: the first complete run, never the better score.
- Finished adapters stay under the training storage root. Scoring reads them from there, or from their copy on Drive, and checks their checksum.

### 6.4 Code to reuse from entropy-rl [Decided: reuse; Builder: copy or adapt]

entropy-rl is a separate repository, so the code is copied in and adapted, with its origin named in the docstrings.

| entropy-rl source | Used for |
|---|---|
| `src/baselines_sft/sft.py`: `action_batch`, `masked_nll`, `sft_step`, `validation_nll`, `first_action_position` and `logits_to_keep` | Right-padded batches with a target mask, the token-weighted fp16 step, validation NLL, and computing logits only from the first target position. |
| `src/integration/artifacts.py`: `write_json`, `append_json`, `fingerprint`, `file_hash`, `mark_checkpoint`, `is_complete_checkpoint`, `latest_checkpoint`, the Drive branch of `publish_run` | Atomic files, run identity, checkpoints marked complete last, verified copies to the storage root. The Drive branch copies to a folder path, so it serves a Drive folder and a persistent-disk folder alike. |
| `src/rl_pipeline/trainer.py`: `rng_state`, `restore_rng` | Saving and restoring the random-number states. |
| `src/rl_pipeline/profiling.py`: `time_call`, `reset_peak_memory`, `peak_memory_gb`, `kv_cache_bytes`, `lora_trainable_parameters` | Smoke test, monitoring, scoring batch size. |
| `src/integration/runs.py`: `time_left`, `require_time`, `check_table` | Budget checks and gates set before a run. |

**Not reused:**
- `shared_store` (async sharing);
- distributed training through `accelerate`;
- the TRL trainer and rollout caching;
- Hub upload;
- the learning-curve forecasts.

**Environment setup:** this repository's own Colab setup cell is used. entropy-rl's locked install (`setup_hosted_runtime.py`) is ported only if Colab's preinstalled torch or transformers turn out to conflict. **[Builder]** On GCP, the boot script installs the repository's locked environment (`uv sync --frozen`, §6.5).

### 6.5 The GCP machine [Decided: approach A of §4]

**Goal:** one command per step from the user's machine. A machine that runs a job unattended, resumes it after any restart, and shuts itself down when the job ends, fails or is never started.

**Files, all in `training/gcp/`:**

| File | Runs on | What it does |
|---|---|---|
| `gcp.env` | both | The settings, sourced by `gcp.sh`; `startup.sh` carries the same values inline, kept equal by a test:<br>- the zones to try, per GPU;<br>- the machine type and accelerator per GPU;<br>- the image family;<br>- the disk size;<br>- the run-time limit;<br>- the most executions of one job's notebook;<br>- the budget amount and thresholds;<br>- the paths on the machine.<br>It holds no project or billing identifiers: `gcp.sh` reads those from the active `gcloud` configuration. |
| `gcp.sh` | the user's machine (Git Bash; Linux and macOS also work) | One command per step (below). Every command prints the `gcloud` commands it runs. With `GCP_DRY_RUN=1` it only prints them. |
| `startup.sh` | the virtual machine, as root, at every boot | Installs the code and environment, then starts the job (below). |
| `run_job.sh` | the virtual machine, inside `tmux` | Runs one notebook again and again until its completion file exists. It stops at the first failure, writes `job_status.json`, then shuts the machine down. |

**The machine.**

| Setting | T4 | L4 |
|---|---|---|
| Name | `nep-t4` | `nep-l4` |
| Machine type | `n1-standard-4` with one `nvidia-tesla-t4` | `g2-standard-4` (one L4 built in) |

- **Shared settings:**
  - a Deep Learning VM image with NVIDIA driver 580 or newer, with `install-nvidia-driver=True`;
  - no public IP address. An organization can forbid them (`constraints/compute.vmExternalIpAccess`). Downloads go through a Cloud NAT gateway in the machine's region, which lets connections out only. ssh goes through Google's IAP tunnel;
  - a 100 GB balanced persistent disk;
  - on-demand pricing;
  - `--maintenance-policy=TERMINATE` and automatic restart. GPU machines cannot move during host maintenance, so Google stops them and restarts them.
- **Run-time limit:** `--max-run-duration=36h` with `--instance-termination-action=STOP`. It is set when the machine is created, so it is one value: the longest job (32 hours of training) plus margin. It is a backstop; a finished job shuts the machine down long before. The limit counts from the latest start, and a stop caused by it is resumed with `gcp.sh start`.
- **[Builder]** Pin the image family to one listed by `gcp.sh check` whose name ends in `nvidia-580` or newer. The torch in `uv.lock` is built for CUDA 13, which needs that driver. The CUDA and torch of the image are not used. `create` records the resolved image name as a label.
- **Paths on the machine:**
  - the code at `/opt/nep/repo`;
  - the storage root at `/opt/nep/storage`;
  - the logs at `/opt/nep/storage/logs`.

**`gcp.sh` commands.** Each takes the GPU (`t4` or `l4`) where it applies.

| Command | What it does |
|---|---|
| `check` | Prints the active project, and enables the Compute Engine and IAP APIs if they are off. Prints the global GPU quota and each listed region's quota for the GPU model, and lists the `nep-*` machines with their state. |
| `budget` | Creates, once, a budget on the project's billing account: amount $100, alerts at 50% and 80%, counting usage before credits, so that the credit does not hide spending. If the account does not allow it, it prints the console steps instead. |
| `create <gpu>` | Refuses if any `nep-*` machine is running, because the quota is one GPU. Then tries the zones in `gcp.env` in order until one has the GPU in stock, and creates the NAT gateway of that region and the machine, with the settings above and `startup.sh` as its boot script. Removes the NAT gateway of every region without a machine. |
| `push-code <gpu>` | Refuses if the working tree has uncommitted changes, so a run's commit is real. Copies a `git bundle` of the current branch to the machine and records the commit in the machine's metadata. It also refreshes the boot script from that commit. No git credentials are ever needed on the machine. |
| `push-data <gpu> <src> <dest>` | Copies a local folder into the storage root at `<dest>`: the data-engineering export, or a family's example tables with their `provenance.json`. |
| `run <gpu> <train\|score> <family>` | Records the job, the family and a new job ID in the metadata, then runs the boot script again, which starts the job. A new job ID clears an earlier failure. |
| `status <gpu>` | Shows the machine state; the job status and the last lines of its log; `nvidia-smi`; and the count of finished runs or scored models. |
| `pull <gpu> <folder>` | Refuses a folder that git does not ignore. Starts the machine if it is stopped. On the machine, packs the storage root without `checkpoint-*` folders. Copies the archive back and unpacks it into the folder. `--with-checkpoints` keeps them. |
| `start`, `stop <gpu>` | Starts or stops the machine. A start resumes the job. |
| `delete <gpu>` | Deletes the machine after `gcloud`'s own confirmation, and its NAT gateway. It reminds the user to `pull` first. |

**What `startup.sh` does at every boot:**
1. **Logging.** It writes to `logs/boot-<time>.log` and to the serial console.
2. **The GPU.** It waits up to 10 minutes for `nvidia-smi` to see the GPU. The driver installs on first boot. Without a GPU it shuts down.
3. **The code.** Once a bundle has been pushed, it clones it (first boot) and checks out the commit in the metadata. Then it runs `uv sync --frozen` with the training extras, which is quick when nothing has changed.
4. **Whether to run the job.** It compares the job ID in the metadata with the one in `job_status.json`:

   | Situation | What it does |
   |---|---|
   | No job set | Schedules a shutdown in 60 minutes. |
   | A new job ID | Starts the job. |
   | Same job ID, state `running` (a restart or a `start`) | Resumes the job. |
   | Same job ID, state `complete` or `failed` | Does not run it again. Schedules a shutdown in 60 minutes, which leaves time to `pull`. |

   Starting a job cancels a scheduled shutdown. So a machine that is created and forgotten, or started only to `pull`, stops on its own.
5. **The job.** It starts `run_job.sh` in a `tmux` session called `job`, unless one is already running. `run_job.sh` executes the notebook with `nep_train`'s `nbclient` runner and saves each executed copy under `logs/`. The job's notebook and completion file are:

   | Job | Notebook | Completion file |
   |---|---|---|
   | `train` | `training/notebooks/02_train.ipynb` | `<family>/runs_complete.json` |
   | `score` | `training/notebooks/03_score.ipynb` | `<family>/scoring_complete.json` |

   It sets `NEP_STORAGE_ROOT` and `NEP_FAMILY` for the notebook. A notebook that ends without its completion file is executed again, up to a limit in `gcp.env`, so a notebook that makes no progress cannot loop forever.

**How each event is handled:**

| Event | What happens |
|---|---|
| Host maintenance or a crash | Google restarts the machine; the boot script resumes the job. |
| The run-time limit | The machine stops; `gcp.sh start` resumes. |
| The job finishes | The machine shuts down. |
| A notebook fails | The machine shuts down and the failure is in `job_status.json`. Fix it, `push-code`, then `run` again. Restarts do not retry it. |

**Cost guards, all programmatic:**
- the shutdown when a job ends or fails;
- the 60-minute shutdown when no job is set, or the job is already over;
- the run-time limit;
- the refusal to create a second machine;
- the budget alerts.

**Privacy:**
- Example tables and outputs hold code text. They move only between the user's machine and their own project, and never enter git. Pulled folders go under `data/`, which git ignores.
- Project and billing identifiers are never written to files.

**Manual steps that remain:**
- logging in once with `gcloud auth login` and `gcloud config set project`;
- creating the budget in the console, if the account refuses `budget`;
- reading `status` and deciding when to `pull` and `delete`.

## 7. Run folder, checkpoints and resume

**[Decided: the requirements. Builder: the mechanism.]**

**The run folder.** Each run writes to a local folder, which is copied to the storage root (§6.1) after every checkpoint and checksum-verified. It contains:
- `config.json`: the fully resolved config.
- `environment.json`: git commit and dirty flag, package versions, platform (Colab or GCP), GPU name and memory. Each session segment is appended, so a resumed run shows every machine it ran on.
- `order.json`: the data order.
- `metrics.jsonl`: one line per optimizer step (§8).
- `validation.jsonl`: one line per check, with the three NLLs of §5.5.
- `checkpoint-<step>/`: the adapter, optimizer, gradient scaler, random-number states, step count and examples seen. `complete.json`, with file checksums, is written last.
- `final/`: the adapter, plus a `sha256` of its files.
- `finished.json`: the step count, examples seen and plateau flag.

**Resume.**
- It loads the latest checkpoint whose checksums verify, and keeps at least two checkpoints, so an interrupted save has a fallback.
- It refuses when the run identity differs. The identity is a hash of:
  - the resolved config;
  - the example table hash;
  - `order.json`;
  - the code commit;
  - the precision.
- **The data version.** **[Proposed]** The export version and `retention_version` are recorded in provenance but kept out of the identity. A new export that produces a byte-identical example table leaves the runs valid, because the training data is identical. One that changes the table means new runs.
- It refuses a different precision outright, and records a different GPU name as a new segment.
- **The one allowed change:** continuing a search winner as the seed-0 main run raises the budget from 2,000 to E. The budget is recorded but kept out of the identity.

**[Builder]** The checkpoint interval, for example every 20 minutes of training.

## 8. Monitoring and the smoke test

**Each optimizer step logs:**
- the training NLL per target token;
- the gradient norm before clipping and the loss scale;
- the learning rate, examples seen and target tokens;
- step seconds and tokens per second;
- peak allocated and reserved GPU memory.

**fp16 overflow.**
- An overflow skips a step under the gradient scaler. Skipped steps are counted.
- **[Builder]** A threshold on skipped steps stops the run rather than training on through repeated overflow.
- A NaN or infinite loss stops the run, with nothing silently skipped.

**The smoke test,** once per GPU before the search:
- one forward and backward pass, at the family's precision, on the longest example in the family's table, with no infinite or NaN values;
- peak memory below the GPU's capacity, with margin;
- measured examples per hour on a representative batch mix;
- a deliberate stop and resume from the storage root;
- for scoring, the KV-cache estimate (entropy-rl Eq. E1.3), which sets the batch size.

A model that fails is replaced by the reserve (§5.2). Its failure is recorded.

**The GPU test run [Decided].** About 2 hours on the GCP T4, with the DeepSeek family, which is the family that trains there (§3). It uses the pilot export and very small runs, and its outputs are discarded. It runs:
- all of `02_train`: the smoke test, the search and its decision, the budget, the six main runs and the completion file;
- a restart of the machine in the middle of a main run. The job must resume by itself;
- the `gcp.sh` cycle: `create`, `push-code`, `push-data`, `run`, `status`, `pull`.

The Qwen family has its smoke test and its adapter merge check on its Colab L4, at the start of its training.

It exists to find bugs before any real budget is spent, because the budgets leave no room for a second round. It does not replace the smoke test on each real machine, which measures the throughput that sets E.

## 9. Changes to `nep_eval`

**[Decided: needed. Builder: shape.]**

- **Adapter loading.**
  - `ModelConfig` gains two optional fields that come together: `adapter_path` and `adapter_sha256`.
  - The generator loads the pinned base model, checks the adapter checksum, and refuses on a mismatch.
  - It then applies the adapter; it may merge it for speed.
  - Provenance records the adapter identity and checksum, as `docs/project-context.md` requires.
- **Fixed example list.** `InferenceConfig` gains an optional `example_ids_path`. When set, only those examples are scheduled, and the list's hash enters the run fingerprint.
- Both changes ship with unit tests and leave existing configs valid.

## 10. Tests

All tests run on CPU, use a tiny randomly initialised model with no downloads, and run in CI. **[Decided: what is covered. Builder: fixtures.]**

- **Labels:**
  - all blocks give `y_1`; no blocks give `x`;
  - B equals A when every block is retained;
  - hand-made fixtures cover a transient insertion, a transient deletion, a partial loss and a restoration.
- **Examples:**
  - the training prompt is byte-identical to what `nep_eval` inference renders for the same anchor and config;
  - the prompt token IDs equal the inference generator's;
  - `parse_fenced_v1(target)` returns the label;
  - the generator's trimming of the target stops at the closing fence.
- **Loss:**
  - the update is the same whether a step is one microbatch or several;
  - the mask covers exactly the target tokens;
  - the changed and copied token groups partition the target tokens, with deletion positions included.
- **Resume:**
  - a run killed mid-way and resumed ends with bitwise-identical adapter weights to an uninterrupted run on CPU;
  - a mismatched identity or precision is refused;
  - an incomplete checkpoint is skipped.
- **Search and budget:**
  - the winner rule, including ties and the edge rule;
  - continuing the winner reads `order.json` from position 2,000;
  - the formula for E.
- **`nep_eval`:**
  - adapter checksum refusal;
  - fixed example list scheduling.
- **GCP scripts** (bash, run by pytest; no cloud calls):
  - all three scripts pass `bash -n`;
  - `gcp.sh` in dry-run mode prints the expected `gcloud` command for `create`, `run` and `pull`;
  - `create` refuses while another `nep-*` machine is running, using a stub `gcloud`;
  - `push-code` refuses a dirty working tree;
  - `pull` refuses a folder that git does not ignore;
  - `startup.sh`'s choice of action for each row of the job-ID table, with a stub metadata server;
  - `run_job.sh` with a stub notebook runner (`NEP_EXECUTE_CMD`):
    - it re-runs until the completion file exists;
    - it stops at the first failure;
    - it writes `job_status.json`;
    - it calls the shutdown command, which tests replace through `NEP_SHUTDOWN_CMD`.

## 11. Open items

**[Deferred]** These must be set before the first scoring run (§5.10):
- the main trajectory metric, within the constraint of §5.10;
- the main end-state metric;
- `min_follow_up`;
- the subset sampling rule.

**Waiting on data engineering:** the export with production labels and normalized step sizes (§3). The label check (§5.12) runs on it before any GPU time is spent.

**[Builder]**
- Validation check interval and warm-up length.
- Checkpoint interval and the fp16 skip threshold.
- Package and folder names.
- How the prepared tables reach Colab (Drive) and the GCP virtual machine.
- Confirming the model-card facts of §5.2.
- **GCP setup:**
  - the zone lists in `gcp.env`, chosen from regions where `check` shows quota for the GPU model;
  - the pinned image family (§6.5).

## 12. Known limitations

- `retention_v1` and the data-engineering export are both provisional. A change to either means rebuilding B's labels, or both arms' data, and retraining.
- Training may not reach a plateau within 2 passes. Results then hold at this training budget.
- The GCP costs and the throughputs behind them are estimates. If the T4 family is slower than estimated and the reserve runs out, its budget is cut and fewer passes fit.
- The test population is limited to files whose next state fits the output budget.
- With 4-state follow-up, the test population comes from only 45 developers. So developer-cluster intervals will be wide.
- Three seeds show whether the sign of the arm effect holds, and only roughly how much runs spread.
- Family is mixed with hardware and platform, so families are not compared.
- B's labels may be states the developer never had, and B may learn to intervene less.
- "Durable" means kept exactly. Under `retention_v1`, a revised edit is lost just as an undone one is. So B learns to leave out edits that will be revised, not only edits that will be abandoned. The evaluation's trajectory metrics share this meaning.
- All counts in this design come from the pilot export. Normalizing step sizes changes how many anchors there are, and so the budgets in §5.8 and the test population in §5.10. Both are recomputed by their rules on the production export.
- Training anchors need two later states, and the test anchors' follow-up requirement is still open. Training and test populations may therefore differ; this is disclosed.
- One prompt template, one parser, and one candidate per anchor.

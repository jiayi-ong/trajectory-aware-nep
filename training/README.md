# Training

This folder trains the two arms of the training-target experiment and scores the trained models. Section 1 explains the experiment. Sections 2 to 6 explain how to run it.

Two documents hold the reasons and the details:
- the [training design](../docs/superpowers/specs/2026-12-18-sft-training-target-design.md), which code and notebooks cite as "spec N";
- the [20-hour decision record](decisions/2026-12-19-twenty-hour-design.md), which amends it. Where the two differ, the decision record holds.

The reusable logic is in `src/nep_train/`. The notebooks only call it, one step per cell, so each step can be read and checked.

Folder layout:

```
training/
  configs/     qwen.yaml, deepseek.yaml           one config per model family
               inference_qwen.yaml, ...           each family's scoring inference config (prompt and token budgets)
               scoring.yaml                       the main metrics, the test anchors and the scoring hours
               scoring_metrics.yaml               the metrics every model is scored with
  notebooks/   00_prepare_data.ipynb              CPU: the example table of one family
               01_label_check.ipynb               CPU: the label check and its stop rule
               02_train.ipynb                     GPU: smoke test, search, budget E, the six main runs
               03_score.ipynb                     GPU: inference and scoring of the base model and the main runs
               04_compare_arms.ipynb              CPU: the interaction, its interval and its control
               05_diagnostics.ipynb               CPU: loss curves, the health of each run, the main effect by language
  decisions/   2026-12-19-twenty-hour-design.md   the design decisions that amend the spec
               <family>/                          committed copies of each family's decision files
  findings/    findings-gpu-test-run.md           raw measurements of the GCP setup and the GPU test run
               findings-rehearsal-and-scoring-speed.md   the rehearsal of 02 and 03, and the scoring speed
               findings-deepseek-run.md           the DeepSeek run: training, scoring, merge check and result
               findings-qwen-run.md               the Qwen run: training, scoring, merge check and result
  figures/     05_<family>_*.svg                  the two figures of 05 for each family
```

## 1. The experiment

### The question

Does training on labels that look at later states change how a next-edit model scores on trajectory metrics, compared with how it scores on end-state metrics?

Two things are crossed: the training target (arm A or B) and the metric family (end-state or trajectory). The result of interest is the **interaction**: does the choice of target move one metric family more than the other? One arm alone says nothing about this.

### The two arms

An anchor is one point in a developer's editing history. `x` is the file at that point, and `y_1`, `y_2` are the next two recorded states. The model reads `x` with up to three earlier edits, and writes one complete next file.

| Arm | What the model learns to write |
|---|---|
| **A, end-state** | `y_1`, the next state. |
| **B, durable next state** | `x` with only those edits of `y_1` that are still fully in place at `y_2`. An edit that is revised counts as lost, just like one that is undone. |
| Reference | The untrained base model. It is only scored. |

The arms differ **only in the label**. Within a family they share the anchors, data order, prompt, starting weights, training budget, GPU and search rules.

Both arms use only anchors where at least one edit of `y_1` is still in place at `y_2`. Without this rule, arm B's label is the unchanged file for about 52% of the examples, and arm B would mostly learn to make no edit.

### Models and data

| | DeepSeek | Qwen |
|---|---|---|
| Base model | `deepseek-coder-1.3b-base` | `Qwen2.5-Coder-1.5B` |
| Trained and scored on | T4 on GCP, fp16 | L4 on Colab, bf16 |
| Training anchors, per arm | 4,891 | 6,076 |
| Arm B's label differs from `y_1` | 67.8% | 68.7% |
| Validation anchors | 250 | 250 |
| Test anchors | 865, from 43 developers | 1,437, from 47 developers |

- **Source:** the export `de-v2.0-dedb4b9b020f`. Training, validation and test developers are different people.
- **Length limits:** the prompt has at most 4,096 tokens and the target at most 1,024. So the results cover small files only.
- **Test anchors** must be observed for 4 steps. They are not filtered by whether an edit lasts.
- Families are never compared with each other, because model, GPU and precision differ together.

### Training

| Setting | Value |
|---|---|
| Method | LoRA, rank 16, alpha 32, no dropout, on all linear layers |
| Loss | Mean negative log-likelihood (NLL) per target token. The prompt is not trained |
| Optimizer step | 16 examples, one at a time (`microbatch: 1`) |
| Learning rate | Constant after 10 warm-up steps |
| Rate search, per arm | 3e-5 and 1e-4 on 1,008 examples (63 steps); 3e-4 only if 1e-4 wins. The lowest validation NLL on changed tokens wins |
| Main runs | 2 arms × 3 seeds per family. The seed-0 run continues the winning trial |
| Examples per run, E | The same for all six runs of a family. Computed from the measured speed, at most 2 passes |

### Time

Each family has 20 hours of real time: 13 for training (including 1.5 of margin), 6 for scoring and 1 spare. Runs go in pairs, both arms of a seed together. If time runs out, only complete pairs are scored.

### What is measured, and what may be claimed

- **End-state metric, `F`:** edit F1 against `y_1`.
- **Trajectory metric, `S`:** stable F1 at k = 4. It counts only the edits of `y_1` that stay in place through `y_4`.
- **Main quantity:** `I = (S_B − S_A) − (F_B − F_A)`, averaged over the three seeds.
- **The claim,** for each family, needs both: the 99% interval of `I` excludes 0 (a bootstrap over developers), and `I` has the same sign in all three seeds.
- **A control:** arm B is taught to edit less, and editing less can produce a positive `I` by itself. So `I` is computed again after randomly removing edits from the arm that makes more. If the effect disappears, the finding is only that arm B edits less.

Everything above was fixed before any model was scored. The calculation is in `04_compare_arms`.

### Main limits

- Training is short. The result holds for this budget.
- Few test developers have 4 observed steps, so intervals are wide. The smallest effect that can be found is about 0.03 to 0.08 in F1 (decision record, section 8).
- Arm B's label can be a file that the developer never had.
- The export uses pilot labels, and the rule for "still in place" (`retention_v1`) has not been checked by hand on this data.

## 2. Run order

Do these steps in order, for each family. Every notebook reads `NEP_STORAGE_ROOT` (the storage root) and `NEP_FAMILY` (`qwen` or `deepseek`) in its first cell.

1. **`00_prepare_data`** (CPU). Builds the family's example table from the data-engineering export. It never reads the test split.
2. **`01_label_check`** (CPU). Reports how often arm B's label differs from `y_1` and how often it is the unchanged file.
3. **The stop rule** (spec 5.12). If `01` reports that the rule is violated, stop: revisit the data before any GPU time is spent. The unchanged-file share is 0 by construction, so the number to read is the share of labels that differ from `y_1`.
4. **The GPU test run** (spec 8), once, for the DeepSeek family. About 2 hours on the GCP T4, with very small runs, to find bugs before the real budget is spent. Its outputs are discarded. Section 6 has its results.
5. **`02_train`** (GPU). Runs, in order: the smoke test, the learning-rate search, the search decision, the budget E, then the six main runs (seed 0, 1, 2; both arms of a seed together). It writes `<family>/runs_complete.json` at the end.
6. **Only if the training hours run out during the main runs** (spec 5.9). Set `TRAINING_STOPPED = True` in the settings cell of `02` and run it again. On GCP, use `gcp.sh run <gpu> train <family> --stopped` instead, with a stop or a reboot of the machine as section 2 of `training/gcp/README.md` explains: the job then runs `02` with `TRAINING_STOPPED = True`. `02` then trains nothing more and writes `runs_complete.json` with the finished main runs (`runs`), the unfinished ones (`unfinished`) and `budget_exhausted: true`. `03` then scores the complete pairs only: the incomplete pair is left out, never half used. On GCP, a later `run` without `--stopped` does not undo this, because `runs_complete.json` stays (see `training/gcp/README.md`, section 2).
7. **Commit the decisions.** Copy `<family>/decisions/` from the storage root to `training/decisions/<family>/` and commit it: `smoke.json`, `search_A.json`, `search_B.json` and `budget.json`.
8. **Check `training/configs/scoring.yaml`.** It holds the main metrics, the test anchors' follow-up and the scoring hours. `03` refuses to start while one of its first four settings is unset or the file is not committed. Do not change it once scoring has started: every model would have to be scored again. The trajectory metric may not be a conditional metric (durability, survival, rollback, line burden, lead), and `min_follow_up` must be 1, 2, 4 or 8.
9. **`03_score`** (GPU). It starts only once `runs_complete.json` exists, for the current example table. It times the base model. If scoring every test anchor does not fit `hours_budget`, it draws one subset for all models. Then it scores every model not yet scored. On GCP, queue it during the last main run, so that the machine keeps its GPU (`training/gcp/README.md`, section 2). It writes `<family>/scoring_complete.json` at the end.
10. **`04_compare_arms`** (CPU, locally). Reads the pulled scoring results and computes the main quantity `I`, its interval, the claim rule, the smallest detectable effect, and the control for editing less.
11. **`05_diagnostics`** (CPU, locally, after `04`). Shows the training and validation loss of every run, the health of each run (gradient norms, skipped steps, memory, plateau flag), the learning-rate search, and `I` with its control for each language. It is descriptive: the claim rule applies only in `04`. It saves its two figures in `training/figures/`.

**One commit for all of `02`.** The code commit is part of every run's identity. A seed-0 main run refuses to continue a search trial made on another commit, and any run refuses to resume, or to count as finished, on another commit. On Colab, a branch name resolves again on every new machine, so a push to the branch between sessions would make every unfinished run raise `RunIdentityError`. Therefore set `BRANCH` in the settings cell of `02` to the full 40-character commit SHA before the first session, and keep it for all of `02`; on Colab, `02` refuses anything else. Use one fixed SHA for all of `03` as well, so every model is scored by the same code. In `00` and `01` a SHA is the safe choice too.

**One set of example settings.** `00` records the prompt and token budgets the table was built with (`example_settings` in `provenance.json`). `02` and `03` refuse to run when the family's scoring inference config gives other values. Changing them means building the table again with `00`.

## 3. Resuming

Every training and scoring step skips the work that is already finished. After a disconnect, a restart or a crash, **run the whole notebook again from the top**:

- `02` reads the decision files it already wrote, returns at once for a finished run (after checking that the run was made with the current table, config and commit), and resumes an unfinished run from its newest complete checkpoint on storage. Storage is the source of truth: the local copy is rebuilt from it.
- `03` reads its plan once it is written, skips every model whose scored folder is complete, and resumes an inference run that was cut off.

Two values are fixed once written and never recomputed: the budget E in `decisions/budget.json`, and the scoring plan in `scoring/scoring_plan.json`. To change either on purpose, delete the file and accept that earlier work no longer matches.

The inference notebook keeps a soft lock on each run (`LOCK`, `lock_timeout_min` 30 in the inference configs). If a session dies during inference and `03` runs again within 30 minutes, `03` waits until that `LOCK` is stale, printing the time left, and then resumes the run.

`02` refuses a `smoke.json` or `budget.json` made on another example table, for example by the GPU test run on the pilot export. Delete such files, with the runs made on that table, before training on the new table.

## 4. Where files live

Code, configs and decision files are in git. Everything that holds code text from the dataset or from a model stays under the storage root and never enters git.

```
<storage root>/                         NEP_STORAGE_ROOT: a Drive folder on Colab, the persistent disk on GCP
  data/<export>/                        the data-engineering export: trajectories.jsonl, manifest.yaml, anchors.parquet
  <family>/examples/                    examples.parquet, exclusions.parquet, validation_ids.json, provenance.json   (from 00)
  <family>/runs/<run_id>/               one folder per run: config, data order, logs, checkpoints, final/adapter/   (from 02)
  <family>/decisions/                   smoke.json, search_<arm>.json, budget.json                                 (from 02)
  <family>/runs_complete.json                                                                                      (from 02)
  <family>/scoring/                     test_examples.json, timing_examples.json, scoring_plan.json,                (from 03)
                                        scored_examples.json, configs/, runs/, scored/, logs/
  <family>/scoring_complete.json                                                                                   (from 03)
<local root>/<family>/runs/<run_id>/    NEP_LOCAL_ROOT: the working copy of each run, copied to storage at every checkpoint
```

Run IDs are `<family>-<arm>-s0-lr<rate>` for search trials and `<family>-<arm>-s<seed>` for main runs. In scoring, each model's inference run is `<family>-base` or `<family>-<arm>-s<seed>`; `<family>-timing` is the timing run, which is never scored. `scoring/logs/` holds every executed evaluation notebook, also the failed ones.

### What the files hold

An example ID is `<trajectory_id>:<anchor_index>`, for example `stream_1109:2`. It joins the example table, the scoring files and the data-engineering export.

**`<family>/examples/`**, written by `00`. It covers the training and validation splits only.

| File | What it holds |
|---|---|
| `examples.parquet` | One row per anchor and arm. `prompt_text` and `target_text` hold code; the target is the label, one newline, then the closing `fence`. `n_blocks` counts the edit blocks from `x` to `y_1`, and `n_kept` counts how many of them the label keeps (for arm A, all of them). `label_equals_next` and `label_equals_current` compare the label with `y_1` and with `x`. `changed_spans` are the character spans of the changed target tokens, which the changed-token validation NLL uses. The other columns are `example_id`, `trajectory_id`, `developer_id`, `split`, `arm`, `label_sha256`, `prompt_tokens`, `target_tokens`, `dropped_diffs` (earlier diffs left out so that the prompt fits) and `retention_version` |
| `exclusions.parquet` | One row per excluded anchor: `example_id`, `trajectory_id`, `developer_id`, `split` and `reason`. The checks run in this order, and the first failure names the reason: `follow_up` (later states not observed far enough), `prompt_overflow`, `target_too_long`, `round_trip` (the target does not read back to the label) and `no_durable_edit` (arm B's label keeps no edit block) |
| `validation_ids.json` | The example IDs of the validation anchors that every validation check uses |
| `provenance.json` | The export and the sha256 of its manifest, `retention_version`, the tokenizer, `example_settings` (prompt and token budgets), the table's sha256 (`table_sha256`), the commit, and the row and exclusion counts by split |

**`<family>/runs/<run_id>/`**, written by `02`

| File | What it holds |
|---|---|
| `config.json` | `family`, the resolved family config, and `spec`: the run ID, arm, seed, learning rate, `budget_examples` and `continues_from` (the search trial that a seed-0 main run continues) |
| `environment.json` | One entry per session: package versions, GPU, platform, git commit and dirty flag |
| `identity.json` | The run's identity hash and its precision. A run refuses to resume under another identity |
| `order.json` | The data order: `seed`, `passes`, `pass_seeds` and `anchor_ids`. Optimizer step `s` trains on positions 16s to 16s + 15, so a run of E examples uses the first E positions |
| `metrics.jsonl` | One line per optimizer step: `step`, `first_position`, `examples_seen`, `train_nll`, `grad_norm`, `lr`, `loss_scale`, `skipped` (true when fp16 overflow skipped the step), `target_tokens`, `step_seconds`, `tokens_per_second`, `peak_allocated_gb` and `peak_reserved_gb` |
| `validation.jsonl` | One line per validation check: `step`, `examples_seen`, and the NLL per token over `changed`, `copied` and `all` target tokens |
| `checkpoint-<step>/` | The adapter, optimizer, scaler and random-number states for resuming. `complete.json` is written last |
| `final/` | `adapter/`, the trained adapter, and `adapter_sha256.txt` |
| `finished.json` | `steps`, `examples_seen`, `elapsed_seconds`, `plateaued` and `skipped_steps`. It is written last, so it exists only for a finished run |

**`<family>/decisions/` and `runs_complete.json`**, written by `02`

| File | What it holds |
|---|---|
| `smoke.json` | The smoke test: whether the largest microbatch gives a finite loss, peak and total GPU memory, seconds per training and validation example, `examples_per_hour`, whether stop and resume worked, the KV-cache size per sequence for scoring and the number of LoRA parameters. Also `table_sha256`, the commit and the environment |
| `search_<arm>.json` | The changed-token validation NLL for each learning rate (`nll`), the `winner`, and `extra_trial`: the extra learning rate that was requested or run |
| `budget.json` | The budget E and its inputs. E = min(floor((`gpu_hours` − `hours_used` − `margin_hours`) × `examples_per_hour` / `n_runs`), `pass_cap` × `n_anchors`), rounded down to a multiple of `effective_batch`. Also `minimum`, the smoke and trial times, and `table_sha256` |
| `runs_complete.json` | The finished main runs (`runs`), the unfinished ones (`unfinished`), `budget_exhausted`, `E`, the commit and `table_sha256` |

**`<family>/scoring/` and `scoring_complete.json`**, written by `03`

| File | What it holds |
|---|---|
| `test_examples.json` | The test population: test anchors that pass the fit rule of arm A's training examples (follow-up up to `min_follow_up`, a prompt and a `y_1` target that fit their token budgets, and a target that reads back exactly) |
| `timing_examples.json` | The examples of the timing run, a uniform draw |
| `scoring_plan.json` | The settings of `training/configs/scoring.yaml` and their commit, the timing result (`seconds_per_example`), `n_test_anchors`, `projected_hours`, whether scoring every example `fits`, the subset (`rule`, `seed`, `n`) and `n_scored_examples`. It is fixed once written (section 3) |
| `scored_examples.json` | The example IDs that every model is scored on: all of `test_examples.json`, or the subset |
| `configs/<model>.yaml` | The inference config of each model: `base` and `<arm>-s<seed>` |
| `runs/<run_id>/` | Inference output, laid out as in [`evaluation/README.md`, section 3](../evaluation/README.md#3-the-drive-layout) |
| `scored/<run_id>/<scoring_id>/` | Scoring output. Its files and columns are described in [`evaluation/README.md`, section 3](../evaluation/README.md#what-the-scored-files-hold) |
| `logs/` | Every executed evaluation notebook |
| `scoring_complete.json` | The scored models (`models`), the path of each model's scored folder under `scoring/` (`scored`), the settings and their commit, and `n_scored_examples`. `04_compare_arms` starts from this file |

## 5. Colab and GCP

The same notebooks run on both; only the settings differ.

- **Colab.** Open the notebook, set `BRANCH` to the commit SHA to run (section 2), keep the default storage root (a Drive folder) or set `NEP_STORAGE_ROOT`, and run all cells. The setup cell mounts Drive, clones the repository at `BRANCH` and installs the package.
- **GCP.** The notebooks run headless on a GCP machine, through `python -m nep_train.run_notebook <notebook> <executed copy>`, which saves each executed copy. The machine re-runs the notebook until its completion file exists. See [`training/gcp/README.md`](gcp/README.md) for the scripts, the commands, the commit rule and the GCP side of the GPU test run checklist. The platform recorded in each run's `environment.json` comes from `NEP_PLATFORM`.

The L4 family (Qwen) trains on Colab and the T4 family (DeepSeek) on GCP (spec 3). A family is scored on its own GPU type and on one platform.

## 6. GPU test run checklist

These points must be settled before any real budget is spent: the DeepSeek points by the GPU test run (spec 8, step 4 of section 2), the Qwen points at the start of its training on the Colab L4.

- [x] **Merging the adapter for scoring, Qwen** (2026-12-20). On the seed-0 main runs, merging into the bf16 weights changes the changed-token validation NLL by 0.53% (arm A) and 3.13% (arm B) of what training gained over the base model, under the limit of 5% set before the check. It ran before `03_score`. The result is in [`findings/findings-qwen-run.md`](findings/findings-qwen-run.md), section 5.
- [x] **Merging the adapter for scoring, DeepSeek** (2026-12-20). On the seed-0 main runs, merging into the fp16 weights changes the changed-token validation NLL by 0.04% (arm A) and 0.16% (arm B) of what training gained over the base model, under the limit of 5% set before the check. The check and its result are in [`findings/findings-deepseek-run.md`](findings/findings-deepseek-run.md), section 5.
- [x] **The worst-case smoke test, Qwen on the L4** (2026-12-20). With a microbatch of 1, the smoke test of `02_train` peaked at 17.7 of 23.7 GB, under the limit of 90% (21.3 GB). It measured 0.582 s per training example and 0.178 s per validation example, and stop and resume gave the identical state. E = 9,984 followed from it. Measurements in [`findings/findings-qwen-run.md`](findings/findings-qwen-run.md), section 2.
- [x] **The worst-case smoke test, DeepSeek on the T4** (2026-12-20). The limit is 90% of the GPU, 14.1 GB. A microbatch of 2 peaks at 10.9 GB. A microbatch of 4 peaks at 14.5 GB and is refused. Training took 1.70 s per example over the test runs, and validation 0.47 s. All measurements are in [`findings/findings-gpu-test-run.md`](findings/findings-gpu-test-run.md).
- [x] **A microbatch of 1, DeepSeek on the T4** (2026-12-20). The smoke test of `02_train` measured 1.075 s per training example and 0.30 s per validation example, with a peak of 5.74 GB. E = 4,880 followed from it. Measurements in [`findings/findings-deepseek-run.md`](findings/findings-deepseek-run.md).
- [x] **The DeepSeek tokenizer** (2026-12-19). Deletions in the middle, at the top and at the end of a file, and after non-ASCII text, all mark exactly the right token. It must load as a fast tokenizer, and its character offsets must place the deletion marker correctly: `changed_spans` marks a deletion with a one-character span at the first label character after the deleted lines. Run `changed_spans`, then `encode_example`, on one example whose label deletes lines, and check that `changed_mask` marks the token that holds that character.
- [x] **The fp16 gradient scaler, over a long run** (2026-12-20). In all 12 DeepSeek runs, 2,082 optimizer steps, the loss scale stayed at 65,536 and no step was skipped.

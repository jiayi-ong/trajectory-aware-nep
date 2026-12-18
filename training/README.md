# Training

This folder trains the two arms of the training-target experiment and scores the trained models. Arm A learns the next state `y_1`; arm B learns the durable next state. Each model family is trained and scored on its own GPU type, and results are compared within a family only.

The design is in [`docs/superpowers/specs/2026-12-18-sft-training-target-design.md`](../docs/superpowers/specs/2026-12-18-sft-training-target-design.md). Code and notebooks cite it as "spec N". The reusable logic is in `src/nep_train/`. The notebooks only call it, one step per cell, so each step can be read and checked.

Folder layout:

```
training/
  configs/     qwen.yaml, deepseek.yaml           one config per model family
               inference_qwen.yaml, ...           each family's scoring inference config (prompt and token budgets)
               scoring.yaml                       the four deferred scoring settings, plus the time budget
               scoring_metrics.yaml               the metrics every model is scored with
  notebooks/   00_prepare_data.ipynb              CPU: the example table of one family
               01_label_check.ipynb               CPU: the label check and its stop rule
               02_train.ipynb                     GPU: smoke test, search, budget E, the six main runs
               03_score.ipynb                     GPU: inference and scoring of the base model and the main runs
  decisions/   <family>/                          committed copies of each family's decision files
```

## 1. Run order

Do these steps in order, for each family. Every notebook reads `NEP_STORAGE_ROOT` (the storage root) and `NEP_FAMILY` (`qwen` or `deepseek`) in its first cell.

1. **`00_prepare_data`** (CPU). Builds the family's example table from the data-engineering export. It never reads the test split.
2. **`01_label_check`** (CPU). Reports how often arm B's label differs from `y_1` and how often it is the unchanged file.
3. **The stop rule** (spec 5.12). If `01` reports that the rule is violated, stop: revisit the data before any GPU time is spent.
4. **The GPU test run** (spec 8). About 5 hours on a GCP GPU, on the pilot export, to find bugs before the real budget is spent. Its outputs are discarded.
5. **`02_train`** (GPU). Runs, in order: the smoke test, the learning-rate search, the search decision, the budget E, then the six main runs (seed 0, 1, 2; both arms of a seed together). It writes `<family>/runs_complete.json` at the end.
6. **Commit the decisions.** Copy `<family>/decisions/` from the storage root to `training/decisions/<family>/` and commit it: `smoke.json`, `search_A.json`, `search_B.json` and `budget.json`.
7. **Set and commit `training/configs/scoring.yaml`.** The four deferred settings (`primary_trajectory_metric`, `primary_end_state_metric`, `min_follow_up`, `subset_rule`) are `null` until the team decides them. `03` refuses to start while any is unset or the file is not committed. The trajectory metric may not be a conditional metric (durability, survival, rollback, line burden, lead).
8. **`03_score`** (GPU). It starts only once `runs_complete.json` exists. It times the base model, checks that scoring fits `hours_budget`, then scores every model not yet scored. It writes `<family>/scoring_complete.json` at the end.

The code commit is part of every run's identity. So run all of `02` for one family on one commit: a seed-0 main run refuses to continue a search trial made on another commit.

## 2. Resuming

Every training and scoring step skips the work that is already finished. After a disconnect, a restart or a crash, **run the whole notebook again from the top**:

- `02` reads the decision files it already wrote, returns at once for a finished run, and resumes an unfinished run from its newest complete checkpoint on storage. Storage is the source of truth: the local copy is rebuilt from it.
- `03` reads its plan once it is written, skips every model whose scored folder is complete, and resumes an inference run that was cut off.

Two values are fixed once written and never recomputed: the budget E in `decisions/budget.json`, and the scoring plan in `scoring/scoring_plan.json`. To change either on purpose, delete the file and accept that earlier work no longer matches.

The inference notebook keeps a soft lock on each run (`LOCK`, `lock_timeout_min` 30 in the inference configs). If a session dies during inference and `03` runs again within 30 minutes, `03` waits until that `LOCK` is stale, printing the time left, and then resumes the run.

`02` refuses a `smoke.json` or `budget.json` made on another example table, for example by the GPU test run on the pilot export. Delete such files, with the runs made on that table, before training on the new table.

## 3. Where files live

Code, configs and decision files are in git. Everything that holds code text from the dataset or from a model stays under the storage root and never enters git.

```
<storage root>/                         NEP_STORAGE_ROOT: a Drive folder on Colab, the persistent disk on GCP
  data/<export>/                        the data-engineering export: trajectories.jsonl, manifest.yaml, anchors.parquet
  <family>/examples/                    examples.parquet, exclusions.parquet, validation_ids.json, provenance.json   (from 00)
  <family>/runs/<run_id>/               one folder per run: config, data order, logs, checkpoints, final/adapter/   (from 02)
  <family>/decisions/                   smoke.json, search_<arm>.json, budget.json                                 (from 02)
  <family>/runs_complete.json                                                                                      (from 02)
  <family>/scoring/                     test_examples.json, scoring_plan.json, configs/, runs/, scored/, logs/       (from 03)
  <family>/scoring_complete.json                                                                                   (from 03)
<local root>/<family>/runs/<run_id>/    NEP_LOCAL_ROOT: the working copy of each run, copied to storage at every checkpoint
```

Run IDs are `<family>-<arm>-s0-lr<rate>` for search trials and `<family>-<arm>-s<seed>` for main runs. In scoring, each model's inference run is `<family>-base` or `<family>-<arm>-s<seed>`; `<family>-timing` is the timing run, which is never scored. `scoring/logs/` holds every executed evaluation notebook, also the failed ones.

## 4. Colab and GCP

The same notebooks run on both; only the settings differ.

- **Colab.** Open the notebook, keep the default storage root (a Drive folder) or set `NEP_STORAGE_ROOT`, and run all cells. The setup cell mounts Drive, clones the branch and installs the package.
- **GCP.** The notebooks run headless on a GCP machine, through `python -m nep_train.run_notebook <notebook> <executed copy>`, which saves each executed copy. The machine re-runs the notebook until its completion file exists. See `training/gcp/` (GCP plan) for the scripts and the commands. The platform recorded in each run's `environment.json` comes from `NEP_PLATFORM`.

The L4 family (Qwen) trains on Colab and the T4 family (DeepSeek) on GCP (spec 3). A family is scored on its own GPU type and on one platform.

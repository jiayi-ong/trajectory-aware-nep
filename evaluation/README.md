# Evaluation pipeline

This folder holds the evaluation of next-edit prediction as three notebooks, one per stage, plus a notebook to read single examples. The reusable logic is in `src/nep_eval/`. The notebooks only orchestrate it, one step per cell, so each step can be read and checked.

The design is in [`docs/superpowers/specs/2026-12-13-eval-pipeline-design.md`](../docs/superpowers/specs/2026-12-13-eval-pipeline-design.md). Code comments cite it as "design N".

## Contents

1. [The stages and their boundaries](#1-the-stages-and-their-boundaries)
2. [Running inference on Colab](#2-running-inference-on-colab)
3. [The Drive layout](#3-the-drive-layout)
4. [Scoring one run, and the no-change baseline](#4-scoring-one-run-and-the-no-change-baseline)
5. [Running an analysis](#5-running-an-analysis)
6. [Versioning rules](#6-versioning-rules)
7. [What may be committed](#7-what-may-be-committed)
8. [Manual Colab acceptance checklist](#8-manual-colab-acceptance-checklist)
9. [Known limitations](#9-known-limitations)
10. [Dry run on synthetic data](#10-dry-run-on-synthetic-data)

Folder layout:

```
evaluation/
  notebooks/   inference.ipynb, scoring_v1.ipynb, analysis_v1.ipynb, cases.ipynb, synthetic_dataset.ipynb (templates, outputs cleared)
  configs/     inference/{example,ci}.yaml, scoring/{example,no_change}.yaml
  methods/     paired_tests.md, ranking_flips.md, power_and_mde.md (the statistics, with worked examples)
  analyses/    one folder per committed analysis: <analysis_id>/analysis.ipynb, tables/, figures/, findings.md
```

## 1. The stages and their boundaries

```
dataset ──► inference.ipynb ──► runs/<run_id>/ ──► scoring_v1.ipynb ──► scored/<run_id>/<scoring_id>/ ──► analysis_v1.ipynb ──► analyses/<id>/
            (needs a GPU)       code-bearing        (CPU)                 mostly code-free                  (CPU, local)         code-free
```

| Stage | Notebook | What it does | Boundary |
|---|---|---|---|
| Inference | `inference.ipynb` | Builds the schedule, renders prompts, generates predictions and saves every attempt as it finishes. Resumes interrupted runs. | Saves raw observations only. Computes no scores. |
| Scoring | `scoring_v1.ipynb` | Scores **one run per execution**: resolves each scheduled example to one status, parses the output, joins the references and computes the evidence of every configured metric. | Never runs the model and never changes a run. |
| Analysis | `analysis_v1.ipynb` | Compares the scored conditions: descriptive tables, intervals, paired tests, ranking flips, power. | Reads only code-free files. Loads no model and no dataset. |
| Cases | `cases.ipynb` | Shows one example with its code: current file, prediction, next file and the evidence rows. | For reading only. Its executed copy holds code and is never committed. |

All settings of a notebook are in its first code cell. There is no YAML for the analysis.

## 2. Running inference on Colab

Open `evaluation/notebooks/inference.ipynb` on Colab and edit the settings cell (step 1):

| Setting | Meaning |
|---|---|
| `BRANCH`, `REPO_PRIVATE`, `COLAB_CLONE_DIR` | Which code Colab clones and where. The repository is public, so `REPO_PRIVATE = False` needs no token. For a private repository, set it to `True` and store a GitHub token in Colab Secrets as `GITHUB_TOKEN`. |
| `COLAB_DRIVE_ROOT` | The Drive folder that holds `datasets/`, `runs/` and `scored/`, by default `/content/drive/MyDrive/capstone_project`. On Colab, `DRIVE_ROOT` is set to it. |
| `CONFIG_PATH` | The condition's YAML: a copy of `configs/inference/example.yaml`. |
| `OVERRIDES` | Values that replace YAML values for this execution. Usually empty. |
| `DRIVE_ROOT` | Where `runs/` is written. It depends on where the notebook runs: `COLAB_DRIVE_ROOT` on Colab, so the run outlives the Colab runtime, and the gitignored `REPO/outputs/ci/drive` elsewhere. |
| `DATASET_ROOT` | `DRIVE_ROOT/datasets/<dataset_name>/<version>`, holding `trajectories.jsonl` and `manifest.yaml`. |
| `OPERATOR` | Your short name. It becomes part of new run IDs. |
| `RUN_ID` | `None` or a run ID string (below). |

The defaults of the committed template point at the CI fixture (`tests/fixtures`). They write under the gitignored `outputs/ci/`, or on Colab under `COLAB_DRIVE_ROOT`. Each setting's comment says what to change for real use.

### `RUN_ID`

- `RUN_ID = None` starts a new run. The ID is `<UTC yyyymmdd-HHMMSS>_<operator>_<condition_id>`, for example `20261214-093005_jo_qwen15b-cap3-q4`. Runs started in different seconds always get different IDs.
- `RUN_ID = "<id>"` resumes that run, or creates it under that ID if it does not exist.
- The default is `None` on Colab, and the CI run's fixed ID `ci_cap3` elsewhere.

### Resume

A resume skips every key that already has a completed record and generates only the unfinished work. A run that is already finished is a no-op when run again.

The config has two groups of fields:

- **Output-determining fields** enter the run fingerprint: `condition_id`, the whole `model` block (including `quantization`), the prompt, the caps, the decoding settings, the seed, and the hashes of the dataset and the manifest. A resume with any of these changed is **refused**, so one run never mixes outputs from two settings.
- **Runtime fields** may change on resume: `batch_size`, `devices`, `max_attempts`, `expected_exceptions`, `progress_interval_s`, `chunk_records` and `lock_timeout_min`. Each session records the values it used in `sessions.jsonl`.

### The `LOCK` message

A session writes `runs/<run_id>/LOCK` with its session ID and a heartbeat time, and refreshes it while it runs: once right before generation starts (after the model loads), then after every batch with one device, and every `progress_interval_s` seconds by the parent process when several devices are listed. It removes the file at the end. If you start a second session on the same run while the first heartbeat is newer than `lock_timeout_min`, the notebook stops with a message that names the other session. Then:

- wait for that session to finish; or
- if you know that session is dead (for example a closed Colab runtime), delete the `LOCK` file on Drive and start again.

Every refresh (`refresh_lock`) first reads `LOCK`. If it names another session, that session took over the run, for example because loading the model took longer than `lock_timeout_min` and the lock looked stale. The refreshing session then stops with an error that says so; with several devices, the parent stops its worker processes first. Make sure only one session works on the run before you resume it.

The lock is soft, because Drive has no atomic lock. If two sessions race anyway, their files stay separate, and scoring stops on the duplicate completed key and names both files. The fix is manual: delete one session's observation files.

### Observation files

A worker starts a new observation file after `chunk_records` records (a required config field with no code default; the example config uses 200), so Drive uploads small files instead of one growing file. When `batch_size` is larger than `chunk_records`, the chunk numbers can skip. No records are lost.

A write cut off by a dying runtime leaves a half line at the end of a file. It is ignored on read, and that key is generated again. Records that Drive had not yet uploaded when the runtime died are also generated again. This is the accepted case of repeating unsaved work.

### T4 sizing and quantization

A Colab T4 has 16 GB and compute capability 7.5, so it has **no bfloat16**. The environment check the notebook calls (`check_device_support`) raises an error for `bfloat16` there. It does not fall back to another precision.

- About 3B parameters fit at `precision: float16` with `quantization: none`.
- A 7B model needs `quantization: 4bit` (NF4 weights, float16 compute). `8bit` is LLM.int8.
- Quantization needs the `quant` extra, which the Colab setup cell installs.
- Any `quantization` other than `none` requires `precision` to be `float16` or `bfloat16`. On a T4 use `float16`, since bfloat16 is refused there.

Quantization changes the model's outputs. A quantized run and an unquantized run are therefore **different conditions**. Comparing them mixes the effect of the model with the effect of quantization. Give them different `condition_id`s, and read such a comparison as "model plus quantization", never as the model alone. `quantization` is part of the fingerprint, so a run cannot silently change it.

## 3. The Drive layout

```
<DRIVE_ROOT>/
  datasets/<dataset_name>/<version>/    trajectories.jsonl, manifest.yaml
  runs/<run_id>/                        inference output (code-bearing)
    run_config.yaml                     the resolved config
    run_metadata.json                   fingerprint and its inputs, operator, created_utc, notebook name, environment, provenance
    schedule.jsonl
    sessions.jsonl                      one line per session: start, host, GPU, runtime settings, provenance
    observations/<session_id>-w<worker>-c<chunk>.jsonl
    workers/<session_id>-w<worker>.json
    logs/progress.log, <session_id>-w<worker>.log
    LOCK                                present only while a session is active
  scored/<run_id>/<scoring_id>/         scoring output
    scoring_metadata.json, scoring_config.yaml
    examples.parquet                    one code-free row per scheduled example
    evidence/<metric_name>.parquet      code-free evidence rows of each metric
    texts.parquet                       code-bearing: predictions and raw outputs
```

`scored/` is a separate top-level folder. For analysis you download only `scored/`, never the large raw observations in `runs/`.

Names:

- Session ID: `<UTC yyyymmddTHHMMSS>-<4 hex>`. The random part means two sessions can never write the same file.
- Scoring ID: `scoring_v1-<8 hex>`.
- Scored key: `<run_id>/<scoring_id>`.

### What the scored files hold

The tables are long: one row per example, or one row per block. `example_id` is `<trajectory_id>:<anchor_index>` and joins all of them, and the dataset as well.

**`examples.parquet`**, one row per scheduled example. The column types are in `EXAMPLE_COLUMNS` of `src/nep_eval/scoring/tables.py`.

| Columns | What they hold |
|---|---|
| `run_id`, `scoring_id`, `condition_id`, `example_id`, `candidate_index`, `trajectory_id`, `developer_id`, `language`, `anchor_index` | Identity. `candidate_index` is always 0 |
| `requested_context_cap`, `context_length`, `context_length_used`, `n_dropped_diffs` | The earlier steps requested, available and shown in the prompt, and the earlier diffs left out so that the prompt fits |
| `available_follow_up` | The number of observed later states |
| `generation_status`, `attempts`, `failure_reason`, `stop_reason`, `hit_max_new_tokens` | `completed`, `skipped`, `failed`, or `baseline` for the no-change baseline; the number of records for the example; the exception type of a failure; why generation stopped |
| `prompt_token_count`, `generated_token_count` | Token counts |
| `session_id`, `worker_id`, `batch_id`, `batch_size`, `batch_latency_s`, `batch_duration_s`, `gpu_peak_allocated_bytes`, `gpu_peak_reserved_bytes` | Where the example was generated, in which batch, how fast, and the peak GPU memory |
| `parse_status`, `parse_reason`, `is_valid` | `valid` or `invalid`, the reason for an invalid output (for example `unterminated`), and whether the output parsed into a file |
| `n_ref_blocks`, `work_needed` | The edit blocks and the line work from the current file to `y_1` |

**`evidence/<metric_name>.parquet`**, the evidence rows of one configured metric. Every table has these columns:

- `run_id`, `scoring_id`, `metric_name`, `example_id`, `developer_id`, `trajectory_id` and `anchor_index`;
- `follow_up`: F, the number of observed later states;
- `status` (`ok`, `censored` or `unavailable`) and `reason`, which is null when the status is `ok`. Only `ok` rows enter the pooled value. [`docs/metric-definitions.md`](../docs/metric-definitions.md), section 2.3, explains the statuses.

A block-unit metric has one row per predicted block, numbered by `block_index`. An example without a block gets one row, with a null `block_index`. Each metric adds its own columns:

| Registry key | Unit | Added columns |
|---|---|---|
| `coverage` | example | `is_valid` |
| `exact_match` | example | `is_valid`, `em` |
| `exact_within` | example | `is_valid`, `hit`, `early_hit` |
| `line_jaccard` | example | `is_valid`, `jaccard` |
| `edit_f1`, `location_f1`, `content_f1`, `terminal_f1` | example | `is_valid`, `n_pred_blocks`, `n_ref_blocks`, `match_credit` |
| `stable_f1` | example | `n_pred_blocks`, `n_ref_blocks`, `n_stable_ref`, `match_credit` |
| `fir`, `unnecessary_lines` | example | `is_valid`, `n_pred_blocks`, `n_ref_blocks`, `work_remaining` |
| `work_reduction`, `worsening_rate` | example | `is_valid`, `work_needed`, `work_remaining` |
| `future_at_w` | example | `future_best`, `best_offset` |
| `durability` | example | `durability`, `m` |
| `line_burden` | example | `n_added_lines`, `never_seen`, `later_lost` |
| `rollback_at_h` | block | `block_index`, `lost` |
| `survival` | block | `block_index`, `duration`, `event` |
| `lead`, `lead_lines` | block | `block_index`, `hit`, `lead`, `lead_lines` |

The most used added columns:

- `n_pred_blocks` counts the edit blocks from the current file to the prediction. `n_ref_blocks` counts them from the current file to the reference: `y_1`, or the last observed state for `terminal_f1`. `match_credit` is the summed credit between the two sets of blocks, M(P, R) in the metric definitions.
- `n_stable_ref` counts the reference blocks that are still in place at every state up to `y_k`. Over the `ok` rows, stable precision is Σ `match_credit` / Σ `n_pred_blocks`, and stable recall is Σ `match_credit` / Σ `n_stable_ref`. Edit F1 uses Σ `n_ref_blocks` for recall.
- `work_needed` is the line work from the current file to `y_1`, and `work_remaining` the line work from the prediction to `y_1`.
- `rollback_at_h` gives a row to every predicted block. A block that is not in `y_1` is `unavailable` ("not present at the target"). For a block that is in `y_1`, `lost` is true when the block is gone at `y_H`. Rollback is the share of `ok` rows with `lost` true.

The other added columns are named after the symbols in their metric's definition, in `docs/metric-definitions.md`.

**`texts.parquet`**, code-bearing: `example_id`, `prompt_text`, `raw_output`, and `predicted`, the parsed file. `predicted` is null when the output did not parse.

**`scoring_metadata.json`** holds:

- the counts: `n_scheduled`, `n_valid`, `n_missing`, `coverage`, `generation_counts` and `parse_counts`;
- the scoring identity (`identity`): the resolved config, the parser, diff and match versions, and each metric's version;
- what was scored: `run_id`, `condition_id`, `predictions` (`model` or `no_change`), `run` (the run's model, revision, precision, quantization, prompt, decoding and seed), `schedule_hash` and `dataset_sha`;
- `max_attempts_used` (section 4);
- the provenance: `provenance`, `environment`, `created_utc` and `notebook_version`.

`scoring_config.yaml` is the resolved scoring config.

## 4. Scoring one run, and the no-change baseline

Open `scoring_v1.ipynb`, edit the settings cell and run it. Key settings: `RUN_ID`, `SCORING_CONFIG_PATH` (a copy of `configs/scoring/example.yaml`), `RUNS_ROOT`, `SCORED_ROOT` and `DATASET_PATH` (the dataset file the run used; scoring checks that it is byte-identical). `RUNS_ROOT` and `SCORED_ROOT` are the `runs/` and `scored/` folders of `DRIVE_ROOT`, which is set as in inference.

Rules:

- **One run per execution.** To score several runs, execute the notebook once for each.
- **The scoring ID** is `scoring_v1-<first 8 hex of sha256 of the resolved scoring identity>`. The identity holds the resolved scoring config (not paths), the parser, diff and match versions, and each metric's registry version. Because the config is resolved first, an explicit default parameter gives the same ID as an omitted one. The git commit is recorded in the metadata but is not hashed.
- **Never overwrites.** If `scored/<run_id>/<scoring_id>/` exists, the notebook stops. The same scoring of the same run always lands in the same folder.
- **A model run must be finished** before it is scored, unless the scoring config sets `allow_incomplete_run: true`. A key is finished when it has a completed record, a skipped record, or `max_attempts` failed records. `max_attempts` may change on resume, and `run_config.yaml` keeps only the first session's value, so the check uses the value of the last session in `sessions.jsonl`: the setting that inference last ran with. `scoring_metadata.json` records it as `max_attempts_used`, which is `null` for the no-change baseline because the baseline does not apply the check.
- **Metrics** are the `{name, key, params}` entries of the config. One metric can appear several times with different parameters, under different names.

### The no-change baseline

Score the baseline with `configs/scoring/no_change.yaml` (`predictions: no_change`). The prediction is the current file, unchanged. It has the same metrics as `example.yaml`. In its scored folder:

- the condition is `no_change`;
- every generation status is `baseline`;
- coverage is 1.0;
- the run need **not** be finished, because no generation is used. It still needs the run's schedule, which fixes the examples.

The baseline's predictions do not depend on the run's model, only on its schedule (and the dataset). So score the baseline once per schedule, with the same scoring config as the runs, not once per run. When several runs share a schedule (the same `schedule_hash`), select only one baseline in the analysis with `SELECT_IDS`. Two baselines of one schedule would collide on the label `no_change`, and a repeated arm only adds tests to the Holm family.

### Code-free and code-bearing files

`examples.parquet`, `evidence/*.parquet` and `scoring_metadata.json` are code-free. `texts.parquet` holds code and stays on Drive. Before writing, `write_scored` checks that every code-free table has no text column outside an allow-list of ID, status and reason columns. For a failed example, `failure_reason` in `examples.parquet` holds only the exception type. The exception message can quote input text, so it stays in the run's observation records in `runs/`.

### Registry versions

Analysis refuses a scored metric whose registry version has changed since it was scored. Re-score the run with the current code instead. The new scoring gets a new scoring ID, and the old folder stays.

## 5. Running an analysis

1. Download the scored folders you need from Drive `scored/` into `outputs/scored/` in the repository, keeping the layout `<run_id>/<scoring_id>/`. `outputs/` is gitignored. Analysis reads only `scoring_metadata.json`, `examples.parquet` and `evidence/` of each folder, so you need not download `texts.parquet`, which holds code.
2. Copy `evaluation/notebooks/analysis_v1.ipynb` to `evaluation/analyses/<analysis_id>/analysis.ipynb`, with a dated ID such as `20261220_model_ranking`.
3. In the copy's first cell, set `ANALYSIS_ID`, `ANALYSIS_DIR` (`REPO / "evaluation" / "analyses" / ANALYSIS_ID`), `SCORED_ROOT` (`REPO / "outputs" / "scored"`, the folder from step 1) and `SELECT` or `SELECT_IDS`. Review the other settings: `CONVENTIONAL`, `NOVEL`, `PAIRS`, `N_REPLICATES`, `BOOTSTRAP_SEED`, `ALPHA`, `SESOI`, `BREAKDOWNS`.
4. Run the copy top to bottom, **in its own folder**. The folder must not exist yet, or must hold only that notebook copy. Earlier results are never overwritten.
5. Write `findings.md` by hand, in the format of [`eda/README.md`](../eda/README.md#findings-files). Keep what was observed apart from what it is taken to mean.

Details of the settings:

- **Metrics.** Part 4 (descriptive) covers the metrics in `CONVENTIONAL + NOVEL`. To see a metric there, add its name to one of the lists. Metrics whose direction is descriptive are shown but never ranked or tested.
- **Holm family.** The family `F` is every (pair, metric) test that has a defined p-value. Tests that are unavailable are reported, count as not resolved and are not in `F`.
- **Bootstrap resolution.** With `N_REPLICATES = 2000`, the smallest non-zero bootstrap p-value is `2 / N_REPLICATES`. Part 6 prints `|F|`, `ALPHA/|F|` and `2 / N_REPLICATES`, and warns when `ALPHA/|F| < 20/N_REPLICATES`. The warning suggests `N_REPLICATES >= 20 * |F| / ALPHA`.
- **Colab.** Open `analysis_v1.ipynb` on Colab, review its settings and run it. A setup cell mounts Drive, clones `BRANCH` and installs the package. On Colab, `SCORED_ROOT` is `COLAB_DRIVE_ROOT/scored`, read straight from Drive, so nothing is downloaded. The results go to `COLAB_DRIVE_ROOT/analyses/<ANALYSIS_ID>/`, and `ANALYSIS_ID` defaults to the UTC time of the execution, so every execution writes a new folder. To commit such an analysis, download that folder and the executed notebook, saved as `analysis.ipynb`, into `evaluation/analyses/<ANALYSIS_ID>/`.

The statistics are explained, with worked examples, in `methods/paired_tests.md`, `methods/ranking_flips.md` and `methods/power_and_mde.md`.

To read single examples, use `cases.ipynb`: set `SCORED_DIR` (replace its CI default with your scored folder), `DATASET_PATH` and `EXAMPLE_ID`. Unlike analysis, it reads `texts.parquet`, so the scored folder must include that file. Analysis tables hold no example-level rows, so take `EXAMPLE_ID` from the `example_id` column of the scored folder's `examples.parquet` or of one of its evidence tables. It has the form `<trajectory_id>:<anchor_index>`, for example `t1:3`.

## 6. Versioning rules

- **`inference.ipynb`** is one file, tracked in git. Each run records the git commit, the notebook file name and library versions. A change that alters outputs for the same config must also change the fingerprint inputs or the prompt version, so old and new runs cannot mix silently.
- **`scoring_vN.ipynb` and `analysis_vN.ipynb`:**
  - Once a version has produced a scored folder on Drive, or a committed analysis, its code cells are frozen.
  - Any change that could change saved outputs goes into the next file, for example `scoring_v2.ipynb`. This includes a new step, a changed rule, a changed default and a changed population.
  - Markdown-only and display-only edits may be made in place.
- **Helpers in `src/`:** a change of behaviour of a metric, the parser, diffs or matching gets a new versioned name (for example `match_v2`) instead of changing the old one. Old notebook versions keep their meaning. They are guaranteed to reproduce only at their recorded commit.
- **Templates** in `evaluation/notebooks/` are committed with outputs cleared. An analysis is an executed copy of the template, saved in `evaluation/analyses/<analysis_id>/`.
- **Commit code changes before running a stage.** Each stage records the git commit it ran from (`collect_provenance`): inference in `run_metadata.json` and `sessions.jsonl`, scoring in `scoring_metadata.json`, analysis in `metadata.json`. The commit identifies the code only if all of it was committed; nothing records uncommitted changes. The settings a stage ran with are saved by the stage itself.

## 7. What may be committed

May be committed:

- code-free analysis outputs: `tables/`, `figures/`, `settings.json`, `selection.csv`, `metadata.json`, `findings.md`;
- the executed copy `analysis.ipynb`;
- the notebook templates (outputs cleared) and `cases.ipynb` (outputs cleared).

The notebook prints paths, and writes them into `settings.json`, through `shareable_path`. A path inside the repository is written relative to it, a path inside the home folder starts with `~`, and any other path is cut to its final folder name. `selection.csv` names each scored folder only by its `scored_key`. Tracebacks or warnings in an executed copy can still print library paths, so **read the executed copy before committing it**.

Never commit:

- `runs/` (prompts and raw model output);
- `texts.parquet`;
- datasets;
- an executed `cases.ipynb`, because its outputs contain code;
- anything under `outputs/` (gitignored).

`.gitignore` ignores every folder named `runs/` or `scored/`, and every file named `texts.parquet`, wherever they are in the repository. A dataset is ignored only inside the top-level `data/` folder or an `outputs/` folder.

## 8. Manual Colab acceptance checklist

**Status: not yet run.** This needs a Colab T4 and the shared Drive, so the automated tests cannot cover it. Run it once on a small slice of data with a small real model, and tick each item.

- [ ] Run `inference.ipynb` on a T4 at `precision: float16`, `quantization: none`. The run finishes.
- [ ] Run it again with `quantization: 4bit` and `precision: float16` (a new `condition_id`). The run finishes.
- [ ] Start a run, interrupt it in the middle, then run again with the same `RUN_ID`. Confirm on Drive that no key that was already completed was generated again. Check that each key has one completed record across all observation files, and that a new session line is in `sessions.jsonl`.
- [ ] Confirm that a resume with a changed `model.quantization` is refused.
- [ ] Start a second session on a running run and check the `LOCK` message.
- [ ] Score the run, and score the no-change baseline.
- [ ] Download `scored/`, run an analysis locally, and check that the committed outputs hold no absolute paths.

## 9. Known limitations

- Scoring handles one run per execution. Several runs need several executions.
- Only candidate 0 is scored (`candidate_policy: first`), and states hold one file.
- Kaggle setup, a vLLM backend and multi-GPU sharding are not provided. Data parallelism uses one model copy per listed device.
- The `LOCK` is soft, and Drive durability is not guaranteed (see section 2).
- The analysis offers cluster-bootstrap percentile intervals only. BCa or studentized intervals, equivalence tests and seed aggregation are left out. Percentile intervals can under-cover at about 114 clusters (`methods/paired_tests.md`, section 8).
- The common-support control of the ranking flips does not cover restrictions that depend on the prediction, such as durability needing predicted blocks (`methods/ranking_flips.md`, section 5).
- Rank correlation over a few conditions is descriptive only.
- Temporal metrics can be scored, but their retention rule should be accepted, and checked on hand-labelled data, before their results are interpreted.
- There is no interactive report. The key columns of the output files (`run_id`, `scoring_id`, `example_id`, `metric_name`) are designed to feed one later.
- The notebook tests run on the CI fixture with a dummy model. Real-model behaviour on a T4 is covered only by the manual checklist in section 8.

## 10. Dry run on synthetic data

`notebooks/synthetic_dataset.ipynb` writes a small synthetic dataset in the data contract, so the whole pipeline can be run with a real model before the normalized dataset is ready. It can also serve as the small slice of data for the checklist in section 8.

- **Source.** The seeded simulator of `metric-assessment` (`nep_assess.simulation`, see `docs/simulation.md`), exported by `nep_assess/simulation/export.py`. Only the file text of each state is exported, never the simulator's latent truth.
- **Size.** With the default settings: 18 developers, 34 trajectories and 175 examples. Files have at most 75 lines (about 1,700 characters).
- **Coverage.** Every trajectory length from 2 to 11 states is present at least 3 times. So under context caps 1, 3 and 5, every cell (context length, follow-up 1 to 6) has at least 3 examples. The notebook stops if a cell has fewer. Follow-up 6 is one past the largest default censoring threshold (durability, H = 5).
- **What the results mean.** The code is generated filler that means nothing to a model. Scores, rankings and flips on this dataset say nothing about a model or a metric. The dry run checks the mechanics and the output files only.

Steps:

1. Run `synthetic_dataset.ipynb` locally. It writes `outputs/datasets/synthetic_sim/1/` (gitignored).
2. Upload that folder to `<DRIVE_ROOT>/datasets/synthetic_sim/1/`.
3. Copy `configs/inference/example.yaml` and set:
   - `condition_id: synth-<model>-cap3`, so synthetic runs are recognizable in run IDs and in the analysis index;
   - the `model` block;
   - a `context_cap` from the notebook's `CONTEXT_CAPS`;
   - `max_input_tokens: 4096` and `max_new_tokens: 1024`.
4. Run `inference.ipynb` with `DATASET_ROOT = DRIVE_ROOT / "datasets/synthetic_sim/1"`. For a model-against-model pair, run a second condition too, for example `context_cap: 1`.
5. Score each run with `configs/scoring/example.yaml`, and the schedule once with `configs/scoring/no_change.yaml`.
6. Run the analysis in a folder under `outputs/`, or on Colab, where it writes to Drive. Not under `evaluation/analyses/`, so synthetic results stay out of the committed record.

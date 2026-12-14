# Evaluation pipeline v2: design

- **Date:** 2026-12-13
- **Branch:** `feat/eval-pipeline`, from `feat/evaluation` (worktree `.claude/worktrees/feat-eval-pipeline`)
- **Status:** draft for approval

Labels used in this document:

- **[Decided]** the research lead decided this in the design conversation.
- **[Call]** a decision made while writing this design. It can be overruled.
- **[Builder]** left to whoever implements the plan, within the rules given.

---

## 1. Intent

The current pipeline runs inference, scoring and analysis through three short notebooks. Each one calls a single function (`run_inference`, `run_scoring`), or a few functions that hide most of the method. A researcher who audits a result has to read several modules to see what happened. That conflicts with the project's first principles: reviewability and explicit methodology.

This redesign has four aims:

1. **Every methodological step is visible in a notebook cell.** The researcher sees each step, runs it alone and inspects its output. Helpers in `src/` do small, named jobs. The notebook orchestrates them. No function runs a whole stage.
2. **Many team members can run many inference configs at the same time** on Google Colab (one T4 GPU by default), writing to one shared Google Drive. Every run carries enough metadata to reproduce it and trace where it came from. A run that dies part-way resumes without losing finished work.
3. **Scoring and analysis can change over time without losing old versions.** Each scored result and each analysis records exactly which notebook version and code produced it.
4. **Analysis answers the current research question.** Does the ranking of models under conventional next-edit metrics change under the novel temporal metrics? And is each change in ranking a real difference or within noise?

A later goal shapes the outputs now: an interactive report. It would show a group of runs at a high level and let a reader drill down to one example's prompt, prediction and scores. The report itself is not part of this work. The output tables are designed so it can be built later without changing them.

---

## 2. Goals, non-goals and anti-goals

### Goals

- **G1.** Three stage notebooks (inference, scoring, analysis) with all settings at the top and one step per cell. Each step has plain-language markdown and, where a step implements a formula, the formula.
- **G2.** Inference runs end to end on a Colab T4. It writes to a mounted shared Drive, resumes after an interruption, shows a progress bar, supports 4-bit and 8-bit quantization and can still use several GPUs, one worker per GPU.
- **G3.** Scoring runs one run at a time. The set of metrics is chosen in the scoring config, from the metric registry. Every scored output has a version identity.
- **G4.** Analysis gathers several scored runs (different configs, seeds included) and selects a subset in the notebook. It then runs two clearly separated parts: descriptive analysis and paired statistical tests.
- **G5.** Standalone `.md` files explain the statistics (paired tests, ranking flips, power and minimum detectable effect). They are not tied to any run.
- **G6.** Outputs are split into code-free files and code-bearing files. Code-free files can be committed. Code-bearing files stay on Drive.

### Non-goals (this iteration)

- The interactive report (HTML or web app). Only its data needs shape the outputs.
- Sharding one model across several GPUs. **[Decided]**
- Choosing the final set of novel metrics. The pipeline takes any registered metric with any parameters. **[Decided]**
- Statistical tests other than paired tests: for example equivalence tests, mixed models or BCa intervals. **[Decided: paired tests first]**
- Combining several seeds of one config into one condition. Each seed's run stays its own condition (see 7.6).
- Kaggle support. The platform-setup cell targets Colab only. **[Call]**
- A faster generation backend such as vLLM. The existing Hugging Face backend is kept.
- Policies for selecting among several candidates. Only candidate 0 is scored, as today.

### Anti-goals (a failure even if it works)

- A notebook cell that calls one function doing a whole stage (`run_inference()`, `run_analysis()`), or classes that hold hidden state between cells.
- A YAML config for analysis. **[Decided]** Every analysis setting lives in the analysis notebook's first code cell.
- Any file containing code (prompts, model outputs, code states) in git. **[Decided]**
- Silent fallbacks: for example a different device, a different precision or dropped failures.
- Overwriting a finished run, scored output or analysis.

---

## 3. Constraints (facts)

- **T4 GPU:** about 15 GB of usable memory and no native bfloat16 support. Float16 fits models up to about 3B parameters with 4k-token prompts. A 7B model needs 4-bit or 8-bit quantization (`bitsandbytes`, which supports the T4).
- **Colab sessions end without warning.** That happens on idle timeout, after about 12 hours at most, or when the browser disconnects. Finished work must already be on Drive.
- **Google Drive, mounted in Colab:**
  - Writes reach Drive in the background, after a delay. When the runtime dies, the last few seconds of writes can be lost.
  - Drive gives no reliable lock between machines.
  - A file that grows by small appends is uploaded again as a whole. Large append files are therefore slow to sync.
  - Files created on another machine may appear only after a delay.
- **DECODE requires approved research access.** The `llm-trajectory-analysis` area already refuses to commit code or row-level text. The same rule applies here.
- **Colab's Python version.** `pyproject.toml` pins `requires-python = ">=3.11,<3.12"`, but Colab currently ships a newer Python. The pin must be widened, and tested on Colab's version, before `pip install -e .` can work on Colab.
- **The registry already supports configurable metrics.** `feat/evaluation` has a registry of 20 metrics (`src/nep_eval/metrics/registry.py`). Each metric has an evidence function (rows for one input) and a pool function (named pooled values for a table of rows). Evidence rows hold only IDs, counts and scores, never code.
- **Paired-test machinery already exists.** It is in `src/nep_assess/stats/`: cluster-bootstrap replicates for ratio-of-sums metrics and paired differences on a shared weight matrix (`bootstrap.py`, `compare.py`), and bootstrap p-values, Holm adjustment, minimum detectable effect, power and design effect (`inference.py`).
- **The existing inference internals are tested and reused.** Schedule building, fingerprinting, append-only observation files with truncated-tail detection, remaining-work computation, batch rendering and generation, and retries at batch size 1 all stay. Only the orchestration and file naming change.

---

## 4. Approaches considered

### 4.1 Keeping old scoring and analysis versions **[Decided: A]**

| Option | Summary | Trade-off |
|---|---|---|
| **A. Versioned notebook files, frozen once used** | `scoring_v1.ipynb` stays as it is. A method change creates `scoring_v2.ipynb`. Output folder names carry the version. Analysis executions are saved as executed copies. | Old versions are visible side by side. They are guaranteed to reproduce at their recorded git commit, but not necessarily with today's code. |
| B. One notebook per stage, with versions as git tags | Least clutter. | Old versions are not visible side by side, which was asked for. |
| C. Self-contained version folders, each with its own copy of the helper code | Old versions keep running on today's code. | Helper code is duplicated, and fixes must be copied by hand. |

A was chosen. Section 6.3 gives its rules.

### 4.2 Where the metric code comes from **[Call]**

The branch starts from `feat/evaluation`, not `dev`. `feat/evaluation`'s registry already makes the metric set a configuration choice (G3). `dev`'s scoring hard-codes metrics 1–5 as columns. Starting from `dev` would mean either rebuilding the registry or a hard merge later. The `metric-assessment/` area comes along unchanged.

### 4.3 Where runs are gathered **[Call]**

Gathering several runs is the first step of the analysis notebook, not a separate scoring stage. No metric needs two runs' predictions at once, so a separate stage would only copy tables. The analysis notebook scans the downloaded scored folders and shows an index table. The settings cell selects a subset of that table.

### 4.4 How inference stays readable **[Call]**

The single-device generation loop is written out in the notebook: render a batch → generate → save, then a retry pass. Each step calls an existing helper. With several GPUs, each worker process runs the same loop with the same per-batch helper (`process_batch`), because a process start needs an importable function. The loop in the notebook is the reference. An equivalence test (section 9) checks that the two loops produce the same records.

---

## 5. Decisions from the design conversation

1. Approach A for versioning.
2. No YAML for analysis. All analysis settings are in the notebook.
3. Inference and scoring keep YAML configs. These are the configs teammates share and launch runs from. Each notebook's top cell names the YAML file and may override fields in a visible `OVERRIDES` dict.
4. Metrics are fully configurable per scoring config. The pipeline does not wait for a decision on the novel metric set.
5. Paired tests come first.
6. 4-bit and 8-bit quantization is allowed, recorded and documented. Multi-GPU sharding is out of scope.
7. "Aggregate" means gathering runs of different configs, seeds included.
8. Reports and files containing code are excluded from git.
9. Build order: inference, then scoring, then analysis. The interactive report comes later.
10. Standalone `.md` files hold theoretical calculations and considerations that are not tied to runs.

---

## 6. Design

### 6.1 Repository layout

The pipeline moves into its own area, like `eda/`, `llm-trajectory-analysis/` and `metric-assessment/`.

```
evaluation/
  README.md                       how to run each stage, layouts, versioning rules, T4 guidance
  methods/                        theory, not tied to any run
    paired_tests.md
    ranking_flips.md
    power_and_mde.md
  configs/
    inference/
      example.yaml                commented template
      ci.yaml                     CI fixture, dummy model
    scoring/
      example.yaml                commented template (model predictions)
      no_change.yaml              the no-change baseline
      ci.yaml                     CI fixture
  notebooks/
    inference.ipynb               one file; changes are tracked in git
    scoring_v1.ipynb              frozen once used (6.3)
    analysis_v1.ipynb             frozen once used (6.3)
    cases.ipynb                   look at single examples, code included; committed with outputs cleared
  analyses/<analysis_id>/         one committed folder per analysis (6.7.10)
src/nep_eval/                     helpers the notebooks import (6.9)
```

**[Call] The old top-level pipeline is retired.** The current `notebooks/01_inference.ipynb`, `02_scoring.ipynb` and `03_analysis.ipynb`, the top-level `configs/` and the entry points `run_inference` and `run_scoring` are removed. They stay in git history at the last commit before the switch. They are a restructure that the new notebooks replace, not a method version that old results depend on. `README.md` and `CONTRIBUTION.md` are updated to point to `evaluation/`.

### 6.2 Shared Drive layout

```
<DRIVE_ROOT>/                                  e.g. /content/drive/Shareddrives/<team>/nep-eval
  datasets/<dataset_name>/<version>/           trajectories.jsonl, manifest.yaml
  runs/<run_id>/                               inference output (code-bearing)
    run_config.yaml                            the resolved config
    run_metadata.json                          fingerprint and its inputs, environment, created_by, created_at
    schedule.jsonl
    sessions.jsonl                             one line per session: start, host, GPU, batch size, devices, provenance
    observations/<session_id>-w<k>-c<chunk>.jsonl
    workers/<session_id>-w<k>.json             device, load and warm-up times, library versions
    logs/progress.log, <session_id>-w<k>.log
    LOCK                                       the active session's id and last heartbeat time
  scored/<run_id>/<scoring_id>/                scoring output (6.6)
```

`scored/` is a separate top-level folder, so analysis needs to download only scored folders, never the raw observations. Raw observations are large because they include every prompt.

**Run ID.** **[Call]** The notebook setting `RUN_ID` controls this.

- `RUN_ID = None` starts a new run with a generated ID: `<UTC yyyymmdd-HHMMSS>_<operator>_<condition_id>`, for example `20261214-093005_jo_qwen15b-cap3-q4`. `operator` is a short name set in the notebook settings.
- `RUN_ID = "<id>"` resumes that run, or creates it under that ID if it does not exist yet. The CI fixture uses this with a fixed ID.

The run's fingerprint (unchanged from today) refuses a resume with different output-determining inputs.

**Sessions replace segments.** **[Call]** Each start or restart of inference is one session. Its ID is `<UTC timestamp>-<4 random hex characters>`. Session IDs and file names include randomness, so two sessions can never write the same file, even when both start on the same run by mistake. (Today's segment number is `len(segments)`, which two sessions could compute at the same moment.)

**LOCK file.** **[Call]**

- A session writes `LOCK` with its session ID and a heartbeat time, and updates it after every batch.
- A new session on the same run refuses to start if `LOCK` names another session whose heartbeat is newer than `lock_timeout_min` (default 30). The error says how to proceed: wait, or delete `LOCK` if that session is known to be dead.
- The session removes `LOCK` at the end.

This lock is not atomic: Drive has no atomic lock. It catches the realistic mistake, two people resuming the same run. If two sessions still race, their files stay separate, and the duplicate-completion check at scoring (`two completed records for key`) stops with both file names. The fix is manual: delete one session's files.

**Chunked observation files.** **[Call]** A worker starts a new observation file after `chunk_records` records (default 200). Drive then re-uploads small files instead of one growing large file. `read_observations` already reads every `*.jsonl` file in sorted order, and the truncated-tail check works per file.

**Durability on Drive.** Records are appended with flush and `fsync`, as today. On Drive this does not guarantee upload before the runtime dies. Records lost this way are missing on resume and are generated again. That is the allowed case of "active, unsaved work may need to be repeated". The last cell calls `drive.flush_and_unmount()`.

### 6.3 Versioning rules (approach A)

- **`inference.ipynb`** is a single file. Its changes are tracked in git. Every run records the git commit, the notebook file name and the library versions. Inference changes rarely. A change that changes outputs for the same config also changes the fingerprint inputs or the prompt version, so it cannot mix silently with an older run.
- **`scoring_vN.ipynb` and `analysis_vN.ipynb`:**
  - Once a version has produced a scored folder on the shared Drive, or a committed analysis, its code cells are frozen.
  - Any change that could change saved outputs creates the next version file, for example `scoring_v2.ipynb`. Such changes include a new step, a changed rule, a changed default or a changed population.
  - Markdown-only and display-only edits may be made in place.
- **Helpers in `src/`** follow the existing rule for metrics, the parser, diffs and matching. A change of behaviour gets a new versioned name, for example `match_v2`, instead of changing the old one in place. Old notebook versions then keep their meaning. They are guaranteed to reproduce only at their recorded commit.
- **Scoring ID.** `scoring_id = "<notebook version>-<first 8 hex characters of sha256(scoring identity)>"`, for example `scoring_v1-3fa2c1d0`.
  - The scoring identity is the resolved scoring config (not paths), plus the parser, diff and match versions and each configured metric's registry version.
  - The same scoring of the same run therefore always gets the same folder name, and the notebook refuses to overwrite it.
  - The git commit is recorded in the metadata, not hashed. Otherwise every commit would create a new ID.
- **Analysis.** An analysis is an executed copy of `analysis_vN.ipynb`, saved as `evaluation/analyses/<analysis_id>/analysis.ipynb` and committed with its code-free outputs. The template in `notebooks/` stays clean, with outputs cleared. This follows the copy-then-run convention of `llm-trajectory-analysis`.

### 6.4 The output contract (designed for later drill-down)

All tables are long and tidy, one row per unit, with stable identity keys. A future report can then go from a group of runs to one run, one metric, one breakdown cell, a list of examples and finally one example's texts and scores, by joining on keys alone.

| Key | Meaning |
|---|---|
| `run_id` | one inference run |
| `scoring_id` | one scoring of one run |
| `example_id` | `<trajectory_id>:<anchor_index>` |
| `candidate_index` | always 0 in scored tables (candidate policy "first") |
| `trajectory_id`, `developer_id`, `anchor_index` | grouping, clustering and the dataset join |
| `block_index` | the predicted or reference block, in block-unit evidence |
| `metric_name` | the configured name of a metric entry (6.6.1) |

**Code-free versus code-bearing.** Every file is one or the other, never both.

| Code-free (may be committed, may go into a shared report) | Code-bearing (Drive only, never committed) |
|---|---|
| `scored/.../examples.parquet`, `scored/.../evidence/*.parquet`, `scored/.../scoring_metadata.json`, every analysis table and figure | `runs/<run_id>/` entirely, `scored/.../texts.parquet`, the dataset |

Reference code states (current, next, later states) are **not** copied into scored folders. They are read from the dataset by `trajectory_id` and `anchor_index`, so there is one source of truth. **[Call]**

A write-time check, `assert_code_free(table)`, refuses a code-free table with a text column outside an allow-list of ID, status and reason columns. **[Call]** This reuses the idea of `llm-trajectory-analysis`'s write-time check.

### 6.5 Inference notebook (`evaluation/notebooks/inference.ipynb`)

#### 6.5.1 Config

The YAML (`evaluation/configs/inference/*.yaml`) holds only experiment settings that every teammate shares. Machine-specific paths and runtime choices go in the notebook settings cell.

| Where | Fields |
|---|---|
| YAML: output-determining (fingerprinted) | `condition_id`, `dataset` (path relative to `DRIVE_ROOT`), `manifest`, `split`, `split_policy`, `prompt`, `context_cap`, `max_input_tokens`, `max_new_tokens`, `num_candidates`, `generation_seed`, `model` (`backend`, `model_id`, `revision`, `tokenizer_id`, `tokenizer_revision`, `precision`, **`quantization`**: `none`, `8bit` or `4bit`), `decoding` |
| YAML: runtime (recorded per session, may change on resume) | `batch_size`, `devices`, `max_attempts`, `expected_exceptions`, `progress_interval_s`, `chunk_records`, `lock_timeout_min` |
| Notebook settings cell | `CONFIG_PATH`, `OVERRIDES` (a dict, applied to the YAML and printed), `DRIVE_ROOT` (where `runs/` is written), `DATASET_ROOT` (what the YAML's `dataset` and `manifest` paths are relative to; usually `DRIVE_ROOT/datasets`), `OPERATOR`, `RUN_ID` (6.2) |

`run_id` and `output_root` leave the YAML. **[Call]** Both are per execution or per machine, not part of the experiment.

**Quantization** (`bitsandbytes`, new optional extra `quant`):

- `8bit` uses LLM.int8.
- `4bit` uses NF4 with float16 compute.
- The quantization settings are part of the fingerprint and of `run_metadata.json`.
- A quantized model is placed with `device_map={"": device}` instead of `.to(device)`.
- Quantization on CPU raises an error.
- `precision: bfloat16` on a GPU without bfloat16 support (compute capability below 8.0, which includes the T4) raises an error. It does not fall back.
- The README gives T4 sizing guidance: about 3B parameters at float16, 7B at 4-bit.
- Analysis shows quantization per condition (7.2), because comparing a quantized model with an unquantized one is a confounded comparison.

#### 6.5.2 Cells

Each step is a markdown cell (what and why, in plain words) followed by a code cell.

1. **Settings.** `CONFIG_PATH`, `OVERRIDES`, `DRIVE_ROOT`, `DATASET_ROOT`, `OPERATOR`, `RUN_ID`.
2. **Platform setup (Colab).** This cell runs only when `IN_COLAB = "google.colab" in sys.modules`, so the same notebook also runs locally and in CI.
   - Mount Drive.
   - Clone the repo at a named branch or commit into `/content/`. If the repo is private, read a GitHub token from Colab Secrets.
   - Run `pip install -e ".[hf,quant]"`. Colab's preinstalled torch satisfies the unpinned `torch`.
   - Kept separate from the experiment cells.
3. **Load config and seed.** Load the YAML, apply `OVERRIDES`, print the resolved config, and seed `random`, `numpy` and `torch`. The seeds affect only the run's environment. Sampling uses the existing per-request seeds.
4. **Environment check.**
   - Show the GPU name, memory, compute capability, CUDA, torch, transformers and bitsandbytes versions.
   - Raise on an unsupported device, precision or quantization combination.
5. **Load and validate data.** `load_selected` checks the split and the split policy. Show counts per split, language and developer.
6. **Build the schedule.** Show the number of examples, the distribution of context lengths and the distribution of available follow-up.
7. **Create or verify the run folder.** For a new run, generate the run ID and write `run_config.yaml`, `run_metadata.json`, `schedule.jsonl` and `sessions.jsonl`. For a resume, check the fingerprint and the saved schedule. Then take `LOCK` and start a session.
8. **Remaining work.** Read the observations, report any truncated tails, compute the remaining work, and show counts: completed, failed, skipped, remaining.
9. **Load and warm up the model.** Record load and warm-up times and memory in `workers/`.
10. **Preview one rendered prompt.** A visual sanity check of the prompt format and of the visible context, which must not include the target. The template is committed with outputs cleared.
11. **Generate.**
    - **One device.** The loop is written out in the cell.
      - `for batch in tqdm(batches)`: call `process_batch(...)`, which renders, generates and builds one record per request. Append the records to the current chunk file. Refresh `LOCK`. Collect the failed items.
      - Then the retry pass: one item at a time, up to `max_attempts`.
      - The progress bar shows completed, failed and skipped counts and examples per second. A line goes to `logs/progress.log` every `progress_interval_s`.
    - **Several devices.** Start one process per device. Each runs the same loop over a round-robin shard of the remaining work. The main process polls the observation files and updates the same progress bar.
12. **Summary.** Show final counts, failures by exception type, throughput (examples per second over the generation time, with the time interval stated), peak GPU memory, and the sessions table. Release `LOCK` and flush Drive.

### 6.6 Scoring notebook (`evaluation/notebooks/scoring_v1.ipynb`)

The notebook scores **one run per execution**. **[Call]** To score another run, change `RUN_ID` and run it again. Scoring takes seconds to minutes. Section 10 lists running it in bulk as a later addition. It runs on Colab, reading Drive directly, or locally after the run folder is downloaded.

#### 6.6.1 Config

The scoring YAML describes the scoring method only, so one file applies to many runs. Its fields:

- `predictions`: `model` or `no_change`.
- `parser`: `fenced_v1`.
- `candidate_policy`: `first`.
- `allow_incomplete_run`: default `false`.
- `metrics`: a list of entries `{name, key, params}`.
  - `key` names a registry metric. `name` defaults to `key`.
  - Separate names allow one metric with several parameter sets, for example `stable_f1_k2` and `stable_f1_k3`. Exact match at several horizons works the same way.
  - Unknown keys or parameters raise an error (existing `resolve_params`).

The notebook settings cell holds `RUN_ID`, `SCORING_CONFIG_PATH`, `OVERRIDES`, `DRIVE_ROOT` (or a local root) and `DATASET_ROOT`.

#### 6.6.2 Cells

1. **Settings.**
2. **Platform setup (Colab, optional).**
3. **Load the scoring config.** Compute `scoring_id` and refuse to continue if `scored/<run_id>/<scoring_id>/` already exists. Show the resolved metric list with each metric's version and parameters.
4. **Load the run.** Read the run config, metadata and schedule.
   - If work remains and `allow_incomplete_run` is false, raise.
   - If it is true, continue and record the number of missing examples. They count against coverage.
5. **Load references.** Check the dataset's sha256 against the run's.
6. **Resolve attempts.** Give each scheduled key one status (existing `resolve_items`) and show the counts by status.
7. **Parse outputs.** `fenced_v1` gives each example a prediction, or None with a parse status. Show the parse-status counts. For `no_change`, the prediction is the current state.
8. **Build metric inputs.** One `MetricInput` per scheduled example (candidate 0): current state, prediction or None, and future states from the dataset.
9. **Compute evidence per metric.** A visible loop over the metric entries calls `evidence_table` once per metric. Show a status table (ok, censored, unavailable) per metric.
10. **Sanity values.** The pooled value of each metric's primary output, without intervals. Labelled as a check, not a result.
11. **Write the scored folder:**
    - `examples.parquet` (code-free). One row per scheduled example: identity keys, generation status, attempts, failure reason, stop reason, token counts, context used, dropped diffs, batch and session IDs, latency, parse status, validity, `n_ref_blocks` and `work_needed` for breakdowns.
    - `evidence/<metric_name>.parquet` (code-free). The registry's evidence table plus `run_id` and `scoring_id`.
    - `texts.parquet` (code-bearing). `example_id`, `prompt_text`, `raw_output`, `predicted`.
    - `scoring_config.yaml`.
    - `scoring_metadata.json`, which holds:
      - `scoring_id`, the notebook version, the git commit and environment;
      - parser, diff and match versions, and each metric entry's key, version and resolved parameters;
      - the dataset sha256 and a hash of the schedule's `example_id` list;
      - counts by status;
      - a **copy of the run's descriptive fields**: model ID and revision, precision, quantization, prompt, context cap, decoding, generation seed, `condition_id`, `operator`, the run's creation time and git commit. Analysis can then build its index without the run folder.

    `assert_code_free` runs on every code-free table before writing. All tables are computed before the folder is created, so a failure never leaves a half-written folder.

The no-change baseline is a separate scoring of any run, with `configs/scoring/no_change.yaml`. Its outputs go in `scored/<run_id>/<no_change scoring_id>/` and its `condition_id` is `no_change`.

### 6.7 Analysis notebook (`evaluation/notebooks/analysis_v1.ipynb`)

Analysis runs on CPU, locally or on Colab, from downloaded scored folders. It never reads `texts.parquet` or the dataset, so its outputs and its executed copy contain no code by construction. Each part starts with a markdown cell that says, in plain language, what is computed and what it does not show. Formulas appear in markdown and in code comments, and point to `evaluation/methods/`.

#### 6.7.1 Settings (the only place settings live)

```python
# ---- Settings: everything this analysis depends on ----
ANALYSIS_ID = "20261220_model_ranking"
ANALYSIS_DIR = REPO / "evaluation" / "analyses" / ANALYSIS_ID   # must not exist yet, unless it holds only this notebook copy
SCORED_ROOT = Path("<local folder of downloaded scored/ outputs>")
SELECT = {"scoring_version": "scoring_v1"}  # equality filters on the index table (part 1), or
SELECT_IDS = None                           #   an explicit list of (run_id, scoring_id)
LABELS = {}                                 # optional short label per run_id, for tables and plots
BASELINE = True                             # include the no-change baseline if selected
CONVENTIONAL = ["exact_match", "edit_f1"]   # metric names, as configured in scoring
NOVEL = ["stable_f1", "future_at_w", "durability", "rollback_at_h"]
PAIRS = "all"                               # every pair of selected conditions, or [(label_a, label_b), ...]
CLUSTER_UNIT = "developer_id"
N_REPLICATES = 2000
BOOTSTRAP_SEED = 20261220
CONFIDENCE = 0.95
ALPHA = 0.05                                # family-wise, Holm-adjusted (part 6)
TARGET_POWER = 0.80
SESOI = {}                                  # optional smallest effect of interest per metric, e.g. {"edit_f1": 0.02}
MAX_UNDEFINED_REPLICATE_SHARE = 0.01
BREAKDOWNS = ["language", "context_length", "work_bin"]
WORK_BINS = [0, 1, 3, 10, float("inf")]
```

The block shows values for real use. The committed template's defaults point at the CI fixture instead (section 8). The metric lists above are only defaults. **[Call]** They follow the `metric-assessment` scorecard's shortlist, and the researcher changes them per analysis.

#### 6.7.2 Part 1: gather

- Scan `SCORED_ROOT` for `scoring_metadata.json`.
- Build an index table with one row per scored folder: `run_id`, `scoring_id`, scoring version, `condition_id`, model, revision, precision, quantization, prompt, context cap, decoding, seed, operator, dataset sha, schedule hash, metric names and versions, number scheduled, coverage.
- Display it.

#### 6.7.3 Part 2: select

Apply `SELECT` or `SELECT_IDS` and display the selected rows. Every condition label must be unique. Labels default to `run_id`, or come from `LABELS`.

#### 6.7.4 Part 3: comparability checks (fail fast)

For paired analysis the selected conditions must have:

- the same dataset sha;
- the same `example_id` set (schedule hash);
- the same parser, diff and match versions;
- for each metric name used, the same registry key, version and parameters.

Show a table of the fields that differ between conditions, such as model, quantization, prompt or seed, so the reader sees what is being compared. Any mismatch in the required fields raises an error that names it.

#### 6.7.5 Part 4: descriptive analysis (no statistical inference)

These outputs are labelled descriptive, with no intervals or tests:

- coverage and generation status per condition (scheduled, completed, failed, skipped, missing, valid);
- per metric and condition: evidence status counts (ok, censored, unavailable), which show each metric's eligible population;
- pooled values per condition × metric (primary output and the others), with numerator, denominator and number eligible;
- each conventional metric pooled again on each novel metric's support (the examples with an `ok` row of the novel metric), with `n_support`, so both values of a condition describe the same examples (`pooled_common_support.csv`; an unavailable value stays NaN with its reason, never 0);
- distributions of example-level values (histograms) for metrics with example-level values;
- breakdowns by `BREAKDOWNS` (pooled within cells, no intervals, because cells are not clusters);
- generation performance: latency per batch, tokens, peak memory, with the batch-measurement caveat;
- the descriptive ranking table: the rank of each condition under each metric by point estimate, with Kendall's τ between metric rankings, labelled descriptive.

#### 6.7.6 Part 5: uncertainty per condition

- Draw one weight matrix over the `CLUSTER_UNIT` labels of the shared schedule (`N_REPLICATES`, `BOOTSTRAP_SEED`), and reuse it for every metric, condition and pair. Replicates of different metrics and pairs are then jointly distributed, which part 7 needs.
- Report a percentile interval per condition × metric, with the share of undefined replicates. Above `MAX_UNDEFINED_REPLICATE_SHARE`, the interval is unavailable, with a reason.

#### 6.7.7 Part 6: paired tests

For each pair (A, B) in `PAIRS` and each metric m in `CONVENTIONAL + NOVEL` (methods: `paired_tests.md`):

- **Paired population** `I_m(A,B)`.
  - For a metric whose registry population is `scheduled`: all shared `example_id`s.
  - For `valid`: the examples valid in both arms.
  - Each arm's pooled value uses its own evidence rows restricted to `I_m`. Rows that are unavailable because of that arm's own prediction stay arm-specific, as the metric's definition intends.
  - Report the size of `I_m` and every exclusion count.
- **Oriented difference** `Δ_m = s_m · (m_A − m_B)`, where `s_m = +1` if higher is better and `−1` if lower is better. A positive value means A is better. Metrics with direction "descriptive" are not tested.
- **Interval and p-value.** A percentile interval from the shared replicates (existing `paired_estimate`), and the two-sided bootstrap p-value `p = 2·min(P(Δ* ≤ 0), P(Δ* ≥ 0))` (existing `bootstrap_p`).
- **Multiplicity.** Holm adjustment over the family of every (pair, metric) test in this analysis (existing `holm`). A difference is **resolved** when its adjusted p-value is below `ALPHA`.

Output `paired_differences.csv`: pair, metric, `n_common`, exclusions, `Δ`, interval, p, adjusted p, resolved, undefined share.

#### 6.7.8 Part 7: ranking flips

For each pair (A, B), each conventional metric c and each novel metric n (methods: `ranking_flips.md`):

- **Point flip:** `sign(Δ_c) ≠ sign(Δ_n)`.
- **Class** (from the Holm-resolved status of each difference):

  | Class | Meaning |
  |---|---|
  | confirmed flip | both resolved, opposite signs |
  | agreement | both resolved, same sign |
  | resolved under c only | only the conventional difference is resolved |
  | resolved under n only | only the novel difference is resolved |
  | neither resolved | any flip is within noise |

- **Flip support:** the share of bootstrap replicates in which `Δ*_c` and `Δ*_n` have opposite signs (both defined).
- **Common-support control.** A novel metric is often defined on a smaller population: for example, stable F1 needs at least k future states. A flip can then come from the change of population rather than from the change of metric.
  - Let `E_n` be the examples whose available follow-up meets n's censoring threshold. Censoring depends only on the observed trajectory, so `E_n` is the same in both arms.
  - Recompute `Δ_c` on `I_c ∩ E_n`.
  - If `Δ_c` restricted this way already has n's sign, the flip is labelled **population-driven**.
  - **[Call]** Each metric's threshold, for example `k` for stable F1 or `W + k − 1` for Future@W, is declared in one explicit table in the analysis helper and read from the metric's evidence function. A unit test checks, on the CI fixture, that the table agrees with the `censored` statuses in the metric's evidence.
  - The control does not cover restrictions that depend on the prediction, for example durability needing predicted blocks. Those cannot be applied the same way to both arms. `ranking_flips.md` states this limit.

Output `ranking_flips.csv`. The notebook's markdown states the limit plainly: a "confirmed flip" needs two resolved differences, so it has low power. Many flips will be "neither resolved", which is a statement about sample size, not evidence that rankings agree.

#### 6.7.9 Part 8: power and minimum detectable effect

For each pair × metric (methods: `power_and_mde.md`):

- `SE` is the standard deviation of the defined `Δ*` replicates.
- `MDE = (z_{1−α/2} + z_{power}) · SE` (existing `mde`), at the nominal `ALPHA` and at the Bonferroni bound `ALPHA / |family|`, which is the strictest Holm step.
- Power at `SESOI[m]` (existing `power_normal`), when a smallest effect of interest is given.
- **Projection.** `SE(n') ≈ SE(n) · √(n / n')` for n' developer clusters, shown as an MDE-by-n' table. It assumes the same distribution of cluster sizes.
- **Design effect.** The cluster-bootstrap variance over the example-bootstrap variance, as a descriptive measure of how much correlation within developers reduces the effective sample size.

Observed ("post-hoc") power at the observed effect is not reported. It is a function of the p-value and adds nothing. The methods file explains why.

#### 6.7.10 Part 9: save

`ANALYSIS_DIR` must not exist yet, or may hold only the notebook copy itself. It gets:

- `settings.json`: every value of the settings cell.
- `selection.csv`: the selected index rows.
- `metadata.json`: git commit, environment, library versions, and the `scoring_metadata` of each selected folder.
- `tables/`: `coverage.csv`, `population_counts.csv`, `pooled_scores.csv`, `breakdown_<by>.csv`, `performance.csv`, `rankings.csv`, `condition_intervals.csv`, `paired_differences.csv`, `ranking_flips.csv`, `power_mde.csv`.
- `figures/*.png`.
- `findings.md`, written by the researcher afterwards, with observations kept separate from interpretation (the `eda/README.md` format).

The executed notebook is saved in the same folder as `analysis.ipynb`. A copy of `analysis_v1.ipynb` is placed there first and run in place.

### 6.8 Methods files (`evaluation/methods/`)

Each file uses plain language and keeps the technical terms. Each gives the formulas, the assumptions, a short worked example with made-up numbers, and what the result does not show.

- **`paired_tests.md`:**
  - why pairing reduces variance;
  - the cluster bootstrap for ratio-of-sums metrics (pooled values recomputed from summed counts in every replicate);
  - the paired population rule and why prediction-dependent eligibility stays arm-specific;
  - the bootstrap p-value;
  - Holm's procedure and the family definition;
  - undefined replicates.
- **`ranking_flips.md`:**
  - what a ranking flip is for one pair;
  - the five classes and the flip support;
  - the common-support control and the population-driven label;
  - why rank correlation over a few conditions is descriptive only;
  - what a flip does and does not say about which metric is "right".
- **`power_and_mde.md`:**
  - type I error (α) and type II error (β), power and multiplicity;
  - MDE and its formula;
  - the design effect and the effective sample size of developer clusters;
  - projecting the MDE to more developers;
  - why observed post-hoc power is not reported;
  - choosing a smallest effect of interest;
  - test-population uncertainty versus seed variation (see 7.6).

### 6.9 Helpers in `src/` (what changes)

New or changed. Each is a small function that one notebook cell calls:

- `nep_eval/inference/`:
  - session ID and file naming;
  - `LOCK` read, write and refresh;
  - chunked appends;
  - `process_batch` (extracted from today's `run_worker.run_batch`);
  - a worker entry point that runs the same loop;
  - a progress poller for several devices;
  - environment and device checks (bfloat16 support, quantization on CPU).
- `nep_eval/generators/hf_causal.py`: quantization through `BitsAndBytesConfig`, placement with `device_map`, and recording the quantization config.
- `nep_eval/config.py`:
  - the `quantization` field;
  - runtime fields;
  - removing `run_id` and `output_root` from the inference YAML;
  - the scoring config with a metric list;
  - `apply_overrides`.
- `nep_eval/scoring/`: computing the scoring ID, building `MetricInput`s from a resolved schedule, writing the scored folder, `assert_code_free`.
- `nep_eval/analysis/`:
  - scanning scored folders into an index table;
  - comparability checks;
  - paired populations from evidence tables;
  - flip classification and the common-support control;
  - the MDE and projection table.

  The bootstrap, paired-estimate, p-value, Holm, MDE, power and design-effect functions are **imported from `nep_assess.stats`, not copied**. **[Call]** Moving them into a shared package is a possible later cleanup (section 10).

Removed (only if nothing else imports them; **[Builder]** check with grep):

- `inference/main.py` (`run_inference`);
- `scoring/main.py` (`run_scoring`);
- the fixed-column scoring (`scoring/rows.py` scores, `scoring/columns.py`);
- `dev`'s analysis modules tied to those columns (`analysis/specs.py`, `scores.py`, `comparisons.py`, `tables.py`).

`nep_eval/analysis/bootstrap.py` stays: `nep_assess` tests compare against it.

`pyproject.toml`:

- widen `requires-python` to include Colab's Python;
- add the `quant` extra (`bitsandbytes`);
- add `nbclient` and `ipykernel` to the `test` extra.

### 6.10 Determinism and seeds

- **Generation:** per-request seeds, as today.
- **Notebook entry:** seeds `random`, `numpy` and `torch`.
- **Analysis:** `BOOTSTRAP_SEED` in the settings.
- **Batching:** batched float16 and quantized generation is not bit-for-bit reproducible across batch sizes or hardware. Batch size and hardware are recorded per session, and no exact reproducibility is claimed.

---

## 7. Further considerations

1. **Population confounds in flips.** The common-support control (6.7.8) is the main safeguard. Without it, a flip could be a statement about trajectories with long follow-up rather than about the metric.
2. **Quantization confounds.** Part 3 shows quantization per condition. Pairs that differ in quantization *and* model measure both effects at once.
3. **Context-cap conditions** share anchors but give early anchors identical prompts. `dev` already notes this dilution ("up-to" comparisons). The note is carried into the paired-differences markdown.
4. **Percentile intervals at about 114 developers may under-cover** (metric-assessment P9 suggests BCa or studentized intervals). This is accepted for v1 and stated in `paired_tests.md`.
5. **Valid-population metrics are inflated by informative missingness** (metric-assessment P5). Coverage is therefore always shown next to them, in part 4 and in `pooled_scores.csv`.
6. **Seeds.** Runs that differ only in seed are separate conditions. A paired test between two seeds of one config estimates the run-to-run noise floor. That is useful context for how large a difference between models must be, but it is a different question from test-population uncertainty. Combining seeds into one condition is out of scope.

---

## 8. Testing

- **Unit tests for every new helper:**
  - session naming;
  - `LOCK` behaviour (fresh, stale, own session);
  - chunk rotation;
  - the scoring ID (stable for the same config, different when any version changes);
  - building metric inputs;
  - `assert_code_free`;
  - the index scan;
  - comparability checks;
  - paired populations, including exclusions and prediction-dependent unavailability;
  - flip classification on hand-made replicate arrays;
  - the common-support control;
  - MDE projection.
- **End-to-end test** (`tests/integration/`): execute `inference.ipynb`, `scoring_v1.ipynb` (model and no-change) and `analysis_v1.ipynb` headless on the CI fixture with the dummy model (nbclient).
  - **[Call]** As in today's notebooks, the committed templates' default settings point at the CI fixture.
  - The defaults use fixed IDs (`RUN_ID = "ci_cap3"`) and write only under the gitignored `outputs/ci/`, including `ANALYSIS_DIR`.
  - Each setting is commented with what to change for real use.
  - The test deletes `outputs/ci/` before it runs.
  - Compare per-example and pooled values with `tests/fixtures/expected_scores.yaml`, which was derived by hand.
  - **[Builder]** If the registry's metrics 1–5 on `feat/evaluation` do not reproduce those hand-derived values, stop and report. Do not re-derive the expected values from the code.
- **Resume and interruption:** the existing truncated-tail and remaining-work tests are kept and updated to session and chunk naming.
- **Equivalence test:** two CPU workers (`devices: ["cpu", "cpu"]`) produce the same set of records, up to timing fields, as the single-device notebook loop.
- **Manual acceptance on Colab** (recorded in the README): run `inference.ipynb` on a T4 with a small real model (float16 and 4-bit) on a small slice of data. Interrupt it mid-run, resume, and confirm on Drive that no completed work was regenerated. Then score the run and analyse it locally.
- **Guard test:** the committed `cases.ipynb` and the notebook templates have no outputs.

---

## 9. Calls made while writing (check these)

1. Branch from `feat/evaluation` (4.2).
2. Retire the old top-level notebooks, configs, `run_inference` and `run_scoring`, which stay in git history (6.1).
3. `run_id` and `output_root` move out of the inference YAML. Run IDs are generated when `RUN_ID = None`; a given `RUN_ID` resumes or creates that run (6.2, 6.5.1).
4. Sessions with random IDs replace numbered segments. A soft `LOCK` with heartbeat. Chunked observation files (6.2).
5. The scoring notebook handles one run per execution (6.6).
6. Metric entries are `{name, key, params}`, so one metric can be scored with several parameter sets (6.6.1).
7. Reference code states are not copied into scored folders. They come from the dataset (6.4).
8. Default metric lists and settings in the analysis settings cell (6.7.1), and the Holm family is every (pair, metric) test in one analysis (6.7.7).
9. Statistics helpers are imported from `nep_assess.stats`, not moved (6.9).
10. Colab-only platform setup, with Kaggle out of scope (2).
11. Tests run on the primary output of each metric only (6.7.7).
12. The common-support control uses each metric's censoring threshold, declared in one explicit table that is tested against the evidence statuses (6.7.8).
13. Notebook templates default to the CI fixture with fixed IDs and write only under the gitignored `outputs/ci/` (8).

## 10. Left out on purpose, and possible later work

- **The interactive report.** The output contract in 6.4 is its input.
- Scoring several runs in one execution, for example by running the scoring notebook headless per run.
- Moving `nep_assess.stats` into a shared statistics package.
- BCa or studentized intervals, equivalence tests and seed aggregation.
- A vLLM backend, multi-GPU sharding and Kaggle setup.
- Temporal metrics need their retention rule (`retention_v1` on `feat/evaluation`) to be accepted before their results are interpreted. The pipeline can score them now, but `metric-assessment` P8 asks for a hand-labelled check on DECODE first.

## 11. Left to the builder

- The exact markdown wording and the display formatting of each cell, within the cell plans above.
- File names inside `tables/` and `figures/` beyond those listed.
- How `SELECT` filters are applied (equality on index columns is enough).
- Default values of `chunk_records` and `lock_timeout_min`, if testing on Colab suggests better ones.
- How the Colab setup cell receives a GitHub token if the repo is private (Colab Secrets is the expected way).
- How a notebook finds the repo root (`REPO`) when it runs as a copy inside `evaluation/analyses/<id>/`. Walking up to `pyproject.toml` is enough.
- Selecting two no-change baselines in one analysis fails on the unique-label rule (6.7.3). Selecting one is enough, because the baseline depends only on the schedule.
- How an unavailable paired interval is shown. It counts as "not resolved", with its reason.

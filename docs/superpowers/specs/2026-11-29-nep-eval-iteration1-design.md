# NEP evaluation harness — iteration 1 design

Date: 2026-11-29
Status: draft for approval
Companion documents: `docs/project-context.md` (research requirements, the authority on metric definitions) and `CLAUDE.md` (development rules).

Labels used below:
- **[Decided]**: settled by the research owner in the design conversation.
- **[Builder call]**: my call, open to override. The builder should keep it unless there is a concrete reason not to.
- **[Left to builder]**: an implementation detail with no research consequence.

---

## 1. Intent

The eventual goal is to evaluate a pre-trained model end-to-end on about 2k+ cleaned trajectories of varying length. The evaluation covers all ten metrics in `project-context.md`, with rigorous statistical inference. Training is out of scope for this repository. **[Decided]**

Iteration 1 builds the full pipeline (inference with resume, scoring, analysis) with metrics 1–5. It is done when an end-to-end integration suite passes locally on CPU and in GitHub Actions. The suite uses a deterministic dummy model and simulated trajectories, with independently hand-computed expected scores. **[Decided]**

Iteration 2 defines the retention policy $\rho$ and enables the temporal metrics: metric 6 first, then 7–10. It is out of scope here, but the iteration 1 structure must not block it (see §12).

## 2. Goals, non-goals, anti-goals

**Goals**
- Cleaned trajectories can go through inference, scoring and analysis, each a separate stage, run from a fresh kernel in Colab, Kaggle or locally.
- Raw generations are never lost on runtime failure. Resume regenerates only work that has not been completed.
- Metrics 1–5 are implemented exactly as defined in `project-context.md` plus the refinements in §8, with eligibility, coverage and unavailable statuses.
- Developer-clustered bootstrap confidence intervals for pooled metrics, and paired comparisons between conditions.
- A CI suite that checks metric definitions against hand-computed values, not against the implementation.

**Non-goals (iteration 1)**
- Metrics 6–10 and the retention policy $\rho$.
- API and diffusion model backends. The generator interface must allow them, but none is implemented.
- Model parallelism. Data parallelism (one model copy per GPU) is in scope.
- Multi-file states, cursor-aware tasks and patch outputs. The data format reserves room for them.
- Training, fine-tuning and data cleaning. Data-engineering folders are created empty.
- Clustering by two crossed groups (developer × repository), and statistical tests beyond the paired bootstrap.

**Anti-goals (failures even if the code "works")**
- A score that silently hides failures, for example a quality metric reported without its coverage and eligible population.
- Alignment of outputs to examples inferred from arrival order or file position.
- Silent substitution: another device, precision, decoding setting or model, copying the input, or a retried generation chosen because it parsed.
- Target or future information reaching the prompt.
- Re-running post-processing or analysis that modifies raw observations.
- Tests that recompute expected values with the code under test.

## 3. Constraints

- CPU is the default. A single GPU or several GPUs are used only when explicitly chosen. An unsupported combination, such as fp16 on CPU, raises a clear error. **[Decided via project-context]**
- Tests, scoring and analysis must run on CPU without torch or model weights. **[Builder call]**: the dummy generator and all scoring code must not import torch. The Hugging Face backend imports torch and transformers inside its own module only.
- Python 3.11. Configs are YAML, loaded into typed dataclasses. **[Decided]**
- Notebooks hold orchestration only. All reusable logic lives in `src/`.

## 4. Approaches considered

| Approach | Summary | Trade-off | Outcome |
| --- | --- | --- | --- |
| **A. Plain Python package with thin notebooks; one process per GPU** | Small `src/` modules. Each data-parallel worker loads its own model on one GPU, takes a fixed shard of scheduled example IDs, and appends to its own JSONL file. Consolidation joins on IDs. | About 100 lines of hand-written process management, but every step is visible. Works in notebooks. Model parallelism can be added later through a multi-GPU `device_map` inside one worker. | **Chosen** by the research owner. |
| B. Same package with Hugging Face `accelerate` for multi-GPU | Library-managed launch and ranks. | Hides process logic. Poor notebook support on Kaggle and Colab. Its gather pattern encourages collecting results in rank order. | Rejected. |
| C. Existing evaluation framework (e.g. `lm-evaluation-harness`) | Reuse its task and metric system. | Assumes one prompt and one reference per example, with per-example averaging. Conflicts with pooled micro-F1, censoring, trajectory evidence and resume guarantees. | Rejected. |

## 5. Repository layout **[Builder call]**

```
src/nep_eval/
  config.py          # YAML -> dataclasses; save resolved config
  data.py            # trajectory schema, loading, validation, dataset checksum
  anchors.py         # example scheduling and context selection
  prompts.py         # prompt registry
  generators/
    base.py          # Generator protocol and result types
    dummy.py         # deterministic lookup generator (CI)
    hf_causal.py     # Hugging Face causal LM backend
  inference.py       # run/resume orchestration, worker loop, sharding
  store.py           # append-only JSONL observation store, integrity checks
  provenance.py      # git revision, package versions, hardware
  diagnostics.py     # timing, memory, progress log
  parsing.py         # raw output -> predicted state (versioned parsers)
  diffs.py           # line diff, block extraction, d(a,b)
  matching.py        # q = L*C*O, exact LCS, one-to-one assignment M(P,R)
  metrics/
    exact_match.py   # metric 1
    jaccard.py       # metric 2
    edit_f1.py       # metric 3
    intervention.py  # metric 4
    work.py          # metric 5
  scoring.py         # post-processing pipeline producing evidence tables
  analysis.py        # pooled aggregation, cluster bootstrap, paired comparisons, breakdowns
  inspect.py         # case inspection helpers (diff display)
configs/
  inference/  scoring/  analysis/   # one YAML per run; ci/ variants for the fixture
notebooks/
  01_inference.ipynb  02_scoring.ipynb  03_analysis.ipynb
scripts/             # empty for now (see §13)
tests/
  unit/  integration/
  fixtures/          # trajectories, dummy outputs, expected scores, derivation notes
data_engineering/
  scripts/.gitkeep  notebooks/.gitkeep  configs/.gitkeep
.github/workflows/ci.yml
pyproject.toml
```

Data-engineering reusable code will later live in its own package under `src/`. For now only empty folders exist. **[Decided: empty folders; placement is a builder call]**

## 6. Data contract

### 6.1 File format **[Builder call, endorsed in conversation]**

The input is **JSON Lines, one trajectory per line**. JSONL handles nested, changing metadata without schema migrations, can be grepped and diffed during audits, and is fine at 2k trajectories.

```json
{"trajectory_id": "t001",
 "developer_id": "d07",
 "work_id": "w03",
 "split": "test",
 "language": "python",
 "metadata": {},
 "steps": [
   {"step_index": 0,
    "files": [{"file_id": "w03/analysis.py", "content": "...", "cursor": null}],
    "metadata": {}}
 ]}
```

- `trajectory_id`: string, unique across the dataset.
- `developer_id`: string or null. Many trajectories can share a developer. **[Decided]**
- `work_id`: string or null. It groups related trajectories and, later, related files.
- `split`: one of `train`, `validation`, `test`. Evaluation configs pick which split to use.
- `steps`: ordered, with `step_index` running 0..n−1 contiguously, and n ≥ 2.
- `files`: a list, so multi-file states fit later. **In iteration 1, validation asserts exactly one file per step and the same `file_id` at every step of a trajectory.**
- `cursor` and the `metadata` fields are carried through but not used.

A small dataset manifest (YAML) sits next to the JSONL. It records `dataset_name`, `dataset_version` and the declared `normalization` (for example line-ending policy) as free text. The loader computes and records the SHA-256 of the JSONL file. **[Builder call]**

### 6.2 Validation (fail fast)

All of the following raise immediately:
- duplicate `trajectory_id`
- missing required fields
- non-contiguous or unordered `step_index`
- fewer than 2 steps
- a file count ≠ 1, or an inconsistent `file_id`
- non-string `content`
- an unknown `split` value

Split policy is set in config as `split_policy: developer_disjoint | none`. With `developer_disjoint`, a `developer_id` that appears in more than one split raises an error. **[Builder call]**: training is out of scope here, but the check guards against evaluating on a split that overlaps the model's training developers. Its value is recorded either way.

Code text is used exactly as stored. No metric-specific normalization is applied. **[Decided]**

## 7. Inference stage

### 7.1 Examples and context **[Decided]**

- One **example** per anchor: for a trajectory with n states, anchors are a = 0..n−2, so every state that has an observed next state is an anchor. `example_id = f"{trajectory_id}:{a}"`.
- The prediction horizon is always 1: the target is state a+1.
- With context cap c, the visible states are max(0, a−c+1)..a. **Context length counts the current state.** For n = 10 and c = 5 the lengths are 1, 2, 3, 4, 5, 5, 5, 5, 5.
- Each scheduled example records:
  - `example_id`, `trajectory_id`, `developer_id`, `anchor_index`
  - `requested_context_cap` and `context_length` (states made available)
  - `context_length_used` (after token-budget truncation, §7.3)
  - `horizon = 1`
  - `available_follow_up` F = n−1−a
- The anchor set depends only on the trajectory and the split, never on the context cap. Arms with different caps therefore share example IDs.
- Only steps ≤ a are passed to prompt rendering. The function that builds the prompt input receives a slice of the trajectory that ends at the anchor. Future steps are never passed to it, so leakage is impossible by construction.

### 7.2 Run identity, schedule and output layout **[Builder call]**

One **run** is one model checkpoint × one condition (prompt version, context cap, generation settings, candidate count). The config carries a human-chosen `run_id` and `condition_id`.

```
<output_root>/runs/<run_id>/
  run_config.yaml        # resolved config, written once at creation
  fingerprint.json       # hash of everything that determines model outputs (see 7.6)
  schedule.jsonl         # the fixed list of scheduled (example_id, candidate_index) with metadata from 7.1
  segments.jsonl         # one line per execution segment (start, resume) with hardware/software provenance
  observations/seg<S>-w<W>.jsonl   # append-only, one file per segment x worker
  logs/progress.log
```

`output_root` is a config path. On Colab you point it at a mounted Google Drive folder; on Kaggle, at a persistent output path. Platform setup cells (mounting, installs) are separate from the experiment cells. **[Decided: progress per anchor, save each output on completion]**

### 7.3 Prompts **[Decided: simple registry; first template is current file + recent diffs]**

- `prompts.py` holds a registry mapping `name -> (version, format, render_function)`. `format` is `completion` or `chat`.
- **The prompt is always chosen explicitly** in the inference config (`prompt: <name>`, required, no default), and the parser is chosen explicitly in the scoring config. A model fine-tuned elsewhere on its own format is supported by registering its template, and if needed its parser, under a new name. **[Decided]** The first target model is a base causal LM, so `basic_diffs_v1` is the only template in iteration 1. **[Decided]**
- First template, `basic_diffs_v1`, a completion-format prompt with minimal instruction:
  1. A one-line instruction: predict the next version of the file.
  2. Recent history as unified diffs between consecutive visible states, oldest first. There are `context_length_used − 1` diffs; zero diffs when only the current state is visible.
  3. The current file in full.
  4. A header for the next version, ending with the opening fence plus one framing newline, so the model continues by writing the next full file. The fence makes parsing robust for base models.
- **Framing convention (`frame_v1`) [Decided].**
  - Every file shown in the prompt, and the expected output, is framed as `opening_fence + "\n" + file_text + "\n" + closing_fence`. The two framing newlines belong to the frame, not the file, so any newline that belongs to the file is kept. Empty files, a missing final newline, and several trailing newlines are therefore all representable.
  - Fence length = `max(3, longest backtick run in the visible context + 1)`. The visible context is the current file plus the shown diffs. Markdown fences need at least three characters.
  - The prompt's instruction line states the convention, in one or two plain sentences.
  - The length rule protects known context content only. Newly generated text can still collide with the delimiter. This is a known limitation, not worked around.
- **Token budget [Builder call].** `max_input_tokens` is set in config. If the rendered prompt exceeds it, the oldest diffs are dropped one at a time until it fits, and `context_length_used` and the number of dropped diffs are recorded. If the current file alone does not fit, the example gets a recorded `skipped` status with reason `context_overflow`. It stays in the schedule and counts against coverage.
- For `chat` format, the Hugging Face backend applies the tokenizer's chat template and records its identity (template hash). Iteration 1 needs only the completion template.

### 7.4 Generators **[Decided: protocol + dummy + HF causal; API/diffusion later]**

`Generator` protocol (in `generators/base.py`):
- `generate(requests: list[GenerationRequest]) -> list[GenerationResult]`
- Each result is tied to its request's `example_id` and `candidate_index`, never to its position. The caller asserts that the returned IDs equal the requested IDs.
- `GenerationResult` holds:
  - `raw_output` (decoded new tokens only)
  - `prompt_text`, `prompt_token_count`
  - `generated_token_ids`, `generated_token_count`
  - `stop_reason` (`eos`, `stop_string`, `max_new_tokens`) and `hit_max_new_tokens`

**Dummy generator (CI).**
- A lookup table from `(example_id, candidate_index)` to a predefined raw output, loaded from a fixture file. The same input always returns the same output.
- It can be configured to raise a named, expected exception for listed IDs, to exercise failure handling.
- Token counts are character counts, labelled with tokenizer identity `dummy-char`.
- It must not import torch.

**Hugging Face causal backend.**
- `AutoModelForCausalLM` and `AutoTokenizer` at a **required** pinned `revision` (commit hash). The resolved commit is recorded.
- Left padding with an explicit attention mask. If the tokenizer has no pad token, it is set to EOS, explicitly and recorded.
- `max_new_tokens` and stop strings (the closing fence) are set in config. Only newly generated tokens are decoded into `raw_output`; the prompt is kept separately.
- Precision is `float32`, `float16` or `bfloat16`, applied exactly or an error is raised.
- One model load per worker, reused for the whole run.

**Decoding [Decided: greedy default, open to top-k and others].**
- `decoding.strategy` is `greedy` or `sample`, with `temperature`, `top_k` and `top_p` for `sample`.
- **[Builder call]** For `sample`, iteration 1 requires `batch_size: 1`, and each call is seeded from `hash(base_seed, example_id, candidate_index, attempt_index)`. Output then does not depend on batching, skipped work or resume order. Batched sampling with per-example seeds is deferred.
- Greedy batched output may differ numerically from unbatched output. The batch size is recorded and no equivalence is claimed.

**Candidates.** `num_candidates` defaults to 1. Scoring selects candidates with a recorded policy; only `first` (candidate 0) exists in iteration 1. Reference-based selection is never used. **[Builder call]**

### 7.5 Workers, saving, failures **[Decided: data parallel first]**

- Device config: `cpu`, `cuda:<i>`, or a list of GPU indices. A list means one worker process per GPU, started with `multiprocessing` using the `spawn` method. The worker function lives in `src/` so notebooks can launch it.
- Sharding: the remaining scheduled work is split deterministically (round-robin over `schedule.jsonl` order) into one shard per worker. **A serial run is the same code with one worker in the parent process.**
- After each batch, a worker appends one JSON line per request to its own observation file, then flushes and calls `fsync`. Saving never waits for other workers.
- Observation record fields:
  - identity: `run_id`, `condition_id`, `segment_id`, `worker_id`, `batch_id`, `example_id`, `candidate_index`, `attempt_index`
  - `status`: `completed` or `failed`
  - for completed: all `GenerationResult` fields
  - for failed: `error = {type, message, stage, traceback}`
  - timing and memory fields from §7.7
- **Expected failures** are an explicit, configured list of exception types (e.g. CUDA out-of-memory). They are recorded as a `failed` attempt for every request in the affected batch, and the worker continues. Failed requests are retried in a later pass, up to `max_attempts` per request **[Builder call: default 2, retry at batch size 1]**. **Any other exception stops the worker and the run**, and is recorded in the segment log first.
- A malformed output is a completed generation. It is never retried.
- **Selected attempt:** the single `completed` attempt per `(example_id, candidate_index)`. Two completed attempts for the same key is an integrity error.

### 7.6 Resume **[Decided: requirements; mechanism is a builder call]**

`fingerprint.json` hashes:
- dataset SHA-256 and split selection
- the schedule
- prompt name and version
- context cap and `max_input_tokens`
- model ID, revision and precision
- tokenizer ID and revision
- decoding settings, `max_new_tokens`, stop settings and `num_candidates`
- the seed policy

Batch size, worker count and device are recorded per segment but are **not** in the fingerprint. They may change on resume.

Resume works as follows:
1. Load the run directory, recompute the fingerprint from the new config and data, and raise on any mismatch.
2. Read all observation files.
   - A final line that fails to parse is reported as an interrupted write and ignored. The file is left untouched; the new segment writes new files.
   - An unparseable line anywhere else, an ID not in the schedule, or two completed records for one key raises.
3. Remaining work = scheduled keys without a completed attempt, minus keys that have used up `max_attempts`.
4. Start a new segment (new `segment_id`, provenance appended to `segments.jsonl`) and run the remaining work.

### 7.7 Diagnostics **[Decided via project-context]**

Per segment:
- model load duration and warm-up duration (one short generation, not scored and not saved as an observation)
- hardware and software provenance

Per batch, stored on each observation of the batch:
- `batch_size`
- `batch_latency_s`, measured with `torch.cuda.synchronize()` before and after on GPU
- end-to-end batch duration including saving, recorded separately
- input and generated token counts, stop reason

GPU peak allocated and reserved memory are measured per batch after `reset_peak_memory_stats` (true peaks for that batch). CPU resident memory is a sampled reading via `psutil`, labelled as sampled.

Progress is written to `logs/progress.log` and to a progress bar: phase, scheduled, completed, failed, skipped, remaining. The log persists in `output_root`. Throughput is computed in analysis, not inference, with its numerator and interval stated.

Provenance, recorded at run creation and per segment (amended 2026-12-10: the git dirty flag was removed):
- git commit
- Python and package versions
- platform
- device, GPU model, count and memory, driver and CUDA versions
- seeds
- the resolved config

## 8. Scoring stage

### 8.1 Pipeline

Inputs are a run directory, the dataset, and a scoring config with `processing_id`, `parser` and its version, the candidate-selection policy, `em_horizons` and `run_no_change_baseline`. The output directory `<output_root>/processed/<processing_id>/` is never inside a run directory. Re-running scoring never modifies raw observations.

Steps:
1. Validate observations (same integrity rules as resume) and join them to `schedule.jsonl` by ID.
2. Resolve each scheduled `(example_id, candidate_index)` to exactly one of: `completed`, `failed` (attempts used up), `skipped` (with reason), or `missing` (never attempted, e.g. an unfinished run). Failure reasons are kept.
3. Apply the candidate-selection policy.
4. Parse with the versioned parser `fenced_v1`, which follows `frame_v1` **[Decided]**:
   - The closing delimiter is the fence requested for that example (its length is recorded at inference). It is recognized only as a **complete line** equal to that fence. The line must be followed by `"\n"` or be the end of the output. A backtick run of a different length, or backticks inside a line, do not close the frame.
   - The predicted state is the text before that closing line, with **exactly one** framing `"\n"` removed from its end. No other whitespace is trimmed or changed.
   - Examples (raw output begins right after the prompt's opening fence + framing newline):
     - `"\n" + fence` → valid **empty** state `""`
     - `"x" + "\n" + fence` → `"x"` (no final newline)
     - `"x\n" + "\n" + fence` → `"x\n"`
     - `"x\n\n" + "\n" + fence` → `"x\n\n"`
   - No framing newline before the closing line (e.g. the output starts with the fence) → **invalid**, reason `missing_framing_newline`.
   - A result equal to the current state → **valid no-change prediction**.
   - No closing line → **invalid**, reason `unterminated` (and `hit_max_new_tokens` shown).
   - **[Builder call]** The generation stop string is `"\n" + fence`. Generation stopped by it counts as end of output for the complete-line check.
   - a failed, skipped or missing generation → **no prediction**, with its own status
5. Join references: the current state x, the immediate target $y_{i,1}$, and future states $y_{i,h}$ for each configured horizon, from the dataset by `trajectory_id` and index.
6. Compute evidence (§8.2–8.3) and write tables.

Outputs:
- `examples.parquet`: one row per scheduled example. It holds identity, schedule metadata, status, validity, raw output, parsed state, and every per-example count and value for metrics 1–5 with a status and reason per metric.
- `blocks.parquet`: one row per edit block, for side ∈ {pred, ref}. It holds op, `s`, `e`, payload, payload length, the matched partner and q.
- `processing_config.yaml` and `provenance.json`.

The no-change baseline ($\hat y_i = x_i$ for every scheduled example, always valid) is scored as its own condition `no_change` from the dataset alone. It needs no inference. **[Builder call]**

Parquet requires `pyarrow` and keeps types for audit tables. **[Builder call]**

### 8.2 Diff and block policy (`diff_v1`) **[Decided]**

- Lines come from `content.splitlines(keepends=True)`, so line endings and a missing final newline stay visible.
- The diff is `difflib.SequenceMatcher(None, a_lines, b_lines, autojunk=False).get_opcodes()`. Each non-`equal` opcode is one block, because difflib separates non-equal opcodes with equal runs. A **block is a contiguous run of changed lines.**
- A block is `(op, s, e, payload)`, where `op ∈ {insert, delete, replace}` and `[s, e)` is a half-open interval of line indices in the **current** file:
  - insertion: `[i1, i1)`, the gap where the lines go
  - deletion or replacement: `[i1, i2)`, the removed lines
- Payload is the inserted text `''.join(b_lines[j1:j2])` for insert and replace, and the removed text `''.join(a_lines[i1:i2])` for delete.
- $d(a,b)=\sum_{\text{non-equal opcodes}} (i_2-i_1)+(j_2-j_1)$. This is not claimed to be a minimal edit distance.
- The block policy is fixed and versioned. Different diff boundaries for the same intended edit can give zero location credit; this is accepted and documented. **[Decided]**

### 8.3 Match credit (`match_v1`) **[Decided]**

$q(p,r)=L\cdot C\cdot O$, where:
- $L=\mathbf 1[s_p=s_r \wedge e_p=e_r]$ (strict, full-span)
- $O=\mathbf 1[\text{op}_p=\text{op}_r]$
- $C(a,b)=\dfrac{2\,\mathrm{LCSlen}(a,b)}{|a|+|b|}$ on exact payload characters, after the dataset's declared normalization only:
  - $C=1$ if both payloads are empty, and $C=0$ if exactly one is empty
  - insertions and replacements use the inserted text; deletions use the removed text, so $C=1$ whenever $L=1$
  - deletions are effectively judged by location and operation; this must be revisited if location matching becomes tolerant
- LCS length comes from `rapidfuzz.distance.LCSseq.similarity`, which is exact. Unit tests cross-check it against a small pure-Python dynamic-programming LCS. `difflib` similarity must not be used for $C$.
- $M(P,R)$ is the maximum-total one-to-one assignment, from `scipy.optimize.linear_sum_assignment(q, maximize=True)`. $M=0$ if either set is empty. Pairs with q = 0 that the solver assigns are not recorded as matches.

### 8.4 Metrics 1–5 **[Decided: definitions in project-context §Evaluation metrics]**

Each metric module exposes two functions:
1. A per-example function returning its counts or values plus a status: `ok`, `not_valid`, `unavailable` (with reason) or `censored` (with reason).
2. A pooled function that recomputes the metric from summed counts, so the bootstrap can call it.

Metrics do not share one output shape.

| # | Per-example evidence | Pooled value | Population |
|---|---|---|---|
| 1 EM_h | `V_i`, `1[ŷ=y_h]` per configured h | mean over $U_h$ with invalid/missing = 0; a valid-only rate is also reported, labelled | $U_h$ = scheduled with $y_{i,h}$ observed. h ≥ 1 needs only lookup, so later horizons are included in iteration 1. Missing $y_{i,h}$ → `censored`. |
| 2 Jaccard | sets of unique non-blank `line.strip()` lines; $J_i$; $J_i=1$ if both empty | mean of $J_i$ (macro, labelled) | valid predictions |
| 3 edit P/R/F1 | $M_i$, $\lvert P_i\rvert$, $\lvert R_i\rvert$ | ratio of sums; F1 unavailable if $\sum\lvert P\rvert+\sum\lvert R\rvert=0$; P or R unavailable if its own denominator is 0 | valid predictions |
| 4 FIR | `1[|P_i|>0]` for $i\in E_0$ | count / $\lvert E_0\rvert$; unavailable if $E_0$ empty; report $\lvert E_0\rvert$ and no-edit prevalence | valid with $\lvert R_i\rvert=0$ |
| 5 WorkReduction | $W_i$, $D_i$ | $1-\sum D/\sum W$ over $E_+$; unavailable if $E_+$ empty | valid with $W_i>0$ |

Every metric reports scheduled, generated, valid, eligible, failed, skipped, missing, unavailable and censored counts, plus prediction coverage (valid / scheduled).

## 9. Analysis stage **[Decided: developer-clustered CIs around pooled metrics]**

Inputs are one or more processed outputs (conditions) and an analysis config. No model weights are loaded and nothing is regenerated.

- **Population checks.** Conditions being compared must share the same set of scheduled `example_id`s; otherwise analysis raises. A paired comparison reports the common eligible population and the exclusions per arm.
- **Pooled metrics** are recomputed from counts, never by averaging per-example ratios, except where a metric is defined as a macro mean (2, and 7 later), which is labelled.
- **Cluster bootstrap.**
  - `cluster_unit` is required in config (`developer_id` or `trajectory_id`). Developer is the declared primary.
  - If any example has a null value for the chosen unit, analysis raises. You must then pick another unit explicitly.
  - Clusters are resampled with replacement for B replicates, using a recorded `bootstrap_seed`. In each replicate, all examples of each drawn cluster are included (with multiplicity), and **pooled metrics are recomputed from summed counts.** Percentile intervals are reported.
  - `aggregation_weighting` is recorded separately; only `pooled_counts` exists in iteration 1. The number of clusters is reported.
  - **[Builder call]** The resampling function accepts explicit resample index arrays, so tests can feed hand-chosen resamples.
  - **Undefined replicates [Decided].**
    - A replicate is undefined for a metric when the pooled metric (or a paired difference) has an empty denominator or no common eligible examples. It is dropped for that metric only.
    - The number and share of dropped replicates are always reported.
    - If the share exceeds `max_undefined_replicate_share` (config, default 0.01), the interval is reported as unavailable with that reason.
    - Otherwise the interval is computed from the defined replicates and labelled with the dropped count.
- **Paired comparisons.** The difference in a pooled metric between two conditions is computed on the common eligible population **within the same bootstrap replicate**, giving a confidence interval for the difference. Additional tests are out of scope (§2).
- **Context-history comparisons [Decided].**
  - *Up-to-k vs up-to-k′:* all shared example IDs.
  - *Exactly k vs exactly k′:* only examples where `context_length_used` equals the cap in both arms.
  - Note: in up-to comparisons, early anchors receive identical prompts in both arms, which dilutes the estimated difference. This is intended and should be noted in reports.
- **Breakdowns** (reporting groups, not clusters) by `context_length_used`, `available_follow_up`, edit size ($W_i$ bins set in config), no-edit targets, and language. Each cell reports its n and coverage.
- **Outputs**:
  - score tables with coverage, eligible n and confidence intervals
  - metric distributions
  - performance tables (latency, throughput with stated numerator and interval, memory)
  - case inspection via `inspect.py` (current / predicted / reference diffs for an `example_id`)
  - exported CSV tables and PNG figures under `<output_root>/analysis/<analysis_id>/`, together with the analysis config and provenance

## 10. Configuration and reproducibility

- There are three config families (inference, scoring, analysis), each a YAML file loaded into a dataclass. Required fields have no defaults. The few defaults that exist are listed in the dataclass and written out in the resolved config saved with each output. Inference provenance is kept separate from scoring and analysis provenance.
- Separate seeds: `generation_seed` (§7.4) and `bootstrap_seed`. No other randomness exists in iteration 1. Dataset splitting is upstream.
- Exact reproducibility across hardware or software is not claimed.

## 11. Tests and CI **[Decided: requirements; fixture design is a builder call]**

**Fixture** (`tests/fixtures/`):
- About six small simulated Python data-science trajectories (pandas and sklearn snippets) from **at least three developers**, with one developer owning two trajectories.
- Lengths include 2-state trajectories and at least one trajectory of 6 or more states.
- A dummy-output table built so that, across examples, it covers:
  - an exact correct prediction
  - a no-change target with no-change and with spurious-edit predictions (exercising FIR)
  - a wrong edit and a partial edit (soft C)
  - same span with a different operation (L = 1, O = 0)
  - an overlapping but unequal span (L = 0)
  - an empty predicted state
  - an unterminated (invalid) output
  - a configured expected exception (failed generation)
  - a context-overflow skip (via a tiny `max_input_tokens`)
  - EM at h = 2 including censored examples
  - framing cases:
    - an empty current file and an empty target
    - a target whose final-newline status differs from the current file, with and without other edits
    - multiple trailing newlines
    - embedded backtick runs in the context (fence lengthened)
    - a generated delimiter collision (scored as is)
    - `missing_framing_newline`

**Expected values** live in `expected_scores.yaml`, computed by hand, with a short derivation note per example in `expected_scores_derivation.md`. They include:
- per example: status, validity, $\lvert P\rvert$, $\lvert R\rvert$, $M$ (as an exact fraction), $W$, $D$, $J$ and EM per horizon
- pooled values and every population count

Tests compare against these files and must not call the code under test to produce them.

**Unit tests**:
- data validation errors
- anchor and context lengths (including the 10-state / cap-5 → 1,2,3,4,5,5,5,5,5 case)
- leakage guard (render function never receives steps > a)
- parser cases
- block extraction on hand cases
- exact LCS vs the pure-Python reference
- assignment optimality on a small case where greedy matching is wrong
- pooled-vs-macro distinction
- bootstrap with explicit resample indices against hand values, including a resample with no no-edit targets (FIR dropped) and the threshold rule
- framing and parser round-trip: for each framing case, rendering a file and parsing a perfect copy returns the identical string

**Integration tests (CPU, no torch)**:
1. Full inference → scoring → analysis on the fixture with the dummy model; check all expected values and counts.
2. Two workers whose shards finish out of order (deterministic: the dummy for one shard waits on an event set by the other); results must be identical to the serial run after consolidation.
3. Interruption: stop after N completed examples, append a truncated line, resume; check no duplicates, no regeneration of completed work, a new segment recorded, and final results equal to the uninterrupted run.
4. Integrity errors raise: a fingerprint mismatch on resume, an unknown ID, a duplicate completed record, a corrupted interior line, and a population mismatch between compared conditions.

**CI**: a GitHub Actions workflow on push and PR. It runs Python 3.11, installs without torch, and runs `pytest`. An optional local smoke test of the HF backend with a tiny public test model is marked `hf` and skipped in CI. **[Builder call]**

## 12. Iteration 2 (recorded, not built)

- The retention policy $\rho$ must define tracking through line shifts, duplicate text, insertions, deletions and replacements, and must separate real loss from ambiguous alignment. It needs hand-checked fixture cases and must be approved before any temporal metric is enabled. It must not be invented during implementation. **[Decided]**
- Order: metric 6 first, then 7, 8, 9 (conditional form below), and 10.
- **Metric 9, revised [Decided].** For a predicted block p with first observed full match at $\tau_p$:

  $$D_p(K,\alpha)=\frac{\sum_{u=1}^{K}\alpha^{u-1}\rho(p,\tau_p+u)}{\sum_{u=1}^{K}\alpha^{u-1}}$$

  - never matched → no value (reported via the match rate)
  - matched without K follow-up states → censored
  - the initial match rate is always reported alongside
- **Metric 10 entry rule [Decided].** A block enters the survival population only if its selected one-to-one match has $q=1$ (which, under strict full-span L, implies identical spans, operation and payload) **and** $\rho(p,1)=1$. It is described as survival conditional on an exact immediate edit match, and the entry population is reported.
- The iteration 1 structure supports this:
  - `blocks.parquet` already carries spans and match partners
  - temporal metrics will be trajectory-level functions taking all of a trajectory's examples and future states
  - an event table for metric 10 will be a new output beside `examples.parquet`

## 13. Left to the builder

- Internal function signatures, dataclass field names beyond those named here, and module splits within §5.
- Exact progress-bar and log formatting.
- The fixture's actual code text and the dummy outputs, within the coverage list in §11.
- `pyproject.toml` details and dependency version bounds. Required: numpy, pandas, pyarrow, scipy, rapidfuzz, pyyaml, psutil, matplotlib, pytest. Optional extra `hf`: torch, transformers.
- Whether `scripts/` gains thin command-line entry points mirroring the notebooks. None are required in iteration 1.

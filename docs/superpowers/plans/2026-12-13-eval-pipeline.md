# Evaluation pipeline v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the three black-box pipeline notebooks with cell-by-cell inference, scoring and analysis notebooks. Inference runs on a Colab T4 and writes to a shared Drive. Scoring takes any registry metric and is versioned. Analysis gathers scored runs and runs paired tests, ranking-flip checks and power checks.

**Architecture:**

- **Three stage notebooks under `evaluation/notebooks/`.** Each orchestrates small helpers from `src/nep_eval/`, one step per cell.
- **Inference** reuses the existing schedule, fingerprint, append-only store and batch functions. On top of them it adds sessions, a soft lock, chunked observation files and quantization.
- **Scoring** builds the `feat/evaluation` metric registry's evidence tables per configured metric. It splits code-free files (examples, evidence) from a code-bearing `texts.parquet`.
- **Analysis** reads only code-free scored files. Its statistics are imported from `nep_assess.stats`.

**Tech Stack:** Python 3.11+, pandas, pyarrow, numpy, scipy, PyYAML, tqdm, Hugging Face transformers and torch (`hf` extra), bitsandbytes (`quant` extra), nbclient and ipykernel (`test` extra), pytest.

**Spec:** `docs/superpowers/specs/2026-12-13-eval-pipeline-design.md`. Sections are cited as "design N". Read it before any task.

## Global Constraints

- Work only in the worktree `.claude/worktrees/feat-eval-pipeline` (branch `feat/eval-pipeline`). Run every command from its root.
- **Environment.** Run `uv sync --extra test --link-mode=copy --cache-dir "$TEMP/uv-cache-evalpipe"` once. A plain `uv sync` fails in new worktrees on this machine because of OneDrive hardlinks. CI suite: `uv run pytest -m "not hf" -q`.
- **Python.** `requires-python = ">=3.11,<3.14"`. GitHub CI stays on 3.11.
- **Commits.** Conventional messages (`feat(eval-pipeline): …`, `docs(eval-pipeline): …`, `test(eval-pipeline): …`, `refactor(eval-pipeline): …`). No `Co-Authored-By` or any other line saying who wrote the change.
- **No YAML config for analysis.** Every analysis setting lives in the analysis notebook's first code cell (design 5.2).
- **Code-free versus code-bearing** (design 6.4):
  - Every code-free table passes `assert_code_free` before it is written.
  - Code-bearing data (prompts, raw outputs, predictions, code states) lives only in `runs/`, in `texts.parquet` and in the dataset.
  - Analysis never reads `texts.parquet` or the dataset.
- **Never overwrite.** `create_run_dir`, `write_scored` and `prepare_analysis_dir` raise if their target exists (design 2, anti-goals).
- **No silent fallbacks.** An unsupported device, precision or quantization raises `ValueError` with the reason (design 6.5.1).
- **Notebook rules:**
  - The first code cell holds every setting.
  - The platform-setup cell runs only when `IN_COLAB = "google.colab" in sys.modules`.
  - Each step has a markdown cell (what and why, in plain language, with the formula where the step implements one), followed by one code cell.
  - No called function runs a whole stage.
  - Templates are committed with outputs cleared.
  - Template defaults point at the CI fixture and write only under the gitignored `outputs/ci/` (design 8).
  - `REPO` is found by walking up from `Path.cwd()` to the first folder that holds `pyproject.toml`.
- **Names:**

  | Item | Format |
  |---|---|
  | Run ID | `<UTC %Y%m%d-%H%M>_<operator>_<condition_id>` |
  | Session ID | `<UTC %Y%m%dT%H%M%S>-<4 lowercase hex>` |
  | Observation file | `observations/<session_id>-w<worker:02d>-c<chunk:04d>.jsonl` |
  | Worker file | `workers/<session_id>-w<worker:02d>.json` |
  | Worker log | `logs/<session_id>-w<worker:02d>.log` |
  | Scoring ID | `scoring_v1-<8 hex>` |
  | Scored folder | `<SCORED_ROOT>/<run_id>/<scoring_id>/` |
  | Scored key | `"<run_id>/<scoring_id>"` |

  Notebook versions: `scoring_v1`, `analysis_v1`.
- **Code style:**
  - Google-style docstrings in plain English, with full type annotations and `pathlib`.
  - New modules cite the design as "design N" in their docstrings, as existing code cites "spec N".
- **Windows.** Set `PYTHONUTF8=1` in the environment of any notebook execution. Otherwise non-ASCII output is garbled.
- **Charts.** Before writing any chart code (Task 12), invoke the `dataviz` skill.

## Review Focus

1. **Resuming with changed settings.** A resume with a changed `batch_size` or `devices` must continue the run. A resume with a changed `model.quantization` must raise and name the changed input. Test: Task 5 `test_resume_rules`.
2. **A metric that is unavailable in one arm** (for example durability for the no-change baseline, which has no predicted blocks). The paired row must be `unavailable` with a reason, the run must not crash, and the flip must count as not resolved. Tests: Task 11 `test_unavailable_in_one_arm`, Task 12 e2e.
3. **Two sessions on one run.** A fresh `LOCK` from another session must refuse. Duplicate completed records across two session files must stop scoring with both file names. Tests: Task 4 `test_lock_rules` and `test_duplicate_completions_names_files`, Task 8 resolve cell.
4. **Metric parameters round-tripped through YAML and JSON** (for example survival `budgets` becomes a list). They must re-pool to identical values in analysis. Test: Task 7 `test_evidence_round_trip_preserves_pooled_values`.
5. **Selections that cannot be paired**, such as two no-change baselines or two datasets. Each must fail early, naming the label or field. Test: Task 10 `test_condition_labels_collision` and `test_check_paired_comparable_names_field`.

---

## Phase A: Inference

### Task 1: Workspace setup and retiring the old scoring and analysis pipeline

**Files:**
- Delete:
  - `notebooks/01_inference.ipynb`, `notebooks/02_scoring.ipynb`, `notebooks/03_analysis.ipynb`, and the `notebooks/` folder;
  - `configs/` (all of `analysis/`, `ci/`, `inference/`, `scoring/`);
  - `src/nep_eval/scoring/main.py`, `src/nep_eval/scoring/rows.py`, `src/nep_eval/scoring/columns.py`;
  - `src/nep_eval/analysis/{scores,comparisons,tables,conditions,figures,inspect}.py`;
  - `tests/integration/test_pipeline.py`, `tests/unit/test_analysis_report.py`, `tests/unit/test_scoring.py`.
- Create: `src/nep_eval/scoring/parse.py`, `tests/unit/test_scoring_parse.py`.
- Modify: `src/nep_eval/config.py` (remove `AnalysisConfig`, `ComparisonConfig` and the old `ScoringConfig`), `tests/unit/test_config.py` (drop their tests).
- Keep: `src/nep_eval/inference/main.py` until Task 5. Also keep `analysis/bootstrap.py`, `analysis/pairing.py` and `analysis/specs.py`, which `test_analysis_stats.py` and `test_assess_stats.py` import.

**Interfaces:**
- Produces:
  - `nep_eval.scoring.parse.output_before_stop(raw_output: str, fence: str) -> str`, moved unchanged from `rows.py`.
  - `nep_eval.scoring.parse.parse_prediction(resolved: dict, current: str, predictions: str) -> tuple[str | None, str, str | None]`, which returns `(predicted, parse_status, parse_reason)`. Its logic is today's `rows._parse_prediction` without the context fields:
    - for `no_change`: `(current, "valid", None)`;
    - for a completed record: the result of `fenced_v1`, after cutting at the stop string when `stop_reason == "stop_string"`;
    - for failed or skipped: `(None, "no_prediction", resolved["failure_reason"])`;
    - for missing: `(None, "no_prediction", "missing")`.

- [ ] **Step 1: Set up the environment and record the baseline.** Run the uv sync command from Global Constraints, then `uv run pytest -m "not hf" -q`. Expected: all pass. Note the count.
- [ ] **Step 2: Port the parse tests.** Move every test of `output_before_stop` from `tests/unit/test_scoring.py` into `tests/unit/test_scoring_parse.py`, importing from `nep_eval.scoring.parse`. Add:

```python
def test_parse_prediction_cases():
    completed = {"generation_status": "completed", "failure_reason": None,
                 "record": {"raw_output": "x = 1\n```", "fence": "```", "stop_reason": "stop_string"}}
    assert parse_prediction(completed, "x = 0\n", "model") == ("x = 1\n", "valid", None)
    assert parse_prediction({"generation_status": "baseline"}, "x = 0\n", "no_change") == ("x = 0\n", "valid", None)
    failed = {"generation_status": "failed", "failure_reason": "E: boom", "record": None}
    assert parse_prediction(failed, "x", "model") == (None, "no_prediction", "E: boom")
    missing = {"generation_status": "missing", "failure_reason": None, "record": None}
    assert parse_prediction(missing, "x", "model") == (None, "no_prediction", "missing")
```

  Check the expected `"x = 1\n"` against `parse_fenced_v1`'s framing rule before relying on it. Adjust the raw output so that the expected value is what the parser produces for a valid output.
- [ ] **Step 3: Run the new tests.** `uv run pytest tests/unit/test_scoring_parse.py -q`. Expected: FAIL (module missing).
- [ ] **Step 4: Create `parse.py`** with the two functions above, then delete every file listed under Delete. Remove the three config classes and their tests.
- [ ] **Step 5: Verify.** Run `uv run pytest -m "not hf" -q`. Expected: all pass. Then run `git grep -n "scoring.main\|scoring.rows\|scoring.columns\|analysis.scores\|analysis.comparisons\|analysis.tables\|analysis.conditions\|analysis.figures\|analysis.inspect\|AnalysisConfig" -- src tests metric-assessment`. Expected: no output.
- [ ] **Step 6: Commit.** `refactor(eval-pipeline): retire the old scoring and analysis entry points`

### Task 2: Packaging, config overrides, quantization field and the new scoring config

**Files:**
- Modify: `pyproject.toml`, `uv.lock`, `src/nep_eval/config.py`, `src/nep_eval/provenance.py` (add `"bitsandbytes"` and `"tqdm"` to `_PACKAGES`), `tests/unit/test_config.py`, `tests/unit/test_inference.py`, `tests/unit/test_hf_causal.py` (add `quantization="none"` wherever a `ModelConfig` is built).

**Interfaces:**
- Produces:
  - `ModelConfig.quantization: str`. It is required, `"none" | "8bit" | "4bit"`, placed before `dummy_outputs_path`.
  - `@dataclass(frozen=True) class MetricEntry: key: str; params: dict; name: str | None = None`. `params` is required: write `{}` for the defaults.
  - `metric_name(entry: MetricEntry) -> str`, which returns `entry.name or entry.key`.
  - `@dataclass(frozen=True) class ScoringConfig: predictions: str; parser: str; candidate_policy: str; allow_incomplete_run: bool; metrics: list[MetricEntry]`.
  - `apply_overrides(config: T, overrides: Mapping[str, object]) -> T`. It deep-merges `overrides` into `dataclasses.asdict(config)` and rebuilds with `_build`, so unknown keys and wrong types raise `ConfigError`. Nested dicts merge into nested dataclasses. The input config is unchanged.

- [ ] **Step 1: Edit packaging.** In `pyproject.toml`:
  - set `requires-python = ">=3.11,<3.14"`;
  - add `"tqdm"` to `dependencies`;
  - add the `quant = ["bitsandbytes"]` extra;
  - extend `test` to `["pytest", "nbclient", "ipykernel", "nbformat"]`.

  Then run `uv lock` and the uv sync command. Expected: both succeed.
- [ ] **Step 2: Write the failing tests** in `tests/unit/test_config.py`:

```python
def test_apply_overrides_replaces_top_level_and_nested(inference_config):
    new = apply_overrides(inference_config, {"batch_size": 8, "model": {"quantization": "4bit"}})
    assert new.batch_size == 8 and new.model.quantization == "4bit"
    assert new.model.model_id == inference_config.model.model_id
    assert inference_config.batch_size != 8  # input unchanged

def test_apply_overrides_unknown_key_raises(inference_config):
    with pytest.raises(ConfigError, match=r"unknown keys \['batchsize'\]"):
        apply_overrides(inference_config, {"batchsize": 8})

def test_apply_overrides_wrong_type_raises(inference_config):
    with pytest.raises(ConfigError, match="batch_size"):
        apply_overrides(inference_config, {"batch_size": "8"})

def test_quantization_is_required(tmp_path):  # a YAML whose model block lacks quantization
    with pytest.raises(ConfigError, match=r"missing required keys \['quantization'\]"):
        load_config(write_yaml_without_quantization(tmp_path), InferenceConfig)

def test_scoring_config_metric_entries(tmp_path):
    cfg = load_config(write_scoring_yaml(tmp_path), ScoringConfig)  # two entries, one with name
    assert [metric_name(e) for e in cfg.metrics] == ["edit_f1", "stable_f1_k3"]
    assert cfg.metrics[1].params == {"k": 3}
```

  `inference_config`, `write_yaml_without_quantization` and `write_scoring_yaml` are small fixtures in the same file.
- [ ] **Step 3: Run the tests.** `uv run pytest tests/unit/test_config.py -q`. Expected: FAIL.
- [ ] **Step 4: Implement** the config changes, and add `quantization="none"` to the existing test builders.
- [ ] **Step 5: Run the suite.** `uv run pytest -m "not hf" -q`. Expected: all pass.
- [ ] **Step 6: Commit.** `feat(eval-pipeline): add config overrides, quantization and metric-list scoring config`

### Task 3: Device checks and quantized model loading

**Files:**
- Create: `src/nep_eval/generators/quantization.py` (no torch import), `src/nep_eval/inference/environment.py`, `tests/unit/test_quantization.py`, `tests/unit/test_environment.py`.
- Modify: `src/nep_eval/generators/hf_causal.py`.

**Interfaces:**
- Consumes: `ModelConfig.quantization` (Task 2).
- Produces:
  - `QUANTIZATIONS = ("none", "8bit", "4bit")`.
  - `bnb_settings(quantization: str, precision: str) -> dict | None`:
    - `"none"` → `None`;
    - `"8bit"` → `{"load_in_8bit": True}`;
    - `"4bit"` → `{"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": precision}`.

    It raises `ValueError` for an unknown quantization, or when a quantization other than none is paired with a precision other than `float16` or `bfloat16`.
  - `describe_environment() -> dict`. Keys: `python_version`, `platform`, `torch_version`, `transformers_version`, `bitsandbytes_version`, `cuda_available`, `cuda_version`, `gpus`. `gpus` is a list of `{"index", "name", "total_memory_bytes", "compute_capability": [major, minor]}`. It imports torch, transformers and bitsandbytes lazily, and gives `None` or `[]` when one is absent.
  - `check_device_support(model: ModelConfig, devices: list[str], environment: dict) -> None` raises `ValueError` when:
    1. a device is neither `"cpu"` nor `"cuda:<i>"`;
    2. a cuda device is given while `cuda_available` is false, or its index is not in `gpus`;
    3. the quantization is not in `QUANTIZATIONS`;
    4. a quantization other than none is used on `"cpu"`, or with backend `"dummy"`;
    5. a quantization other than none is used while `bitsandbytes_version is None`;
    6. the precision is `bfloat16` on a cuda device with compute capability below `[8, 0]`. The message names the GPU and says to use float16.
    7. the precision is not `float32` on `"cpu"`.
  - `HFCausalGenerator`:
    - when `bnb_settings(...)` is not None, it loads with `quantization_config=BitsAndBytesConfig(**settings)` (the compute dtype string mapped to the torch dtype) and `device_map={"": device}`, and does not call `.to(device)`;
    - `device_info()` adds `quantization`, `bnb_settings` and `bitsandbytes_version`.

- [ ] **Step 1: Write the failing tests:**

```python
T4 = {"cuda_available": True, "bitsandbytes_version": "0.45.0",
      "gpus": [{"index": 0, "name": "Tesla T4", "total_memory_bytes": 15_828_320_256, "compute_capability": [7, 5]}]}
def hf(precision="float16", quantization="none"): ...  # ModelConfig(backend="hf_causal", ...)

def test_bfloat16_on_t4_raises():
    with pytest.raises(ValueError, match="bfloat16.*Tesla T4"):
        check_device_support(hf("bfloat16"), ["cuda:0"], T4)
def test_float16_4bit_on_t4_passes(): check_device_support(hf("float16", "4bit"), ["cuda:0"], T4)
def test_quantization_on_cpu_raises(): ...       # hf("float16","8bit"), ["cpu"] -> match "cpu"
def test_cuda_unavailable_raises(): ...           # {**T4, "cuda_available": False}
def test_cuda_index_missing_raises(): ...         # ["cuda:1"] -> match "cuda:1"
def test_quantization_without_bitsandbytes_raises(): ...  # {**T4, "bitsandbytes_version": None}
def test_dummy_float32_cpu_passes(): ...
def test_describe_environment_keys():
    assert set(describe_environment()) == {"python_version", "platform", "torch_version",
        "transformers_version", "bitsandbytes_version", "cuda_available", "cuda_version", "gpus"}

def test_bnb_settings():
    assert bnb_settings("none", "float32") is None
    assert bnb_settings("8bit", "float16") == {"load_in_8bit": True}
    assert bnb_settings("4bit", "float16") == {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                                               "bnb_4bit_compute_dtype": "float16"}
    with pytest.raises(ValueError): bnb_settings("4bit", "float32")
    with pytest.raises(ValueError): bnb_settings("3bit", "float16")
```

- [ ] **Step 2: Run the tests.** `uv run pytest tests/unit/test_quantization.py tests/unit/test_environment.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** both modules and the `hf_causal.py` changes.
- [ ] **Step 4: Run the suite.** `uv run pytest -m "not hf" -q`. Expected: all pass. The quantized path is checked on Colab (Task 13, manual).
- [ ] **Step 5: Commit.** `feat(eval-pipeline): check device support and load quantized models`

### Task 4: Run IDs, sessions, the run lock, chunked files and duplicate detection

**Files:**
- Create: `src/nep_eval/inference/session.py`, `tests/unit/test_session.py`.
- Modify: `src/nep_eval/inference/work.py`.

**Interfaces:**
- Produces (in `session.py`):
  - `new_run_id(now_utc: datetime, operator: str, condition_id: str) -> str`. Raises `ValueError` if `operator` or `condition_id` is empty or has a character outside `[A-Za-z0-9._-]`.
  - `new_session_id(now_utc: datetime, random_hex: str) -> str`. Asserts that `random_hex` matches `[0-9a-f]{4}`. The caller passes `secrets.token_hex(2)`.
  - `observation_path(run_dir: Path, session_id: str, worker_id: int, chunk: int) -> Path`.
  - `chunk_index(n_written: int, chunk_records: int) -> int`, which is `n_written // chunk_records`. A whole batch goes to the file chosen by the count before the batch, so a file may exceed `chunk_records` by less than one batch.
  - `class RunLockedError(RuntimeError)`.
  - `write_lock(run_dir: Path, session_id: str, now_utc: datetime) -> None`. Writes `LOCK` as JSON `{"session_id", "heartbeat_utc" (ISO 8601), "host"}`.
  - `check_lock(run_dir: Path, session_id: str, now_utc: datetime, timeout_min: float) -> None`. Raises `RunLockedError` when `LOCK` names another session whose heartbeat is less than `timeout_min` old. The message names that session, the heartbeat's age, and both options: wait, or delete `LOCK` if that session is dead.
  - `release_lock(run_dir: Path, session_id: str) -> None`. Deletes `LOCK` only if this session owns it.
- Produces (in `work.py`): `duplicate_completions(obs_dir: Path) -> list[tuple[Key, list[str]]]`. Each key with more than one `completed` record, together with the sorted names of the files that hold them.

- [ ] **Step 1: Write the failing tests:**

```python
NOW = datetime(2026, 12, 14, 9, 30, 5, tzinfo=timezone.utc)
def test_ids_and_paths(tmp_path):
    assert new_run_id(NOW, "jo", "qwen15b-cap3-q4") == "20261214-0930_jo_qwen15b-cap3-q4"
    assert new_session_id(NOW, "a3f9") == "20261214T093005-a3f9"
    assert observation_path(tmp_path, "S", 1, 12) == tmp_path / "observations" / "S-w01-c0012.jsonl"
    assert [chunk_index(n, 200) for n in (0, 199, 200, 401)] == [0, 0, 1, 2]
    with pytest.raises(ValueError): new_run_id(NOW, "j o", "c")
def test_lock_rules(tmp_path):
    write_lock(tmp_path, "A", NOW)
    check_lock(tmp_path, "A", NOW, 30)                                   # own session: ok
    with pytest.raises(RunLockedError, match="A"):
        check_lock(tmp_path, "B", NOW + timedelta(minutes=5), 30)        # fresh, other: refuse
    check_lock(tmp_path, "B", NOW + timedelta(minutes=31), 30)           # stale: ok
    release_lock(tmp_path, "B"); assert (tmp_path / "LOCK").exists()    # not B's
    release_lock(tmp_path, "A"); assert not (tmp_path / "LOCK").exists()
def test_duplicate_completions_names_files(tmp_path):
    # two files each with a completed record for ("t1:0", 0); one other key once
    assert duplicate_completions(tmp_path) == [(("t1:0", 0), ["s1-w00-c0000.jsonl", "s2-w00-c0000.jsonl"])]
```

- [ ] **Step 2: Run the tests.** `uv run pytest tests/unit/test_session.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** `session.py` and `duplicate_completions`.
- [ ] **Step 4: Run the tests.** Same command. Expected: PASS.
- [ ] **Step 5: Commit.** `feat(eval-pipeline): add run IDs, sessions, the run lock and chunked observation files`

### Task 5: Run folder steps and worker refactor

**Files:**
- Modify:
  - `src/nep_eval/config.py` (`InferenceConfig`);
  - `src/nep_eval/inference/run_dir.py`, `worker.py`, `progress.py`, `fingerprint.py` (docstring only);
  - `src/nep_eval/scoring/resolve.py` (no logic change; check that it still imports).
- Delete: `src/nep_eval/inference/main.py`.
- Test: rewrite `tests/unit/test_inference.py`.

**Interfaces:**
- Consumes: `session.py` and `duplicate_completions` (Task 4); `check_device_support`, `describe_environment` (Task 3).
- Produces:
  - **`InferenceConfig`**: remove `run_id` and `output_root`. Add the required fields `chunk_records: int` and `lock_timeout_min: float`. Keep `progress_interval_s: float = 10.0`.
  - **`run_dir.py`:**
    - `fingerprint_for(config: InferenceConfig, schedule: list[ScheduledItem]) -> tuple[str, dict]` returns `(fingerprint, inputs)`, with the same inputs as today.
    - `create_run_dir(run_dir: Path, run_id: str, config: InferenceConfig, fingerprint: str, inputs: dict, schedule: list[ScheduledItem], metadata: dict) -> None`:
      - raises `FileExistsError` if `run_dir` exists;
      - writes `run_config.yaml`, a copy of the manifest as `manifest.yaml`, `run_metadata.json` (`{"run_id", "fingerprint", "inputs", **metadata}`), `schedule.jsonl` and an empty `sessions.jsonl`;
      - creates `observations/`, `workers/` and `logs/`.
    - `verify_run_dir(run_dir: Path, fingerprint: str, inputs: dict, schedule: list[ScheduledItem]) -> None`. Raises `IntegrityError` naming the changed input keys, or a schedule mismatch.
    - `start_session(run_dir: Path, session_id: str, config: InferenceConfig, n_items: int, truncated_files: list[str], environment: dict) -> None`. Appends one `sessions.jsonl` line: `{"session_id", "started_utc", "host", "batch_size", "devices", "n_items", "truncated_files", "environment", **collect_provenance(REPO_DIR)}`.
    - `load_run(run_dir: Path) -> tuple[InferenceConfig, dict, list[ScheduledItem]]`.
  - **`worker.py`:**
    - In `RECORD_KEYS`, `"segment_id"` is replaced by `"session_id"` (a string).
    - `@dataclass(frozen=True) class WorkerContext` with fields `config`, `run_id`, `run_dir`, `session_id`, `worker_id`, `scheduled: dict[Key, ScheduledItem]`, `trajectories: dict[str, Trajectory]`, `prompt: PromptTemplate`, `generator: Generator`, `expected: tuple[type[BaseException], ...]`, `log_path: Path`.
    - `start_generator(config, run_dir, session_id, worker_id, device, n_items) -> Generator` (writes the worker file).
    - `make_context(config, run_id, run_dir, session_id, worker_id, generator) -> WorkerContext`.
    - `process_batch(ctx: WorkerContext, batch: list[WorkItem], batch_id: int) -> tuple[list[dict], list[WorkItem]]` returns the records (every `RECORD_KEYS` key, `batch_duration_s` set) and the failed items. It appends one log line and writes no observations.
    - `split_attempts(items: list[WorkItem]) -> tuple[list[WorkItem], list[WorkItem]]` returns first attempts (`attempt_index == 0`) and retries.
    - `next_attempt(item: WorkItem) -> WorkItem`.
    - `run_worker(config, run_id, run_dir, items, session_id, worker_id, device) -> None`. The multi-device entry point. Its loop is the notebook loop written in Task 6: first-attempt batches, then retries at batch size 1, each batch appended to `observation_path(..., chunk_index(n_written, config.chunk_records))`.
  - **`progress.py`:**
    - `progress_counts(run_dir: Path, schedule: list[ScheduledItem], max_attempts: int) -> dict[str, int]` with keys `scheduled`, `completed`, `failed`, `skipped`, `remaining`, counted per key as today.
    - `progress_line(run_id: str, session_id: str, counts: dict[str, int], elapsed_s: float) -> str`.
    - `wait_for_workers(processes: list[multiprocessing.Process], run_dir: Path, run_id: str, session_id: str, schedule: list[ScheduledItem], max_attempts: int, interval_s: float, bar: tqdm) -> None`. Every `interval_s` it sets `bar.n` to completed + failed + skipped, refreshes the bar, calls `write_lock` and appends a `progress_line` to `logs/progress.log`. After all workers exit, it raises `RuntimeError` naming every worker with a non-zero exit code.
    - `append_line` is unchanged.

- [ ] **Step 1: Rewrite `tests/unit/test_inference.py`.**
  - Keep `make_config` but drop `run_id` and `output_root`, and add `chunk_records=200, lock_timeout_min=30.0`.
  - Add a helper `run_serial(cfg, run_dir, run_id, session_id)`: `fingerprint_for` → `create_run_dir` (or `verify_run_dir`) → `start_session` → `remaining_work` → `run_worker(..., worker_id=0, device="cpu")`.
  - Port these existing tests onto `run_serial` and `run_worker`, unchanged in intent:
    - `test_serial_run_completes_all`
    - `test_fingerprint_mismatch_raises`
    - `test_rerun_finished_run_is_noop`
    - `test_truncated_tail_then_resume`
    - `test_out_of_order_workers_match_serial`
    - `test_shard_is_round_robin`
    - `test_two_spawn_workers`
    - `test_sample_requires_batch_size_one`
    - `test_unexpected_exception_stops_run`
    - `test_unresolvable_expected_exception_raises`
    - `test_future_states_not_in_prompt`
    - `test_manifest_copied_and_fingerprinted` (reads `run_metadata.json["inputs"]["manifest_sha"]`)
    - `test_worker_json_records_tokenizer_identity` (path `workers/<session>-w00.json`)
    - `test_resume_retries_failed_keys_at_batch_size_one`
  - Replace `test_progress_heartbeat_prints` with `test_progress_counts`.
  - Add:

```python
def test_resume_rules(tmp_path):
    cfg = make_config(tmp_path); run_serial(cfg, RUN_DIR, "r1", "S1")
    changed_runtime = dataclasses.replace(cfg, batch_size=1, devices=["cpu", "cpu"])
    fp, inputs = fingerprint_for(changed_runtime, schedule_of(changed_runtime))
    verify_run_dir(RUN_DIR, fp, inputs, schedule_of(changed_runtime))     # no error
    q = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, quantization="8bit"))
    with pytest.raises(IntegrityError, match="model"):
        verify_run_dir(RUN_DIR, *fingerprint_for(q, schedule_of(q)), schedule_of(q))
def test_create_refuses_existing_dir(tmp_path): ...       # FileExistsError
def test_records_carry_session_id(tmp_path):              # every record: set(r) == set(RECORD_KEYS), r["session_id"] == "S1"
def test_chunk_rotation(tmp_path):                        # chunk_records=2, batch_size=1, 6 records -> c0000..c0002, 2 each
def test_two_sessions_never_share_files(tmp_path):        # interrupted session S1 then S2: file stems start with S1- or S2-, disjoint
def test_wait_for_workers_reports_failed_worker(tmp_path):  # one spawned worker raising -> RuntimeError naming "worker 1"
```

- [ ] **Step 2: Run the tests.** `uv run pytest tests/unit/test_inference.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the changes and delete `inference/main.py`.
- [ ] **Step 4: Run the suite.** `uv run pytest -m "not hf" -q`. Expected: all pass. `git grep -n "segment_id\|run_inference\|prepare_run" -- src tests` returns no output.
- [ ] **Step 5: Commit.** `refactor(eval-pipeline): split run preparation into visible steps and add sessions to workers`

### Task 6: The inference notebook, inference configs and end-to-end test part 1

**Files:**
- Create:
  - `evaluation/notebooks/inference.ipynb`;
  - `evaluation/configs/inference/ci.yaml` (from the old `configs/ci/inference_cap3.yaml`, in git history: drop `run_id` and `output_root`; set `dataset_path: trajectories.jsonl`, `manifest_path: manifest.yaml` and `model.dummy_outputs_path: dummy_outputs.jsonl`, all relative to `DATASET_ROOT`; add `quantization: none`, `chunk_records: 200` and `lock_timeout_min: 30`);
  - `evaluation/configs/inference/example.yaml` (commented template for `hf_causal` on a T4: `precision: float16`, `quantization: none` with a comment on `4bit` for 7B, `devices: ["cuda:0"]`);
  - `tests/integration/notebooks.py`, `tests/integration/test_notebooks.py`, `tests/unit/test_notebook_templates.py`.

**Interfaces:**
- Consumes: everything from Tasks 2–5.
- Produces:
  - `tests/integration/notebooks.py: execute_notebook(path: Path, replacements: dict[str, str] | None = None, timeout_s: int = 900) -> nbformat.NotebookNode`. It replaces each key with its value in the first code cell, asserting each key occurs there exactly once. It executes with nbclient (`cwd=path.parent`, `PYTHONUTF8=1` in the kernel environment) and returns the executed notebook.
  - The session-scoped fixture `ci_outputs` in `test_notebooks.py`. It deletes `REPO/outputs/ci`, then executes `inference.ipynb`, again to test resume, and once more with `{'RUN_ID = "ci_cap3"': 'RUN_ID = "ci_cap3_2w"', 'OVERRIDES = {}': 'OVERRIDES = {"devices": ["cpu", "cpu"]}'}`. Tasks 8 and 12 extend this fixture.
  - Notebook defaults: `CONFIG_PATH = REPO / "evaluation/configs/inference/ci.yaml"`, `OVERRIDES = {}`, `DRIVE_ROOT = REPO / "outputs/ci/drive"`, `DATASET_ROOT = REPO / "tests/fixtures"`, `OPERATOR = "ci"`, `RUN_ID = "ci_cap3"`. Each has a comment saying what to set for real use.

- [ ] **Step 1: Write the failing tests:**

```python
def test_inference_notebook_on_ci_fixture(ci_outputs):
    run_dir = REPO / "outputs/ci/drive/runs/ci_cap3"
    resolved = resolve_items(load_run(run_dir)[2], read_observations(run_dir / "observations")[0])
    counts = Counter(v["generation_status"] for v in resolved.values())
    assert counts == {"completed": 16, "failed": 1, "skipped": 1}
    assert len(read_jsonl(run_dir / "sessions.jsonl")[0]) == 2       # first run and the resume
    assert not (run_dir / "LOCK").exists()
def test_resume_generated_nothing(ci_outputs):    # every observation record has the first session's session_id
def test_two_devices_match_single_device(ci_outputs):  # completed raw_output by key equal between ci_cap3 and ci_cap3_2w
# tests/unit/test_notebook_templates.py
def test_committed_notebooks_have_no_outputs():
    for path in (REPO / "evaluation/notebooks").glob("*.ipynb"):
        for cell in nbformat.read(path, as_version=4).cells:
            if cell.cell_type == "code":
                assert cell.outputs == [] and cell.execution_count is None, path.name
```

- [ ] **Step 2: Run the tests.** `uv run pytest tests/integration/test_notebooks.py tests/unit/test_notebook_templates.py -q`. Expected: FAIL (notebook missing).
- [ ] **Step 3: Build `inference.ipynb`** with `nbformat` v4 and kernel `python3`. Cells follow design 6.5.2, one markdown cell then one code cell per step:
  1. Settings.
  2. Colab setup, only when `IN_COLAB`:
     - mount Drive;
     - clone `https://github.com/jiayi-ong/trajectory-aware-nep.git` at the `BRANCH` setting into `/content/`, using a token from `google.colab.userdata.get("GITHUB_TOKEN")` when `REPO_PRIVATE` is true;
     - run `pip install -q -e ".[hf,quant]"`;
     - put `<clone>/src` at the front of `sys.path`, because an editable install is not visible to an already-running kernel.
  3. Load the config, apply `OVERRIDES`, resolve `dataset_path`, `manifest_path` and `model.dummy_outputs_path` against `DATASET_ROOT` (through `apply_overrides`), print the config, and seed `random`, `numpy` and `torch` (if installed) with `generation_seed`.
  4. Environment: `describe_environment` and `check_device_support`.
  5. Load and validate the data (`load_selected`), with counts by split, language and developer.
  6. Build the schedule, with distributions of `context_length` and `available_follow_up`.
  7. Run folder:
     - `fingerprint_for`;
     - for a new run, `new_run_id` and `create_run_dir`, with `metadata = {"operator": OPERATOR, "created_utc": <ISO 8601>, "notebook": "inference.ipynb", "environment": <step 4 dict>, "provenance": collect_provenance(REPO_DIR)}`; otherwise `verify_run_dir`;
     - `new_session_id`, `check_lock`, `write_lock`.
  8. Remaining work:
     - read the observations and show any truncated tails;
     - `remaining_work`, `start_session`;
     - show a table of completed, failed, skipped and remaining.
  9. Load the model: `start_generator` and `make_context` for the single-device path. For several devices, this cell prints that the workers load their own models.
  10. Preview one rendered prompt, from the first remaining work item. Its markdown states that the visible context ends at the anchor.
  11. Generate:
      - the single-device loop written out: `split_attempts`, `for` batches with `tqdm`, `process_batch`, `append_records` to `observation_path(..., chunk_index(...))`, `write_lock`, collect `next_attempt(item)` for failed items, a progress line every `progress_interval_s`, then the retry pass;
      - the multi-device branch: shard with `shard`, start `spawn` processes running `run_worker`, then `wait_for_workers`.
  12. Summary: final `progress_counts`, failures by exception type (from the records), throughput with its interval stated, peak memory, the sessions table, `release_lock`, and `drive.flush_and_unmount()` when `IN_COLAB`.

  Clear all outputs before saving.
- [ ] **Step 4: Run the tests.** Same command. Expected: PASS.
- [ ] **Step 5: Commit.** `feat(eval-pipeline): add the cell-by-cell inference notebook and its configs`

---

## Phase B: Scoring

### Task 7: Scoring helpers

**Files:**
- Create: `src/nep_eval/scoring/metadata.py`, `src/nep_eval/scoring/inputs.py`, `src/nep_eval/scoring/tables.py`, `src/nep_eval/scoring/write.py`, `tests/unit/test_scoring_helpers.py`, `tests/unit/scoring_fixtures.py`. The last holds `fixture_inputs() -> list[MetricInput]`, shared with Tasks 10 and 11.

**Interfaces:**
- Consumes: `ScoringConfig`, `MetricEntry`, `metric_name` (Task 2); `parse_prediction` (Task 1); `load_run` (Task 5); `METRICS`, `resolve_params`, `MetricInput` (registry).
- Produces:
  - **`metadata.py`:**
    - `scoring_identity(config: ScoringConfig) -> dict`, equal to `{"config": dataclasses.asdict(config), "parser_version", "diff_version", "match_version", "metrics": [{"name", "key", "version", "params"}]}`, with `params` resolved through `resolve_params`. It raises `ValueError` on an unknown metric key or a repeated metric name.
    - `make_scoring_id(notebook_version: str, identity: dict) -> str`, which is `f"{notebook_version}-{sha256(canonical JSON)[:8]}"`.
    - `schedule_hash(schedule: list[ScheduledItem]) -> str`: the SHA-256 of the sorted candidate-0 `example_id`s, joined by `\n`.
    - `run_summary(run_config: InferenceConfig, run_metadata: dict) -> dict` with keys `condition_id`, `model_id`, `revision`, `precision`, `quantization`, `prompt`, `context_cap`, `decoding`, `generation_seed`, `split`, `operator`, `run_created_utc`, `run_git_commit`. The last three come from `run_metadata["operator"]`, `run_metadata["created_utc"]` and `run_metadata["provenance"]["git_commit"]`, written by the inference notebook (Task 6, step 3, cell 7).
  - **`inputs.py`:** `build_metric_inputs(schedule: list[ScheduledItem], predicted: dict[str, str | None], trajectories: dict[str, Trajectory]) -> list[MetricInput]`. Covers candidate 0 only, with `futures` = every state after the anchor. Asserts that `developer_id` is not None.
  - **`tables.py`:**
    - `EXAMPLE_COLUMNS: dict[str, str]` (pandas nullable dtypes): `run_id`, `scoring_id`, `condition_id`, `example_id`, `candidate_index`, `trajectory_id`, `developer_id`, `language`, `anchor_index`, `requested_context_cap`, `context_length`, `context_length_used`, `available_follow_up`, `generation_status`, `attempts`, `failure_reason`, `stop_reason`, `hit_max_new_tokens`, `prompt_token_count`, `generated_token_count`, `n_dropped_diffs`, `session_id`, `worker_id`, `batch_id`, `batch_size`, `batch_latency_s`, `batch_duration_s`, `gpu_peak_allocated_bytes`, `gpu_peak_reserved_bytes`, `parse_status`, `parse_reason`, `is_valid`, `n_ref_blocks`, `work_needed`.
    - `TEXT_ALLOWED_COLUMNS: frozenset[str]`: the string columns above, plus `status`, `reason`, `metric_name`.
    - `typed_table(rows: list[dict], columns: dict[str, str]) -> pd.DataFrame`, moved from the deleted `columns.py`.
    - `examples_table(run_id: str, scoring_id: str, condition_id: str, schedule: list[ScheduledItem], resolved: dict[Key, dict], parsed: dict[str, tuple[str | None, str, str | None]], trajectories: dict[str, Trajectory]) -> pd.DataFrame`. `context_length_used` of a failed row comes from its last failed record, as in the old scoring.
    - `texts_table(schedule: list[ScheduledItem], resolved: dict[Key, dict], parsed: dict) -> pd.DataFrame` with columns exactly `["example_id", "prompt_text", "raw_output", "predicted"]`.
    - `assert_code_free(table: pd.DataFrame, name: str) -> None` raises `ValueError` naming every string or object column not in `TEXT_ALLOWED_COLUMNS`.
  - **`write.py`:** `write_scored(out_dir: Path, examples: pd.DataFrame, evidence: dict[str, pd.DataFrame], texts: pd.DataFrame, config: ScoringConfig, metadata: dict) -> None`.
    - It raises `FileExistsError` if `out_dir` exists.
    - It runs `assert_code_free` on `examples` and on every evidence table before creating anything.
    - It writes `examples.parquet`, `evidence/<metric_name>.parquet`, `texts.parquet`, `scoring_config.yaml` and `scoring_metadata.json`.

- [ ] **Step 1: Write the failing tests.** `fixture_inputs()` builds `MetricInput`s from `tests/fixtures/trajectories.jsonl`, predicting `futures[0]` at even anchors and `current` at odd ones.

```python
def test_scoring_id_stable_and_sensitive(cfg):
    sid = make_scoring_id("scoring_v1", scoring_identity(cfg))
    assert re.fullmatch(r"scoring_v1-[0-9a-f]{8}", sid)
    assert sid == make_scoring_id("scoring_v1", scoring_identity(cfg))
    k3 = with_params(cfg, "stable_f1_k3", {"k": 2})
    assert make_scoring_id("scoring_v1", scoring_identity(k3)) != sid
def test_scoring_id_changes_with_metric_version(cfg, monkeypatch): ...  # patched METRICS["edit_f1"] version
def test_identity_resolves_defaults_and_rejects_bad_entries(cfg): ...    # defaults present; unknown key / repeated name -> ValueError
def test_build_metric_inputs(): ...         # futures == states after anchor; None prediction kept; candidate 1 skipped; developer None -> AssertionError
def test_assert_code_free_rejects_text_column():
    with pytest.raises(ValueError, match="prompt_text"):
        assert_code_free(pd.DataFrame({"example_id": ["a"], "prompt_text": ["x"]}), "examples")
def test_texts_table_columns(): ...
def test_write_scored_refuses_existing_dir(tmp_path): ...
def test_evidence_round_trip_preserves_pooled_values(tmp_path):
    inputs = fixture_inputs()
    for key, definition in METRICS.items():
        params = resolve_params(definition, {})
        table = evidence_table(definition, inputs, params)
        # write via write_scored, reread the parquet, and take params from scoring_metadata.json
        assert definition.pool(reread_table, reread_params) == definition.pool(table, params), key
```

- [ ] **Step 2: Run the tests.** `uv run pytest tests/unit/test_scoring_helpers.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the four modules. If a registry `pool` does not accept list-typed params after the JSON round trip, convert the params back with `resolve_params(definition, stored_params)` in the reader. Do not change the metric.
- [ ] **Step 4: Run the tests.** Same command. Expected: PASS.
- [ ] **Step 5: Commit.** `feat(eval-pipeline): add scoring identity, metric inputs and code-free scored tables`

### Task 8: The scoring notebook, scoring configs and end-to-end test part 2

**Files:**
- Create: `evaluation/notebooks/scoring_v1.ipynb`, `evaluation/configs/scoring/example.yaml`, `evaluation/configs/scoring/no_change.yaml`.
- Modify: `tests/integration/test_notebooks.py`.

**Interfaces:**
- Consumes: Task 7 helpers; `resolve_items`, `remaining_work`, `duplicate_completions`, `load_run`, `file_sha256`, `load_trajectories`.
- Produces:
  - **The metric list in both scoring configs** (`no_change.yaml` differs only in `predictions: no_change`). Every entry other than `em_h1` and `em_h2` uses `params: {}`.

    | Name | Metric key | Params |
    |---|---|---|
    | `em_h1` | `exact_match` | `{h: 1}` |
    | `em_h2` | `exact_match` | `{h: 2}` |
    | `line_jaccard` | `line_jaccard` | `{}` |
    | `edit_f1` | `edit_f1` | `{}` |
    | `fir` | `fir` | `{}` |
    | `work_reduction` | `work_reduction` | `{}` |
    | `coverage` | `coverage` | `{}` |
    | `stable_f1_k3` | `stable_f1` | `{k: 3}` |
    | `future_at_w` | `future_at_w` | `{}` |
    | `durability` | `durability` | `{}` |
    | `rollback_at_h` | `rollback_at_h` | `{}` |

    Both configs set `parser: fenced_v1`, `candidate_policy: first` and `allow_incomplete_run: false`.
  - **Notebook settings:** `NOTEBOOK_VERSION = "scoring_v1"` (commented "identifies this notebook; do not change"), `RUN_ID = "ci_cap3"`, `SCORING_CONFIG_PATH = REPO / "evaluation/configs/scoring/example.yaml"`, `OVERRIDES = {}`, `RUNS_ROOT = REPO / "outputs/ci/drive/runs"`, `SCORED_ROOT = REPO / "outputs/ci/drive/scored"`, `DATASET_PATH = REPO / "tests/fixtures/trajectories.jsonl"`.
  - **The fixture is extended to score:** `ci_cap3` with `example.yaml`, `ci_cap3` with `no_change.yaml`, and `ci_cap3_2w` with `example.yaml`.

- [ ] **Step 1: Write the failing tests.**
  - `EXPECTED` is `tests/fixtures/expected_scores.yaml`.
  - `POOLED_MAP` maps each hand-scored pooled key to `(metric_name, output)`:
    - `em_h1` → `("em_h1", "exact_match")`
    - `em_h1_valid_only` → `("em_h1", "exact_match_valid_only")`
    - `em_h2` → `("em_h2", "exact_match")`
    - `em_h2_valid_only` → `("em_h2", "exact_match_valid_only")`
    - `jaccard_macro` → `("line_jaccard", "jaccard_macro")`
    - `edit_precision`, `edit_recall`, `edit_f1` → `("edit_f1", <same name>)`
    - `fir`, `no_edit_prevalence` → `("fir", <same name>)`
    - `work_reduction` → `("work_reduction", "work_reduction")`
  - `EXAMPLE_MAP` maps each per-example hand field (`match_credit`, `n_pred_blocks`, `n_ref_blocks`, `work_needed`, `work_remaining`, `jaccard`, `em_h1`, `em_h2`) to `(metric_name, evidence column)`. Read `edit_f1_evidence`, `work_evidence`, `jaccard_evidence` and `exact_match_evidence` for the column names.

```python
def test_scoring_matches_hand_scores(ci_outputs):
    d = scored_dir("ci_cap3", predictions="model")
    for field, (name, output) in POOLED_MAP.items():
        assert pooled(d, name)[output].value == pytest.approx(float(Fraction(EXPECTED_POOLED_CAP3[field]["value"])))
    # per example: generation_status, parse_status, parse_reason from examples.parquet; EXAMPLE_MAP fields from evidence
def test_no_change_matches_hand_scores(ci_outputs): ...   # em_h1 1/6, em_h1_valid_only 1/6, em_h2 1/12, em_h2_valid_only 1/12
def test_scored_folder_split(ci_outputs):
    d = scored_dir("ci_cap3", predictions="model")
    assert set(pd.read_parquet(d / "texts.parquet").columns) == {"example_id", "prompt_text", "raw_output", "predicted"}
    for f in [d / "examples.parquet", *(d / "evidence").glob("*.parquet")]:
        assert not {"prompt_text", "raw_output", "predicted"} & set(pd.read_parquet(f).columns)
def test_rescoring_refuses_overwrite(ci_outputs):
    with pytest.raises(CellExecutionError, match="already exists"):
        execute_notebook(SCORING_NB)
def test_incomplete_run_refused(ci_outputs):   # copy runs/ci_cap3 to runs/ci_incomplete, delete its observations/*.jsonl
    with pytest.raises(CellExecutionError, match="allow_incomplete_run"):
        execute_notebook(SCORING_NB, {'RUN_ID = "ci_cap3"': 'RUN_ID = "ci_incomplete"'})
```

- [ ] **Step 2: Run the tests.** `uv run pytest tests/integration/test_notebooks.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Build `scoring_v1.ipynb`.** Cells follow design 6.6.2:
  1. Settings.
  2. Colab setup.
  3. Load the config: `apply_overrides`, `scoring_identity`, `make_scoring_id`, and stop if the scored folder exists. Show the metric table (name, key, version, params).
  4. `load_run`. Run `remaining_work` and raise a `RuntimeError` that mentions `allow_incomplete_run` when work remains and the flag is false.
  5. Load references: check the sha of `DATASET_PATH` against `run_metadata["inputs"]["dataset_sha"]`.
  6. Resolve: `duplicate_completions` raises naming the files; then `resolve_items`; then counts by status.
  7. Parse: `parse_prediction` per example, then counts by parse status.
  8. `build_metric_inputs`.
  9. The visible `for entry in cfg.metrics` loop: `evidence_table`, adding `run_id`, `scoring_id` and `metric_name`, then the status table.
  10. Sanity pooled values, labelled as a check.
  11. `examples_table`, `texts_table`, the metadata dict (design 6.6.2 item 11, with `run_summary(...)` and `schedule_hash(...)`), then `write_scored`.

  Clear the outputs.
- [ ] **Step 4: Extend the fixture** with the three scorings, then run `uv run pytest tests/integration/test_notebooks.py tests/unit/test_notebook_templates.py -q`. Expected: PASS.
- [ ] **Step 5: Commit.** `feat(eval-pipeline): add the versioned scoring notebook and scoring configs`

---

## Phase C: Analysis

### Task 9: Methods documents

**Files:** Create `evaluation/methods/paired_tests.md`, `evaluation/methods/ranking_flips.md`, `evaluation/methods/power_and_mde.md`.

**Interfaces:** Tasks 10–12 cite these files from notebook markdown. Symbols: `Δ_m`, `s_m`, `I_m(A,B)`, `E_n`, `W` (weight matrix), `B` (replicates), `C` (clusters).

- [ ] **Step 1: Write `paired_tests.md`** with these sections:
  - Why pair.
  - The cluster bootstrap for ratio-of-sums metrics: `value_b = Σ_c w_bc N_c / Σ_c w_bc D_c`, recomputed from summed counts in every replicate.
  - The paired population `I_m(A,B)` for `scheduled` and `valid` metrics, and why rows that are unavailable because of the prediction stay arm-specific.
  - The oriented difference `Δ_m = s_m (m_A − m_B)`.
  - Percentile interval; `p = 2·min(P(Δ* ≤ 0), P(Δ* ≥ 0))`.
  - Holm's step-down procedure over the family of every (pair, metric) test.
  - Undefined replicates and `MAX_UNDEFINED_REPLICATE_SHARE`.
  - Under-coverage of percentile intervals at about 114 clusters (design 7.4).
  - A worked example with made-up numbers.
- [ ] **Step 2: Write `ranking_flips.md`** with these sections:
  - Point flip.
  - The five classes (design 6.7.8 table).
  - Flip support as the share of replicates with opposite signs, both defined.
  - The common-support control: `E_n` = examples with `available_follow_up ≥ min_follow_up(n)`. Recompute `Δ_c` on `I_c ∩ E_n` and apply the population-driven rule.
  - Its limit: restrictions that depend on the prediction.
  - Why rank correlation over a few conditions is descriptive only.
  - What a flip does not say about which metric is right.
  - A worked example.
- [ ] **Step 3: Write `power_and_mde.md`** with these sections:
  - α, β and power.
  - `MDE = (z_{1−α/2} + z_{1−β})·SE`, with `SE` the standard deviation of the defined `Δ*`, at α and at `α/|F|`.
  - Power at a smallest effect of interest: `Φ(δ/SE − z) + Φ(−δ/SE − z)`.
  - Projection `SE(n') ≈ SE(n)·√(n/n')` and its assumption.
  - Design effect `DEFF = Var_cluster/Var_iid` and effective sample size.
  - Why observed post-hoc power is not reported.
  - Choosing a smallest effect of interest.
  - Test-population uncertainty versus seed variation (design 7.6).
  - A worked example.
- [ ] **Step 4: Self-check.** Every formula in the three files matches the signatures in Tasks 10–11, and every symbol is defined before it is used.
- [ ] **Step 5: Commit.** `docs(eval-pipeline): add the paired-test, ranking-flip and power methods notes`

### Task 10: Analysis helpers for gathering, selecting, checking and describing

**Files:**
- Create: `src/nep_eval/analysis/gather.py`, `src/nep_eval/analysis/checks.py`, `src/nep_eval/analysis/describe.py`, `src/nep_eval/analysis/output.py`, `tests/unit/test_analysis_gather.py`, `tests/unit/test_analysis_describe.py`.

**Interfaces:**
- Consumes: the scored folder contract (Task 7), `METRICS`, `resolve_params`.
- Produces:
  - **`gather.py`:**
    - `read_scoring_metadata(scored_dir: Path) -> dict`.
    - `scan_scored(root: Path) -> pd.DataFrame`. One row per `scoring_metadata.json` found under `root/*/*/`. Columns: `scored_key`, `run_id`, `scoring_id`, `scoring_version`, `predictions`, `condition_id`, `model_id`, `revision`, `precision`, `quantization`, `prompt`, `context_cap`, `decoding`, `generation_seed`, `operator`, `dataset_sha`, `schedule_hash`, `parser_version`, `diff_version`, `match_version`, `metric_names`, `n_scheduled`, `coverage`, `path`. It raises `FileNotFoundError` when none are found.
    - `select_scored(index: pd.DataFrame, select: dict | None, select_ids: list[tuple[str, str]] | None, include_baseline: bool) -> pd.DataFrame`. Equality filters, or exact `(run_id, scoring_id)` pairs. `ValueError` if both are given or the selection is empty. Rows with `predictions == "no_change"` are dropped when `include_baseline` is false.
    - `condition_labels(selected: pd.DataFrame, labels: dict[str, str]) -> dict[str, str]`. Maps `scored_key` to a label: the `labels[scored_key]` if given, else `run_id` for model rows and `"no_change"` for baseline rows. `ValueError` naming any repeated label.
    - `load_examples(scored_dir: Path) -> pd.DataFrame`.
    - `load_evidence(scored_dir: Path, metric_name: str) -> pd.DataFrame`.
    - `metric_info(metadata: dict) -> dict[str, dict]`: metric name → `{"key", "version", "params"` (re-resolved through `resolve_params`)`, "direction", "primary", "unit", "population"}`.
  - **`checks.py`:**
    - `differing_fields(selected: pd.DataFrame) -> pd.DataFrame`: the columns whose values differ across rows, one row per condition.
    - `check_paired_comparable(selected: pd.DataFrame, metadata: dict[str, dict], metric_names: list[str]) -> None`. Raises `ValueError` naming the first field that differs among `dataset_sha`, `schedule_hash`, `parser_version`, `diff_version`, `match_version`, or a metric name whose key, version or params differ, or that is absent in a condition.
  - **`describe.py`:**
    - `pooled_table(evidence: dict[str, dict[str, pd.DataFrame]], info: dict[str, dict]) -> pd.DataFrame`. `evidence[label][metric_name]`. Columns: `label`, `metric_name`, `output`, `primary`, `value`, `numerator`, `denominator`, `n_eligible`, `reason`.
    - `status_table(evidence: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame`, with columns `label`, `metric_name`, `ok`, `censored`, `unavailable`.
    - `breakdown_table(examples: dict[str, pd.DataFrame], evidence: dict[str, dict[str, pd.DataFrame]], info: dict[str, dict], by: str, work_bins: list[float]) -> pd.DataFrame`. Pools each metric's primary output within each cell of `by`. `by == "work_bin"` uses `pd.cut(work_needed, work_bins, right=False)`. Columns: `label`, `by`, `cell`, `metric_name`, `value`, `n_eligible`.
    - `rank_table(pooled: pd.DataFrame, info: dict[str, dict], metric_names: list[str]) -> pd.DataFrame`. Label × metric rank of the primary output, where rank 1 is best after orientation, ties take the average rank and unavailable values are NaN.
    - `kendall_tau_table(ranks: pd.DataFrame) -> pd.DataFrame`. Metric × metric `scipy.stats.kendalltau`, NaN when fewer than 2 ranked labels are shared.
  - **`output.py`:** `prepare_analysis_dir(path: Path) -> None`. Raises `FileExistsError` if `path` holds anything other than `analysis.ipynb` and `.ipynb_checkpoints`. Creates `tables/` and `figures/`.

- [ ] **Step 1: Write the failing tests.** Fake scored folders are written to `tmp_path` with `write_scored` (Task 7), on `fixture_inputs()` from `tests/unit/scoring_fixtures.py`.

```python
def test_scan_and_select(tmp_path): ...  # 2 model + 1 baseline -> 3 rows; select {"condition_id": "cap3"}; ids; baseline excluded; both given -> ValueError
def test_condition_labels_collision(tmp_path):
    with pytest.raises(ValueError, match="no_change"):
        condition_labels(two_baselines_index, {})
def test_check_paired_comparable_names_field(tmp_path):
    with pytest.raises(ValueError, match="dataset_sha"): ...
    with pytest.raises(ValueError, match="stable_f1_k3"): ...   # params differ between conditions
def test_differing_fields_only_varying(tmp_path): ...
def test_pooled_table_matches_pool(): ...                    # value equals METRICS[key].pool(table, params)[output].value
def test_breakdown_cells_pool_their_rows(): ...              # language cell "python" equals pool over python rows only
def test_rank_table_orients_lower_is_better(): ...           # fir: lowest value gets rank 1
def test_prepare_analysis_dir(tmp_path): ...                 # empty ok; only analysis.ipynb ok; other file -> FileExistsError
```

- [ ] **Step 2: Run the tests.** `uv run pytest tests/unit/test_analysis_gather.py tests/unit/test_analysis_describe.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the four modules.
- [ ] **Step 4: Run the tests.** Same command. Expected: PASS.
- [ ] **Step 5: Commit.** `feat(eval-pipeline): add analysis gathering, comparability checks and descriptive tables`

### Task 11: Paired-test, ranking-flip and power helpers

**Files:**
- Create: `src/nep_eval/analysis/paired.py`, `src/nep_eval/analysis/flips.py`, `src/nep_eval/analysis/power.py`, `tests/unit/test_analysis_paired.py`.
- Modify: `src/nep_assess/stats/compare.py`. Add a keyword `cluster: str = "developer_id"` to `replicates`, `estimate` and `paired_estimate`, passed to `cluster_components(..., cluster=cluster)` and `rowwise_replicates(..., cluster=cluster)`. The default keeps current behaviour.

**Interfaces:**
- Consumes: `Estimate`, `paired_estimate`, `boot_weights`, `developer_labels` (`nep_assess.stats.compare`); `bootstrap_p`, `holm`, `mde`, `power_normal`, `design_effect` (`nep_assess.stats.inference`); `MetricRun` (`nep_assess.evaluate`); `metric_info` output (Task 10).
- Produces:
  - **`paired.py`:**
    - `paired_ids(examples_a: pd.DataFrame, examples_b: pd.DataFrame, population: str) -> tuple[list[str], dict[str, int]]`. Returns the sorted IDs and `{"n_shared", "n_excluded_not_valid_a", "n_excluded_not_valid_b"}`. `scheduled` keeps all shared IDs; `valid` keeps those with `is_valid` in both arms.
    - `direction_sign(direction: str) -> int`: `"higher"` → 1, `"lower"` → −1, otherwise `ValueError`.
    - `oriented_paired_estimate(table_a: pd.DataFrame, table_b: pd.DataFrame, info: dict, ids: list[str], labels: list[str], weights: np.ndarray, confidence: float, cluster: str) -> Estimate`. Restricts both evidence tables to `ids`, builds `MetricRun(key, params, table, pool(table, params))` for each arm, calls `paired_estimate(..., output=info["primary"], cluster=cluster)` and multiplies by `direction_sign`. Under a sign of −1, the bounds swap.
    - `interval_status(estimate: Estimate, max_undefined_share: float) -> tuple[str, str | None]` returns `("ok", None)`, `("unavailable", "point estimate undefined")` or `("unavailable", "undefined replicate share <x> above <max>")`.
  - **`flips.py`:**
    - `point_flip(delta_c: float | None, delta_n: float | None) -> bool | None`. None if either is None or 0.
    - `classify_flip(resolved_c: bool, resolved_n: bool, delta_c: float | None, delta_n: float | None) -> str`. Returns one of `"confirmed flip"`, `"agreement"`, `"resolved under c only"`, `"resolved under n only"`, `"neither resolved"`.
    - `flip_support(replicates_c: np.ndarray, replicates_n: np.ndarray) -> float | None`. The share with opposite non-zero signs among replicates defined in both. None if none are defined.
    - `min_follow_up(key: str, params: Mapping[str, object]) -> int`. One explicit `dict` from registry key to a rule. Read each evidence function's censoring condition: for example `exact_match` → `h`, `stable_f1` → `k`, `future_at_w` → `W + k − 1`, `durability`, `rollback_at_h`, `exact_within` and `line_burden` → `H`, and immediate metrics → `1`.
    - `common_support_ids(examples: pd.DataFrame, key: str, params: Mapping[str, object]) -> list[str]`.
    - `population_driven(delta_c: float | None, delta_c_restricted: float | None, delta_n: float | None) -> bool | None`. True when `point_flip(delta_c, delta_n)` holds and `delta_c_restricted` has `delta_n`'s sign. None if any input is None.
  - **`power.py`:**
    - `replicate_se(replicates: np.ndarray) -> float | None`: the standard deviation (ddof 1) of the defined replicates, None if fewer than 2 are defined.
    - `mde_row(se: float | None, alpha: float, power: float, family_size: int) -> dict` returns `{"mde_nominal", "mde_bonferroni"}`, each None when `se` is None.
    - `projected_mde(se: float, n_clusters: int, targets: list[int], alpha: float, power: float) -> pd.DataFrame` with columns `n_clusters`, `se`, `mde`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_paired_ids_populations(): ...      # counts of exclusions for valid; scheduled keeps all shared
def test_identical_arms_give_zero(): est = oriented_paired_estimate(t, t, info, ids, labels, W, 0.95, "developer_id"); assert est.estimate == 0 and est.lo == est.hi == 0
def test_lower_is_better_orientation(): ... # fir: arm A lower -> estimate > 0
def test_matches_compare_for_developer_cluster(): ...  # equals paired_estimate(...).estimate * sign and replicates * sign
def test_example_cluster_runs(): ...        # cluster="example_id" with weights over example ids -> finite replicates
def test_unavailable_in_one_arm():          # arm B durability rows all unavailable (no predicted blocks)
    est = oriented_paired_estimate(dur_a, dur_b_unavailable, info_dur, ids, labels, W, 0.95, "developer_id")
    assert est.estimate is None and interval_status(est, 0.01)[0] == "unavailable"
def test_classify_flip_table():
    assert classify_flip(True, True, 0.1, -0.2) == "confirmed flip"
    assert classify_flip(True, True, 0.1, 0.2) == "agreement"
    assert classify_flip(True, False, 0.1, -0.2) == "resolved under c only"
    assert classify_flip(False, True, 0.1, -0.2) == "resolved under n only"
    assert classify_flip(False, False, None, -0.2) == "neither resolved"
def test_flip_support():
    assert flip_support(np.array([1, 1, -1, np.nan]), np.array([-1, 1, -1, 1])) == pytest.approx(1 / 3)
def test_min_follow_up_matches_evidence_censoring():
    inputs = fixture_inputs()
    for key, definition in METRICS.items():
        params = resolve_params(definition, {})
        table = evidence_table(definition, inputs, params)
        rows = table[table["status"].isin(["ok", "censored"])]
        assert ((rows["status"] == "censored") == (rows["follow_up"] < min_follow_up(key, params))).all(), key
def test_population_driven(): assert population_driven(0.1, -0.05, -0.2) is True; assert population_driven(0.1, 0.05, -0.2) is False
def test_mde_row_and_projection():
    row = mde_row(0.01, 0.05, 0.8, 10)
    assert row == {"mde_nominal": pytest.approx(mde(0.01, 0.05, 0.8)), "mde_bonferroni": pytest.approx(mde(0.01, 0.005, 0.8))}
    p = projected_mde(0.02, 100, [100, 400], 0.05, 0.8)
    assert p.loc[p.n_clusters == 400, "se"].item() == pytest.approx(0.01)
```

- [ ] **Step 2: Run the tests.** `uv run pytest tests/unit/test_analysis_paired.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the three modules and the `compare.py` keyword. If `test_min_follow_up_matches_evidence_censoring` fails for a metric whose censoring is not a fixed threshold, for example survival, stop and report. Do not change the metric.
- [ ] **Step 4: Run the suite.** `uv run pytest -m "not hf" -q`. Expected: all pass, including `test_assess_stats.py`.
- [ ] **Step 5: Commit.** `feat(eval-pipeline): add paired differences, ranking-flip classification and power helpers`

### Task 12: The analysis notebook, the cases notebook and end-to-end test part 3

**Files:**
- Create: `evaluation/notebooks/analysis_v1.ipynb`, `evaluation/notebooks/cases.ipynb`, `evaluation/analyses/.gitkeep`.
- Modify: `tests/integration/test_notebooks.py`.

**Interfaces:**
- Consumes: Tasks 9–11.
- Produces:
  - **The analysis settings cell** is exactly design 6.7.1, with CI defaults:
    - `ANALYSIS_ID = "ci"` and `ANALYSIS_DIR = REPO / "outputs/ci/analysis" / ANALYSIS_ID`;
    - `SCORED_ROOT = REPO / "outputs/ci/drive/scored"` and `SELECT = {"scoring_version": "scoring_v1"}`;
    - `CONVENTIONAL = ["em_h1", "edit_f1"]` and `NOVEL = ["stable_f1_k3", "future_at_w", "durability", "rollback_at_h"]`;
    - `N_REPLICATES = 2000`;
    - `BREAKDOWNS = ["language", "context_length", "work_bin"]`;
    - every other value as in design 6.7.1.

    Each setting is commented with what to set for real use.
  - **The cases settings:** `SCORED_DIR` (the CI `ci_cap3` model folder, found with `scan_scored`), `DATASET_PATH`, `EXAMPLE_ID = "t1:3"`.
  - **Table columns:**

    | Table | Columns |
    |---|---|
    | `paired_differences.csv` | `label_a`, `label_b`, `metric_name`, `n_common`, `n_excluded_not_valid_a`, `n_excluded_not_valid_b`, `estimate_diff`, `lower`, `upper`, `undefined_share`, `status`, `reason`, `p`, `p_holm`, `resolved` |
    | `ranking_flips.csv` | `label_a`, `label_b`, `conventional`, `novel`, `delta_c`, `delta_n`, `resolved_c`, `resolved_n`, `point_flip`, `class`, `flip_support`, `delta_c_common_support`, `n_common_support`, `population_driven` |
    | `power_mde.csv` | `label_a`, `label_b`, `metric_name`, `se`, `mde_nominal`, `mde_bonferroni`, `power_at_sesoi`, `design_effect`, `design_effect_reason` |
    | `mde_projection.csv` | `label_a`, `label_b`, `metric_name`, `n_clusters`, `se`, `mde` |
    | `condition_intervals.csv` | `label`, `metric_name`, `estimate`, `lower`, `upper`, `undefined_share`, `status`, `reason` |

- [ ] **Step 1: Write the failing tests.** Extend the fixture to execute `analysis_v1.ipynb` with `{"N_REPLICATES = 2000": "N_REPLICATES = 200"}`, then `cases.ipynb`.

```python
TABLES = {"coverage", "population_counts", "pooled_scores", "breakdown_language", "breakdown_context_length",
          "breakdown_work_bin", "performance", "rankings", "condition_intervals", "paired_differences",
          "ranking_flips", "power_mde", "mde_projection"}
def test_analysis_outputs(ci_outputs):
    d = REPO / "outputs/ci/analysis/ci"
    assert {p.stem for p in (d / "tables").glob("*.csv")} == TABLES
    assert {"settings.json", "selection.csv", "metadata.json"} <= {p.name for p in d.iterdir()}
    assert any((d / "figures").glob("*.png"))
def test_identical_runs_differ_by_zero(ci_outputs):   # pair (ci_cap3, ci_cap3_2w): every defined estimate_diff, lower, upper == 0
def test_model_vs_baseline_em(ci_outputs):           # pair (ci_cap3, no_change), metric em_h1: estimate_diff == approx(1/9)
def test_flip_classes_and_unavailable_rows(ci_outputs):  # classes within the five; durability vs no_change row status "unavailable"
def test_analysis_outputs_hold_no_code(ci_outputs):
    lines = {l.strip() for t in load_trajectories(FIXTURE) for s in t.steps for l in s.files[0].content.splitlines()
             if len(l.strip()) >= 10}
    for f in (REPO / "outputs/ci/analysis/ci").rglob("*"):
        if f.is_file() and f.suffix in {".csv", ".json"}:
            text = f.read_text(encoding="utf-8")
            assert not [l for l in lines if l in text], f.name
```

- [ ] **Step 2: Run the tests.** `uv run pytest tests/integration/test_notebooks.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Invoke the `dataviz` skill**, then build `analysis_v1.ipynb`. Parts follow design 6.7.2–6.7.10, each opening with a plain-language markdown cell that cites `evaluation/methods/`:
  - **Part 1:** `scan_scored`.
  - **Part 2:** `select_scored`, `condition_labels`, then load examples, evidence and `metric_info` per label.
  - **Part 3:** `differing_fields` and `check_paired_comparable`.
  - **Part 4** (descriptive, with no intervals):
    - a coverage table (inline pandas over `generation_status` and `is_valid`);
    - `status_table` as `population_counts`;
    - `pooled_table`, with coverage joined in;
    - `pooled_common_support(evidence, info, NOVEL, CONVENTIONAL)`, saved as `pooled_common_support.csv` (`label`, `novel`, `conventional`, `n_support`, `value`, `numerator`, `denominator`, `n_eligible`, `reason`); a plot of it must show an unavailable value as unavailable, not 0;
    - histograms of example-level values for example-unit metrics;
    - `breakdown_table` per `BREAKDOWNS`;
    - a performance table (inline pandas over `batch_latency_s`, token counts and peak memory), with the note that latency is measured per batch;
    - `rank_table` and `kendall_tau_table`, labelled descriptive.
  - **Part 5:**
    - `labels = developer_labels`-style sorted union of `CLUSTER_UNIT` over the shared schedule;
    - `W = boot_weights(labels, N_REPLICATES, BOOTSTRAP_SEED)`, drawn once;
    - per-condition intervals through `nep_assess.stats.compare.estimate(..., cluster=CLUSTER_UNIT)`, each with `interval_status`.
  - **Part 6:**
    - a visible double loop over pairs × `CONVENTIONAL + NOVEL`: `paired_ids`, `oriented_paired_estimate`, `interval_status`, `bootstrap_p` (when defined);
    - keep the replicates in a dict keyed `(a, b, name)`;
    - `holm` over the defined p-values, and `resolved = p_holm < ALPHA`;
    - a forest plot of the oriented differences with intervals;
    - when the selected conditions differ in `context_cap`, the part's markdown states that early anchors get identical prompts in both arms, which dilutes the difference (design 7.3).
  - **Part 7:** a visible loop over pairs × conventional × novel, for every pair:
    - `point_flip`, `classify_flip`, `flip_support`;
    - `common_support_ids`, then `oriented_paired_estimate` of the conventional metric on `I_c ∩ E_n`;
    - `population_driven`.
  - **Part 8:**
    - `replicate_se`, `mde_row` with `family_size` = number of tests, power at `SESOI` when given;
    - `projected_mde` over `[n, 2n, 4n]`;
    - the design effect, from a second `oriented_paired_estimate` with `cluster="example_id"` and `boot_weights(example_ids, N_REPLICATES, BOOTSTRAP_SEED, 1)`, for ratio outputs only, otherwise None with a reason.
  - **Part 9:** `prepare_analysis_dir`, then write `settings.json` (an explicit dict of every setting), `selection.csv`, `metadata.json` (`collect_provenance` plus each selected scoring metadata), every table in `TABLES` and the figures.

  Then build `cases.ipynb`:
  - It shows, for one example, the current state, the prediction and the next state as `unified_diff_text`, and every metric's evidence rows for that example.
  - Its first markdown cell says its outputs contain code: never commit it executed.

  Clear the outputs of both notebooks.
- [ ] **Step 4: Run the tests.** `uv run pytest tests/integration/test_notebooks.py tests/unit/test_notebook_templates.py -q`. Expected: PASS.
- [ ] **Step 5: Commit.** `feat(eval-pipeline): add the analysis notebook with paired tests, ranking flips and power`

---

## Phase D: Documentation and verification

### Task 13: Documentation, CI and final verification

**Files:**
- Create: `evaluation/README.md`.
- Modify: `README.md`, `CONTRIBUTION.md`, `.github/workflows/ci.yml` (no change expected; confirm that `uv sync --python 3.11 --extra test` installs nbclient and ipykernel).

**Interfaces:** None.

- [ ] **Step 1: Write `evaluation/README.md`.** Sections:
  1. What each stage does and its boundary.
  2. Running inference on Colab: the settings, `RUN_ID`, resume, the `LOCK` message, T4 sizing (about 3B parameters at float16, 7B at 4-bit; the T4 has no bfloat16) and what quantization does to comparisons.
  3. The Drive layout (design 6.2).
  4. Scoring one run, and the no-change baseline.
  5. Running an analysis: copy `analysis_v1.ipynb` to `evaluation/analyses/<id>/analysis.ipynb`, set `ANALYSIS_DIR` to that folder, run it, then write `findings.md` in the `eda/README.md` format.
  6. Versioning rules (design 6.3).
  7. What may be committed, and what never (design 6.4).
  8. Manual Colab acceptance checklist (design 8):
     - float16 and 4-bit runs on a T4 on a small slice;
     - interrupt and resume, then confirm on Drive that no completed key was regenerated;
     - score, download, analyse locally.
  9. Known limitations (design 10).
- [ ] **Step 2: Update the top-level docs.** Replace the pipeline sections of `README.md` (How it works, Quick start, Running an evaluation, Output layout, Repository layout, Testing) with short versions that point to `evaluation/README.md`. In `CONTRIBUTION.md`, update the `notebooks/` and `configs/` rows, the analysis-step guidance, the notebook re-run instructions and the checklist line, so they point to `evaluation/`.
- [ ] **Step 3: Verify.** `uv run pytest -m "not hf" -q` gives all pass. `git grep -n "notebooks/0[123]\|configs/ci\|run_inference\|run_scoring" -- . ':!docs/superpowers'` gives no output.
- [ ] **Step 4: Commit.** `docs(eval-pipeline): document the evaluation area and point the repository docs to it`
- [ ] **Step 5: Report the manual Colab checklist as pending.** It needs the user's Colab and Drive, so the build cannot run it. List it in the final summary as not yet verified.

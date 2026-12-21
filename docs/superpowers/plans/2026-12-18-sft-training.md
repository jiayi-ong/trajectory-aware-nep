# SFT training pipeline — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** LoRA SFT of two ~1.5B code models on arm A (`y_1`) and arm B (durable next state) labels, run from notebooks on Colab or a GCP machine, with adapters that `nep_eval` scores.

**Architecture:** A new package `src/nep_train/` holds small tested step functions: labels, example rows, token encoding, the token-weighted loss (ported from entropy-rl), checkpoints, the run plan and the training loop. Four notebooks in `training/notebooks/` call them in order. `nep_eval` gains adapter loading and a fixed example list. Scoring reuses the existing inference and scoring notebooks, which `03_score` executes once per model.

**Tech Stack:** Python 3.11, torch 2.15, transformers 5.24, peft (new), pandas/pyarrow, nbclient 0.11, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-18-sft-training-target-design.md`. The GCP scripts have their own plan: `docs/superpowers/plans/2026-12-18-gcp-machine.md`.

## Global Constraints

- Branch `feat/fine-tuning`. Task 1 merges `feat/eval-pipeline` into it first.
- No `Co-Authored-By` trailer, and no line in any file saying who wrote or read it.
- No code text from the dataset or from model outputs in git. Example tables, run folders and scored folders live under the storage root, never in the repository.
- Nothing is chosen by test-split results. Only `03_score` reads the test split.
- Every random source is seeded from a recorded value: data order, LoRA initialisation, the validation draw and the scoring subset.
- Google-style docstrings in plain English, and type annotations on every signature. Functions ported from entropy-rl name their origin in the docstring, for example "Ported from entropy-rl `src/baselines_sft/sft.py` (Eq. E3.1)".
- **YAML gotcha:** write floats with a dot. PyYAML reads `1e-5` as a string and `1.0e-5` as a float, and `nep_eval.config` refuses a string where a float is expected.
- **uv in a new worktree:** `uv sync --link-mode=copy --cache-dir <fresh folder>`, because the shared cache fails on OneDrive hard links.
- **Tests:**
  - Modules that need torch start with `torch = pytest.importorskip("torch")` and `pytestmark = pytest.mark.torch`.
  - They use only `tests/unit/train_fixtures.py` models and tokenizers, with no downloads.
  - A test that downloads is marked `hf` and does not run in CI.
- **Notebooks:**
  - one settings cell first, then a Colab-only setup cell, then one markdown and one code cell per step;
  - committed without outputs;
  - executed with `PYTHONUTF8=1` on Windows.
- **Storage layout** (`nep_train.paths.FamilyPaths`), under `NEP_STORAGE_ROOT`:

  ```
  data/<export version>/             trajectories.jsonl, manifest.yaml, anchors.parquet
  <family>/examples/                 examples.parquet, exclusions.parquet, validation_ids.json, provenance.json
  <family>/runs/<run_id>/            run folders (§7 of the spec)
  <family>/decisions/                smoke.json, search_<arm>.json, budget.json
  <family>/runs_complete.json
  <family>/scoring/                  test_examples.json, scoring_plan.json, configs/, runs/, scored/, logs/
  <family>/scoring_complete.json
  ```

  Each run also has a local working copy under `NEP_LOCAL_ROOT/<family>/runs/<run_id>/`.

## Review Focus

1. **A resume after a session dies between a validation line and the next checkpoint.** Expected: the log lines after the checkpoint's step are dropped, and the run continues with no duplicate step in `metrics.jsonl` or `validation.jsonl`. Pinned by `test_resume_drops_log_lines_after_checkpoint` (Task 11).
2. **A label line equal to the prompt's fence.** Expected: the anchor is excluded as `round_trip` for both arms, never trained on. Pinned by `test_fence_line_in_label_is_excluded` (Task 5).
3. **An example whose B label equals `x`.** Expected: it trains with zero changed tokens and is counted in the label check. The validation changed-token NLL must not divide by zero when a batch has no changed tokens. Pinned by `test_validation_batch_without_changed_tokens` (Task 7).
4. **A family config edited between search and the main runs** (for example `gpu_hours` raised). Expected: budget settings are outside the run identity, so finished trials stay valid. A change to anything in the identity list refuses the resume. Pinned by `test_budget_change_keeps_identity` (Task 9).
5. **The deferred scoring settings left unset, or set but uncommitted.** Expected: `03_score` refuses to start and names the missing setting. Pinned by `test_require_settings_refuses_unset_and_uncommitted` (Task 14).

---

### Task 1: Merge the evaluation branch and add the package

**Files:**
- Merge: `feat/eval-pipeline` into `feat/fine-tuning`
- Modify: `pyproject.toml` (add `peft` to the `hf` extra; add the `torch` marker)
- Modify: `.github/workflows/ci.yml`
- Create: `src/nep_train/__init__.py` (a module docstring only)
- Create: `tests/unit/train_fixtures.py`
- Test: `tests/unit/test_train_fixtures.py`

**Interfaces:**
- Produces, in `tests/unit/train_fixtures.py`:
  - `tiny_tokenizer() -> transformers.PreTrainedTokenizerFast`: a byte-level BPE with vocabulary 400, trained in memory on the file contents of `tests/fixtures/trajectories.jsonl`. Pad token `<pad>`. Deterministic.
  - `tiny_model_dir(tmp_path: Path) -> Path`: saves a `LlamaForCausalLM` with hidden size 32, 2 layers, 4 heads and 2 KV heads, seeded with `torch.manual_seed(0)`, plus `tiny_tokenizer()`, to a folder that `from_pretrained` can load. Used as a local `model_id`.
  - `TINY_REVISION = "0" * 40`, a fake pin. Local folders ignore `revision`.

- [ ] **Step 1: Merge**

  Run `git merge --no-ff feat/eval-pipeline -m "merge feat/eval-pipeline into feat/fine-tuning"`. `git merge-tree` showed no conflicts on 2026-12-18.

- [ ] **Step 2: Sync and run the existing suite**

  Run `uv sync --link-mode=copy --cache-dir ../.uv-cache-ft --python 3.11 --extra test`, then `uv run pytest -m "not hf" -q`.

  Expected: all pass. This is the baseline.

- [ ] **Step 3: Add `peft` and the marker, then re-lock**

  - Add `peft` to the `hf` extra.
  - Add the marker `"torch: needs the hf extra (torch, transformers, peft); no downloads"`.
  - Run `uv lock`.

- [ ] **Step 4: Split CI into two jobs**

  - Job `test`: runs `uv run pytest -m "not hf and not torch" -v`.
  - New job `train`: runs `uv sync --python 3.11 --extra test --extra hf`, then `uv run pytest -m "torch and not hf" -v`.

- [ ] **Step 5: Write the fixture test**

  ```python
  def test_tiny_tokenizer_is_fast_and_deterministic() -> None:
      a, b = tiny_tokenizer(), tiny_tokenizer()
      assert a.is_fast and a.pad_token == "<pad>"
      text = "def f(x):\n    return x\n"
      assert a(text)["input_ids"] == b(text)["input_ids"]

  def test_tiny_model_dir_loads(tmp_path) -> None:
      folder = tiny_model_dir(tmp_path)
      model = transformers.AutoModelForCausalLM.from_pretrained(folder)
      assert model.config.num_hidden_layers == 2
  ```

- [ ] **Step 6: Implement the fixtures, then run the test**

  Run `uv sync --link-mode=copy --cache-dir ../.uv-cache-ft --python 3.11 --extra test --extra hf`, then `uv run pytest tests/unit/test_train_fixtures.py -v`.

  Expected: PASS.

- [ ] **Step 7: Commit**

  Run `git add -A && git commit -m "build(training): add nep_train package, peft and a CPU torch test job"`.

---

### Task 2: Adapter loading in `nep_eval` (spec §9)

**Files:**
- Create: `src/nep_eval/generators/adapter.py`
- Modify: `src/nep_eval/config.py` (`ModelConfig`)
- Modify: `src/nep_eval/inference/inputs.py` (`check_config`)
- Modify: `src/nep_eval/inference/fingerprint.py` (`fingerprint_inputs`)
- Modify: `src/nep_eval/generators/hf_causal.py`
- Test: `tests/unit/test_adapter.py`

**Interfaces:**
- Produces:
  - `adapter_sha256(folder: Path) -> str`: the SHA-256 of the canonical JSON of `{relative posix path: file sha256}` over every file in the folder. No torch import.
  - `ModelConfig.adapter_path: str | None = None` and `ModelConfig.adapter_sha256: str | None = None`.
- Consumed by: Task 11, which writes `final/adapter_sha256.txt` with this function, and Task 14, which puts both fields in per-model inference configs.

- [ ] **Step 1: Record today's fingerprint of the CI config**

  Compute `compute_fingerprint` for `evaluation/configs/inference/ci.yaml`, with its fixture shas and full schedule, as `inference.ipynb` does. Paste the hex value into the test as `CI_FINGERPRINT`.

- [ ] **Step 2: Write the failing tests**

  ```python
  def test_adapter_sha_ignores_file_order_and_sees_content(tmp_path): ...
      # two folders with the same files written in different order -> equal sha;
      # one byte changed -> different sha
  def test_check_config_refuses_half_set_adapter():
      # adapter_path without adapter_sha256 (and the reverse) -> ValueError naming both fields
  def test_check_config_refuses_adapter_with_quantization_or_dummy(): ...
  def test_existing_fingerprint_unchanged():
      assert compute_fingerprint(ci_config, ...) == CI_FINGERPRINT
  def test_adapter_sha_enters_fingerprint_and_path_does_not():
      # same sha with two different adapter_path values -> equal fingerprints;
      # different sha -> different fingerprints
  @pytest.mark.torch
  def test_generator_refuses_checksum_mismatch(tmp_path):
      # HFCausalGenerator(ModelConfig(... adapter_path=folder, adapter_sha256="0"*64), "cpu")
      # raises ValueError("adapter checksum mismatch ...") before any model download
  ```

- [ ] **Step 3: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_adapter.py -v`. Expected: FAIL (import error).

- [ ] **Step 4: Implement**

  - **`fingerprint_inputs`:** the model block drops `adapter_path` always, and drops `adapter_sha256` when it is None. The path differs between Colab and GCP; the sha is the identity. Existing fingerprints stay the same.
  - **`HFCausalGenerator.__init__`:**
    1. Check the adapter sha before loading the tokenizer.
    2. After loading the base model, run `PeftModel.from_pretrained(self.model, adapter_path).merge_and_unload()`. Import `peft` only on this path.
    3. `device_info()` adds `adapter_path` and `adapter_sha256`.

- [ ] **Step 5: Run the tests and confirm they pass**

  Run `uv run pytest tests/unit/test_adapter.py tests/unit/test_config.py tests/unit/test_hf_causal.py -m "not hf" -v`. Expected: PASS.

- [ ] **Step 6: Commit**

  Run `git commit -m "feat(nep_eval): load a checksum-pinned LoRA adapter on the base model"`.

---

### Task 3: Fixed example list in `nep_eval` (spec §9)

**Files:**
- Modify: `src/nep_eval/config.py` (`InferenceConfig.example_ids_path: str | None = None`, placed after `progress_interval_s`)
- Modify: `src/nep_eval/anchors.py`
- Modify: `src/nep_eval/inference/fingerprint.py`
- Modify: `src/nep_eval/inference/run_dir.py` (`fingerprint_for`)
- Modify: `evaluation/notebooks/inference.ipynb` (schedule step)
- Test: `tests/unit/test_anchors.py`, `tests/integration/test_notebooks.py`

**Interfaces:**
- Produces:
  - `load_example_ids(path: Path) -> list[str]`: a JSON list of strings. Raises `ValueError` on duplicates or non-strings.
  - `filter_schedule(schedule: list[ScheduledItem], example_ids: list[str]) -> list[ScheduledItem]`: keeps schedule order. Raises `ValueError` listing up to 10 IDs that are not in the schedule.
  - The fingerprint input `"example_ids_sha"` is the file's sha256, present only when the path is set.
- Consumed by: Task 14 (`03_score` writes the list and sets the path).

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_filter_schedule_keeps_order_and_refuses_unknown(): ...
  def test_load_example_ids_refuses_duplicates(tmp_path): ...
  def test_example_ids_sha_enters_fingerprint_only_when_set(): ...
  # integration (runs in the existing CI job):
  def test_inference_notebook_with_example_list(tmp_path):
      # config = ci.yaml + example_ids_path to a file holding ["t1:0", "t2:1", "t3:0"]
      # execute inference.ipynb with CONFIG_PATH and RUN_ID replaced
      # load_run(run_dir) schedule example_ids == the three IDs, in schedule order
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_anchors.py tests/integration/test_notebooks.py -k "example_list or filter_schedule or example_ids" -v`. Expected: FAIL.

- [ ] **Step 3: Implement**

  - **`inference.ipynb` schedule step:**
    - After `build_schedule`, if `config.example_ids_path` is set, filter the schedule and print how many keys were kept.
    - The existing count assertion applies to the unfiltered schedule.
    - `example_ids_path` is an absolute path and is not joined to `DATASET_ROOT`.
  - **`fingerprint_for`:** hashes the list file when the path is set.

- [ ] **Step 4: Run the whole non-hf suite**

  Run `uv run pytest -m "not hf and not torch" -q`. Expected: PASS. The existing notebook tests are unchanged.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(nep_eval): schedule only a fixed example list when one is given"`.

---

### Task 4: Durable labels (spec §5.1)

**Files:**
- Create: `src/nep_train/labels.py`
- Test: `tests/unit/test_labels.py`

**Interfaces:**
- Consumes: `nep_eval.diffs.extract_blocks`, `split_lines`, `Block`, `nep_eval.retention.is_present`.
- Produces:
  - `apply_blocks(current: str, blocks: list[Block], keep: list[bool]) -> str`
  - `@dataclass(frozen=True) class DurableLabel: text: str; n_blocks: int; n_kept: int`
  - `durable_label(current: str, futures: list[str], k: int) -> DurableLabel`: `futures[0]` is `y_1`, and `len(futures) >= k` is asserted. A block of `x → y_1` is kept when `is_present(block, current, futures[j])` holds for every `j` in `0..k-1`. The check at `j = 0` is asserted true, as the spec says it always is.
  - `changed_spans(current: str, label: str) -> list[tuple[int, int]]`: character spans in `label + "\n" + fence`, the target string, for the changed-token group of §5.5:
    - an `insert` or `replace` opcode gives the span of label lines `j1..j2`;
    - a `delete` gives `(s, s + 1)`, where `s` is the start of label line `j1`, or `len(label)` (the framing newline) when `j1` is past the last line.

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_identities_on_every_fixture_anchor():
      # for every trajectory in tests/fixtures/trajectories.jsonl and every anchor a < len-1:
      #   x, y1 = content(a), content(a+1); blocks = extract_blocks(x, y1)
      #   apply_blocks(x, blocks, [True]*n) == y1 and apply_blocks(x, blocks, [False]*n) == x
  def test_transient_insertion_dropped():
      lab = durable_label("a\nb\n", ["a\nX\nb\n", "a\nb\n"], k=2)
      assert (lab.text, lab.n_blocks, lab.n_kept) == ("a\nb\n", 1, 0)
  def test_transient_deletion_dropped():
      assert durable_label("a\nb\nc\n", ["a\nc\n", "a\nb\nc\n"], k=2).text == "a\nb\nc\n"
  def test_partial_loss_dropped():
      assert durable_label("a\n", ["a\nX\nY\n", "a\nX\n"], k=2).n_kept == 0
  def test_restoration_still_dropped():
      # present at y1, gone at y2, back at y3 -> dropped at k=3
      assert durable_label("a\n", ["a\nX\n", "a\n", "a\nX\n"], k=3).n_kept == 0
  def test_all_retained_equals_y1():
      assert durable_label("a\n", ["a\nX\n", "a\nX\nb\n"], k=2).text == "a\nX\n"
  def test_two_blocks_one_kept():
      # x="a\nb\nc\n", y1="A\nb\nC\n", y2="A\nb\nc\n" -> label "A\nb\nc\n", n_kept 1 of 2
  def test_changed_spans_cover_insert_and_deletion_positions():
      # label inserts "X\n" after "a\n": span (2, 4)
      # x="a\nb\nc\n", label="a\nc\n": span (2, 3), the first char of "c"
      # deletion of the last line: span (len(label), len(label) + 1)
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_labels.py -v`. Expected: FAIL (module missing).

- [ ] **Step 3: Implement `labels.py`**

  `apply_blocks` walks the lines of `current` in block order:
  - it copies untouched lines;
  - for a kept block, it writes the payload (nothing for a delete);
  - for a dropped block, it writes the original lines.

- [ ] **Step 4: Run the tests and confirm they pass**

  Run `uv run pytest tests/unit/test_labels.py -v`. Expected: PASS.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(training): build durable next-state labels from retained blocks"`.

---

### Task 5: Example rows and tables (spec §5.4, §6.2)

**Files:**
- Create: `src/nep_train/examples.py`
- Test: `tests/unit/test_examples.py`

**Interfaces:**
- Consumes:
  - `durable_label` and `changed_spans` (Task 4);
  - `nep_eval.prompts.get_prompt` and `ContextOverflow`;
  - `nep_eval.anchors.visible_steps` and `make_example_id`;
  - `nep_eval.parsing.parse_fenced_v1`;
  - `nep_eval.retention.RETENTION_VERSION`.
- Produces:
  - `@dataclass(frozen=True) class ExampleSettings: prompt: str; context_cap: int; max_input_tokens: int; max_new_tokens: int; label_window_k: int`
  - `settings_from(inference: InferenceConfig, label_window_k: int) -> ExampleSettings`: budgets come from the scoring inference config, as §5.4 requires.
  - `target_text(label: str, fence: str) -> str`: returns `label + "\n" + fence`.
  - `anchor_examples(trajectory: Trajectory, anchor_index: int, settings: ExampleSettings, count_tokens: Callable[[str], int], arms: tuple[str, ...]) -> tuple[list[dict], str | None]`:
    - returns one row per arm, or `([], reason)` with reason `"prompt_overflow"`, `"target_too_long"` or `"round_trip"`;
    - if any arm fails, the anchor gives no rows.
  - `build_example_table(trajectories: dict[str, Trajectory], anchors: pd.DataFrame, split: str, settings: ExampleSettings, count_tokens: Callable[[str], int], arms: tuple[str, ...], min_follow_up: int) -> tuple[pd.DataFrame, pd.DataFrame]`:
    - returns `(rows, exclusions)`;
    - an anchor whose `status_h1` … `status_h{min_follow_up}` columns are not all `"observed"` is excluded as `"follow_up"`; only columns for h ∈ {1, 2, 4, 8} exist, and the h values present up to `min_follow_up` are checked;
    - it asserts that the anchor's `split` equals the trajectory's.
  - `draw_ids(ids: list[str], n: int, seed: int) -> list[str]`: `numpy.random.default_rng(seed).choice(sorted(ids), n, replace=False)`, returned sorted.
- **Row columns** (§6.2 plus `changed_spans` and `fence`):
  - identity: `example_id`, `trajectory_id`, `developer_id`, `split`, `arm`;
  - text: `prompt_text`, `target_text`, `fence`, `label_sha256`;
  - sizes: `prompt_tokens`, `target_tokens`, `dropped_diffs`;
  - label facts: `n_blocks`, `n_kept`, `label_equals_next`, `label_equals_current`;
  - `changed_spans` (list of `[start, end]`);
  - `retention_version`.

  Arm A rows have `n_kept == n_blocks`.
- **Anchor columns read from `anchors.parquet`:** `trajectory_id`, `dpos` (the anchor index), `split`, `developer`, `status_h1`, `status_h2`, `status_h4`, `status_h8`.

- [ ] **Step 1: Write the failing tests**

  The tests use the CI fixture, `count_tokens = len`, and settings `("basic_diffs_v1", 3, 4096, 4096, 2)`.

  ```python
  def test_prompt_is_byte_identical_to_inference_render():
      # for each anchor: row.prompt_text == get_prompt("basic_diffs_v1").render(
      #     visible_steps(t, a, 3), t.language, 4096, len).text
  def test_target_round_trips_for_every_row():
      # parse_fenced_v1(row.target_text, row.fence).state == label text
  def test_fence_line_in_label_is_excluded():
      # trajectory x="a\n", y1="a\n```\n", y2=y1 -> ([], "round_trip")
  def test_target_too_long_excludes_both_arms():
      # max_new_tokens = len(target_A) - 1 -> ([], "target_too_long")
  def test_example_id_matches_nep_eval(): ...
  def test_follow_up_exclusion_counted():
      # anchors row with status_h2 = "censored_end_of_stream" -> exclusions has reason "follow_up"
  def test_draw_ids_deterministic_and_sorted(): ...
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_examples.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement `examples.py`**

- [ ] **Step 4: Run the tests and confirm they pass**

  Run `uv run pytest tests/unit/test_examples.py -v`. Expected: PASS.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(training): build per-arm example rows with the scoring budgets"`.

---

### Task 6: Token encoding and batches (spec §5.5, §5.7)

**Files:**
- Create: `src/nep_train/batches.py`
- Test: `tests/unit/test_batches.py` (torch)

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class EncodedExample: input_ids: list[int]; loss_mask: list[int]; changed_mask: list[int]`
  - `encode_example(tokenizer: PreTrainedTokenizerFast, prompt_text: str, target_text: str, changed_spans: list[tuple[int, int]]) -> EncodedExample`:
    - The prompt and the target are tokenised separately with `add_special_tokens=False`, and the target with `return_offsets_mapping=True`.
    - A target token is changed when its offsets overlap any span.
    - No EOS token is added (§5.7). The function asserts `tokenizer.is_fast`.
  - `make_batch(examples: list[EncodedExample], pad_token_id: int, device: torch.device) -> dict[str, torch.Tensor]`: right-padded, with keys `input_ids`, `attention_mask`, `loss_mask` and `changed_mask`. Ported from entropy-rl `action_batch`.
  - `split_step(examples: list[EncodedExample], microbatch: int) -> list[list[EncodedExample]]`: consecutive chunks, in order.

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_prompt_ids_match_generator_call():
      tok = tiny_tokenizer()
      enc = encode_example(tok, PROMPT, TARGET, [])
      gen_ids = tok([PROMPT], return_tensors="pt", padding=True, add_special_tokens=False)["input_ids"][0].tolist()
      assert enc.input_ids[:len(gen_ids)] == gen_ids        # the call HFCausalGenerator.generate makes
  def test_masks_partition_target_tokens():
      # sum(loss_mask) == len(target ids); changed_mask <= loss_mask elementwise; prompt positions 0 in both
  def test_deletion_position_is_changed():
      # x="a\nb\nc\n", label="a\nc\n": the token whose offsets cover the "c" of line 2 is changed
  def test_trim_stops_at_closing_fence():
      # ids = target ids + ids of "junk\n" ; trim_generated(ids, set(), "\n" + fence, PROMPT[-(len(fence)):],
      #   len(ids), tok.decode) -> decode(kept) == TARGET and reason == "stop_string"
  def test_make_batch_right_pads(): ...
  @pytest.mark.hf
  def test_prompt_token_count_matches_hf_generator():
      # HFCausalGenerator on hf-internal-testing/tiny-random-gpt2 (pinned commit, as test_hf_causal.py does):
      # generate([request]).prompt_token_count == len(prompt ids from encode_example with gen.tokenizer)
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_batches.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement `batches.py`**

- [ ] **Step 4: Run the tests and confirm they pass**

  Run `uv run pytest tests/unit/test_batches.py -m "not hf" -v`. Expected: PASS.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(training): encode prompt and target separately with changed-token masks"`.

---

### Task 7: The token-weighted loss (spec §5.5, §5.7, §8)

**Files:**
- Create: `src/nep_train/loss.py`
- Test: `tests/unit/test_loss.py` (torch)

**Interfaces:**
- Produces. These are ported from entropy-rl `src/baselines_sft/sft.py`, keeping its docstrings and Eq. E3.1:
  - `first_target_position(loss_mask: torch.Tensor) -> int | None`
  - `target_logprobs(model, batch: dict[str, torch.Tensor]) -> torch.Tensor`: uses `logits_to_keep`, as in the original.
  - `masked_nll(model, batch, mask_key: str = "loss_mask") -> tuple[torch.Tensor, int]`
  - `sft_step(model, optimizer, scaler: torch.amp.GradScaler, microbatches: list[dict], *, max_grad_norm: float, autocast_dtype: torch.dtype | None) -> dict[str, float]`:
    - **The change from entropy-rl:** autocast uses `autocast_dtype` and is disabled when it is None, which lets bf16 run without a scaler.
    - It raises `FloatingPointError` when a microbatch NLL is not finite.
    - It returns `train_nll`, `target_tokens`, `grad_norm`, `loss_scale` and `skipped`. `skipped` is 1.0 when the scaler lowered its scale during this step.
  - `validation_nll(model, batches: list[dict], *, autocast_dtype: torch.dtype | None) -> dict[str, float]`:
    - returns keys `changed`, `copied` and `all`, each a mean NLL per token over all batches;
    - `copied` uses the mask `loss_mask − changed_mask`;
    - it asserts at least one changed token across all batches. A batch on its own may have none.

- [ ] **Step 1: Write the failing tests**

  Use the tiny LoRA model on CPU in float32, with `autocast_dtype=None` and `GradScaler("cpu", enabled=False)`.

  ```python
  def test_update_independent_of_microbatching():
      # same 4 encoded examples; copy A: one microbatch of 4; copy B: two of 2; SGD(lr=0.1)
      # after sft_step, every trainable parameter: torch.allclose(a, b, atol=1e-6)
  def test_logprobs_zero_outside_target(): ...
  def test_validation_groups_recombine():
      # all == (changed * n_changed + copied * n_copied) / (n_changed + n_copied), within 1e-6
  def test_validation_batch_without_changed_tokens():
      # batches = [one batch with changed tokens, one with none] -> finite values, no error
  def test_non_finite_loss_raises(monkeypatch):
      # model forward returns NaN logits -> FloatingPointError
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_loss.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement `loss.py`**

- [ ] **Step 4: Run the tests and confirm they pass**

  Run `uv run pytest tests/unit/test_loss.py -v`. Expected: PASS.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(training): port the token-weighted SFT step with a per-precision autocast"`.

---

### Task 8: Family configs (spec §5.2, §5.6–§5.8)

**Files:**
- Create: `src/nep_train/config.py`
- Create: `training/configs/qwen.yaml`, `training/configs/deepseek.yaml`
- Create: `training/configs/inference_qwen.yaml`, `training/configs/inference_deepseek.yaml`
- Test: `tests/unit/test_family_config.py`

**Interfaces:**
- **`config.py`.** Frozen dataclasses, loaded with `nep_eval.config.load_config`:
  - `LoraSettings(rank, alpha, dropout, targets: list[str])`
  - `OptimizerSettings(betas: list[float], eps, weight_decay, max_grad_norm, warmup_steps: int)`
  - `SearchSettings(lr_grid: list[float], lr_extra, examples: int, tie_decimals: int)`
  - `BudgetSettings(gpu_hours, margin_hours, pass_cap: int)`
  - `FamilyConfig` fields:
    - `family`, `model_id`, `revision`, `tokenizer_id`, `tokenizer_revision`;
    - `precision` (`"bfloat16" | "float16" | "float32"`, where float32 is for CPU tests only) and `device`;
    - `export_dir` (relative to the storage root) and `scoring_inference_config` (repo-relative);
    - `label_window_k`, `arms`, `seeds`, `effective_batch`, `microbatch`;
    - `validation_anchors`, `validation_seed`, `validation_interval_examples`;
    - `checkpoint_interval_min`, `max_skipped_steps`, `plateau_rel`, `plateau_checks`;
    - `lora`, `optimizer`, `search`, `budget`.
  - `load_family(path: Path) -> FamilyConfig`: also asserts that `revision` and `tokenizer_revision` are 40-character hex.
- **Config values** (spec §5.2, §5.6, §5.7, §5.8):
  - `qwen.yaml`:
    - `Qwen/Qwen2.5-Coder-1.5B` at `df3ce67c0e24480f20468b6ef2894622d69eb73b`;
    - `bfloat16`, `gpu_hours: 24.0`.
  - `deepseek.yaml`:
    - `deepseek-ai/deepseek-coder-1.3b-base`, at the commit `huggingface_hub.HfApi().model_info("deepseek-ai/deepseek-coder-1.3b-base").sha` returns;
    - `float16`, `gpu_hours: 32.0`.
  - Shared:

    | Setting | Value |
    |---|---|
    | `margin_hours` | `2.5` |
    | `pass_cap` | `2` |
    | `lr_grid` | `[1.0e-5, 3.0e-5, 1.0e-4]` |
    | `lr_extra` | `3.0e-4` |
    | search `examples` | `2000` |
    | `tie_decimals` | `4` |
    | `seeds` | `[0, 1, 2]` |
    | `arms` | `[A, B]` |
    | `label_window_k` | `2` |
    | `effective_batch` | `16` |
    | LoRA | `16 / 32 / 0.0`, targets `[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]` |
    | `betas` | `[0.9, 0.999]` |
    | `eps` | `1.0e-8` |
    | `weight_decay` | `0.0` |
    | `max_grad_norm` | `1.0` |
    | `warmup_steps` | `30` |
    | validation | `500`, seed `0`, interval `1000` |
    | `checkpoint_interval_min` | `20.0` |
    | `max_skipped_steps` | `50` |
    | plateau | `0.01` / `3` |
    | `microbatch` | `4`, a placeholder; the builder resets it after the smoke test |

  - Each config carries a comment with the model-card facts of §5.2: context length, license and grouped-query attention.
  - `inference_<family>.yaml`: a valid `InferenceConfig` for the base model:
    - `split: test`, `prompt: basic_diffs_v1`;
    - `context_cap: 3`, `max_input_tokens: 4096`, `max_new_tokens: 1024`;
    - greedy decoding, the family's precision, `devices: ["cuda:0"]`;
    - `condition_id: <family>-base`.

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_family_configs_load_and_share_budgets():
      for f in ("qwen", "deepseek"):
          cfg = load_family(REPO / f"training/configs/{f}.yaml")
          inf = load_config(REPO / cfg.scoring_inference_config, InferenceConfig)
          assert (inf.context_cap, inf.max_input_tokens, inf.max_new_tokens) == (3, 4096, 1024)
          assert inf.model.precision == cfg.precision and inf.model.revision == cfg.revision
  def test_lr_grid_values_are_floats(): ...                 # guards the YAML gotcha
  def test_families_differ_only_in_model_precision_and_hours():
      # asdict of both configs, minus family, model and tokenizer fields, precision, gpu_hours,
      # microbatch and scoring_inference_config -> equal (spec 2: arms match within and across families)
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_family_config.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement `config.py` and write the four YAML files**

- [ ] **Step 4: Run the tests and confirm they pass**

  Run `uv run pytest tests/unit/test_family_config.py -v`. Expected: PASS.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(training): typed family configs and per-family scoring inference configs"`.

---

### Task 9: Run files, checkpoints and identity (spec §7)

**Files:**
- Create: `src/nep_train/artifacts.py`, ported from entropy-rl `src/integration/artifacts.py`. It also takes `rng_state` and `restore_rng` from `src/rl_pipeline/trainer.py`.
- Create: `src/nep_train/checkpoint.py`
- Create: `src/nep_train/paths.py`
- Test: `tests/unit/test_checkpoint.py` (torch)

**Interfaces:**
- **`artifacts.py`:**
  - `write_json(path, value)`, `append_json(path, value)`, `load_json(path)`;
  - `fingerprint(value) -> str`, `file_hash(path) -> str`;
  - `mark_checkpoint(path)`, `is_complete_checkpoint(path) -> bool`, `latest_checkpoint(root) -> Path | None`;
  - `copy_run(source: Path, destination: Path) -> None`: the backup branch of `publish_run`, with verified copies, skipping incomplete checkpoints;
  - `rng_state() -> dict`, `restore_rng(state: dict) -> None`.
- **`paths.py`:**
  - `@dataclass(frozen=True) class FamilyPaths: storage_root: Path; local_root: Path; family: str`;
  - properties: `examples_dir`, `runs_dir`, `local_runs_dir`, `decisions_dir`, `scoring_dir`, `runs_complete`, `scoring_complete`, laid out as in Global Constraints.
- **`checkpoint.py`:**
  - `@dataclass class TrainState: step: int; examples_seen: int; skipped_steps: int; elapsed_seconds: float; budget_examples: int`
  - `save_checkpoint(run_dir: Path, model, optimizer, scaler, state: TrainState) -> Path`:
    - writes `checkpoint-<step>/` holding `adapter/` (`save_pretrained`), `optimizer.pt`, `scaler.pt`, `rng.pt` and `state.json`;
    - writes `complete.json` last;
    - then keeps only the newest 2 complete checkpoints.
  - `load_checkpoint(path: Path, model, optimizer, scaler) -> TrainState`: loads the adapter weights into the existing PEFT model with `set_peft_model_state_dict`, then the optimizer, scaler and RNG states.
  - `IDENTITY_FIELDS`:
    - in the family config: `model_id`, `revision`, `tokenizer_id`, `tokenizer_revision`, `precision`, `label_window_k`, `effective_batch`, `lora`, `optimizer`, `validation_anchors`, `validation_seed`, `validation_interval_examples`;
    - in the run spec: `arm`, `seed`, `lr`.
    - Left out: budget settings, `microbatch` (the loss does not depend on it), `device`, `run_id` and `budget_examples`.
  - `run_identity(identity_config: dict, table_sha256: str, order_sha256: str, commit: str) -> str`
  - `check_identity(run_dir: Path, identity: str, precision: str) -> None`:
    - raises `RunIdentityError` naming `precision` first when the saved precision differs;
    - otherwise raises naming the identity hashes.
  - `append_segment(run_dir: Path, environment: dict) -> None`: `environment.json` is a list, and each session appends one entry with its platform, GPU and commit.
  - `truncate_log(path: Path, max_step: int) -> int`: drops `.jsonl` lines whose `step > max_step` and returns how many were dropped.

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_latest_checkpoint_skips_incomplete(tmp_path): ...      # newest has no complete.json -> previous returned
  def test_tampered_checkpoint_is_not_complete(tmp_path): ...
  def test_save_keeps_two_newest(tmp_path): ...                  # after 3 saves, 2 folders remain
  def test_save_load_round_trip_restores_weights_and_rng(tmp_path): ...
  def test_precision_mismatch_named(tmp_path): ...               # RunIdentityError message contains "precision"
  def test_identity_mismatch_refused(tmp_path): ...
  def test_budget_change_keeps_identity():
      # identity_config from two family configs differing only in budget.gpu_hours -> equal run_identity
  def test_copy_run_skips_incomplete_checkpoint_and_verifies(tmp_path): ...
  def test_truncate_log_drops_later_steps(tmp_path): ...
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_checkpoint.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement the three modules**

- [ ] **Step 4: Run the tests and confirm they pass**

  Run `uv run pytest tests/unit/test_checkpoint.py -v`. Expected: PASS.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(training): checkpoints marked complete last, run identity and verified copies"`.

---

### Task 10: Search, budget, plateau and the run plan (spec §5.6, §5.8, §5.9)

**Files:**
- Create: `src/nep_train/plan.py`
- Test: `tests/unit/test_plan.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class RunSpec: run_id: str; family: str; arm: str; seed: int; lr: float; budget_examples: int; continues_from: str | None = None`
  - `trial_id(family: str, arm: str, lr: float) -> str`: for example `"qwen-A-s0-lr1e-05"`, using `f"{lr:.0e}"`.
  - `main_id(family: str, arm: str, seed: int) -> str`: for example `"qwen-B-s2"`.
  - `@dataclass(frozen=True) class SearchDecision: arm: str; nll: dict[str, float]; winner: float | None; extra_trial: float | None`
  - `pick_winner(arm: str, changed_nll: dict[float, float], grid: list[float], lr_extra: float, tie_decimals: int) -> SearchDecision`:
    - NLLs are compared after `round(v, tie_decimals)`, and ties go to the lower learning rate.
    - If the winner is `max(grid)` and `lr_extra` has not been run, the result is `winner=None` with `extra_trial=lr_extra`.
    - Once `lr_extra` is in `changed_nll`, the winner is chosen over all four.
  - `budget_examples(gpu_hours: float, hours_used: float, margin_hours: float, examples_per_hour: float, n_runs: int, n_anchors: int, pass_cap: int, effective_batch: int, minimum: int) -> int`:
    - computes `min(floor((gpu_hours − hours_used − margin_hours) × examples_per_hour ÷ n_runs), pass_cap × n_anchors)`, rounded down to a multiple of `effective_batch`;
    - raises `ValueError` when the result is below `minimum`, which is the search's examples.
  - `plateaued(changed_nll_history: list[float], rel: float, checks: int) -> bool`: true when `len(history) > checks` and `min(history[-checks:]) > (1 − rel) × min(history[:-checks])`. **[My call]** It compares the best of the last three checks with the best before them, so one noisy check cannot decide it.
  - `search_trials(family: str, arms: list[str], grid: list[float], extra: dict[str, float | None], examples: int) -> list[RunSpec]`: arm A's trials, then arm B's.
  - `main_runs(family: str, arms: list[str], seeds: list[int], winners: dict[str, float], budget: int) -> list[RunSpec]`: in seed order, with both arms of a seed together. Each seed-0 spec has `continues_from = trial_id(family, arm, winners[arm])`.

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_winner_lowest_nll(): assert pick_winner("A", {1e-5: 0.9, 3e-5: 0.8, 1e-4: 0.85}, GRID, 3e-4, 4).winner == 3e-5
  def test_tie_goes_to_lower_lr(): assert pick_winner("A", {1e-5: 0.80001, 3e-5: 0.80004, 1e-4: 0.9}, GRID, 3e-4, 4).winner == 1e-5
  def test_edge_asks_for_extra_trial():
      d = pick_winner("A", {1e-5: 0.9, 3e-5: 0.8, 1e-4: 0.7}, GRID, 3e-4, 4)
      assert (d.winner, d.extra_trial) == (None, 3e-4)
  def test_extra_trial_decides(): assert pick_winner("A", {...,  3e-4: 0.75}, GRID, 3e-4, 4).winner == 1e-4
  def test_budget_cap_binds():   # L4 estimate of spec 5.8
      assert budget_examples(24, 2.2, 2.5, 9000, 6, 11515, 2, 16, 2000) == 23024
  def test_budget_formula_binds():  # T4 with 24 h
      assert budget_examples(24, 3.5, 2.5, 5400, 6, 11515, 2, 16, 2000) == 16192
  def test_budget_below_minimum_raises(): ...
  def test_plateau(): assert plateaued([1.0, .9, .8, .799, .798, .797], 0.01, 3) and not plateaued([1.0, .9, .8, .7], 0.01, 3)
  def test_run_ids_and_seed0_continuation(): ...
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_plan.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement `plan.py`**

- [ ] **Step 4: Run the tests and confirm they pass**

  Run `uv run pytest tests/unit/test_plan.py -v`. Expected: PASS.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(training): mechanical search decision, budget E, plateau flag and run plan"`.

---

### Task 11: Data order and the training loop (spec §5.4, §5.7, §7, §8)

**Files:**
- Create: `src/nep_train/train.py`
- Test: `tests/unit/test_train.py` (torch)

**Interfaces:**
- Consumes: `EncodedExample`, `encode_example`, `make_batch` and `split_step` (Task 6); `sft_step` and `validation_nll` (Task 7); `FamilyConfig` (Task 8); `artifacts`, `checkpoint` and `FamilyPaths` (Task 9); `RunSpec` and `plateaued` (Task 10); `nep_eval.generators.adapter.adapter_sha256`.
- Produces:
  - `data_order(anchor_ids: list[str], seed: int, passes: int) -> dict`:
    - returns `{"seed", "passes", "pass_seeds", "anchor_ids"}`;
    - pass 0 uses `default_rng(seed).permutation(sorted(ids))`, and pass p ≥ 1 uses `default_rng([seed, p])`;
    - `passes` is always `pass_cap`, so `order.json` does not depend on E.
  - `lr_at(step: int, lr: float, warmup_steps: int) -> float`: returns `lr * min(1, (step + 1) / warmup_steps)`.
  - `train_run(spec: RunSpec, family: FamilyConfig, rows: dict[str, dict], validation_rows: list[dict], make_model: Callable[[int], torch.nn.Module], tokenizer, paths: FamilyPaths, table_sha256: str, commit: str, environment: dict, *, stop_after_steps: int | None = None, clock: Callable[[], float] = time.monotonic) -> str`:
    - `rows` maps example ID to that arm's row;
    - it returns `"finished"` or `"stopped"`.
- **Behaviour of `train_run`, in order:**
  1. **Continuation.** If `spec.continues_from` is set and the run has no folder in storage, it copies the trial's storage folder to the new run ID without `final/` and `finished.json`.
  2. **Resume.** If the run has a storage folder, it is copied to the local folder. Then `check_identity` runs, `latest_checkpoint` is loaded, and `truncate_log` is applied to `metrics.jsonl` and `validation.jsonl`. Otherwise it writes `config.json` and `order.json` and builds the model with `make_model(spec.seed)`.
  3. **Steps.** `steps = spec.budget_examples // family.effective_batch`. Step `s` reads order positions `[16s, 16s + 16)` and splits them into microbatches with `split_step`.
  4. **Logging.** Each step appends one line to `metrics.jsonl`:
     - `step`, `first_position`, `train_nll`, `grad_norm`, `loss_scale`, `skipped`, `lr`;
     - `examples_seen`, `target_tokens`, `step_seconds`, `tokens_per_second`;
     - `peak_allocated_gb`, `peak_reserved_gb`.
  5. **Overflow.** It raises `RuntimeError` when `skipped_steps > family.max_skipped_steps`.
  6. **Validation.** Every `validation_interval_examples`, and at the end, it appends `{step, examples_seen, changed, copied, all}` to `validation.jsonl`.
  7. **Checkpoints.** One is saved when `clock() − last ≥ checkpoint_interval_min × 60`, at `stop_after_steps`, and at the end. Each is followed by `copy_run(local, storage)`.
  8. **The end.** It writes `final/adapter/`, `final/adapter_sha256.txt` and `finished.json` (`steps`, `examples_seen`, `elapsed_seconds`, `plateaued`, `skipped_steps`), then runs `copy_run`.

- [ ] **Step 1: Write the failing tests**

  Use the tiny model on CPU with `effective_batch = 4`, `microbatch = 2` and 12 fixture rows per arm.

  ```python
  def test_data_order_passes_and_determinism(): ...       # pass 1 != pass 0 order; same seed -> same dict
  def test_interrupted_run_is_bitwise_identical(tmp_path):
      # run X: budget 24 uninterrupted; run Y: stop_after_steps=3, delete local folder, call again
      # every tensor in final/adapter of X and Y: torch.equal
  def test_resume_drops_log_lines_after_checkpoint(tmp_path):
      # stop at step 3; append a fake validation line with step 5; resume -> no duplicate steps
  def test_continuation_starts_at_trial_end(tmp_path):
      # trial budget 8 (2 steps); main run continues_from=trial, budget 16 -> its first new metrics line
      # has first_position == 8; identity unchanged; trial folder untouched
  def test_skipped_step_threshold_stops(monkeypatch, tmp_path): ...
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_train.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement `train.py`**

  - The optimizer is `AdamW` over trainable parameters, with the family's betas, eps and weight decay.
  - The learning rate is set on the param groups before each step from `lr_at`.
  - `finished.json`'s `plateaued` comes from `nep_train.plan.plateaued` over the run's changed-token NLL history.

- [ ] **Step 4: Run the tests and confirm they pass**

  Run `uv run pytest tests/unit/test_train.py -v`. Expected: PASS.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(training): resumable training loop over a saved data order"`.

---

### Task 12: Model loading and the smoke test (spec §5.7, §8)

**Files:**
- Create: `src/nep_train/model.py`
- Create: `src/nep_train/measure.py`, ported from entropy-rl `src/rl_pipeline/measure.py`: `time_call`, `reset_peak_memory`, `peak_memory_gb`, `kv_cache_bytes`, `lora_trainable_parameters`
- Create: `src/nep_train/smoke.py`
- Test: `tests/unit/test_smoke.py` (torch)

**Interfaces:**
- **`model.py`:**
  - `precision_settings(precision: str) -> tuple[torch.dtype | None, bool]`: maps float32 to `(None, False)`, bfloat16 to `(torch.bfloat16, False)` and float16 to `(torch.float16, True)`.
  - `load_tokenizer(family: FamilyConfig) -> PreTrainedTokenizerFast`: if there is no pad token, it uses EOS.
  - `make_model_factory(family: FamilyConfig) -> Callable[[int], torch.nn.Module]`:
    - each call loads the base model from the local Hugging Face cache, in the precision's dtype (fp32 for float32), with gradient checkpointing on. A copy in memory would double GPU memory, and a reload costs seconds per run;
    - it then runs `torch.manual_seed(seed)` and `get_peft_model`, with r, alpha, dropout and target modules from the config;
    - the adapters stay fp32.
- **`smoke.py`.** `smoke_test(family, make_model, tokenizer, rows, validation_rows, paths, *, measure_steps: int) -> dict`. Its keys:
  - `longest_example_finite`;
  - `peak_reserved_gb` and `gpu_total_gb`;
  - `train_seconds_per_example` and `validation_seconds_per_example`;
  - `examples_per_hour`, equal to `3600 / (train_s + validation_s × validation_anchors / validation_interval_examples)`;
  - `stop_resume_ok` (a 2-step run, stopped, local folder deleted, resumed for 1 step);
  - `kv_cache_gb_per_sequence` (Eq. E1.3 at `max_input_tokens + max_new_tokens`);
  - `lora_parameters`;
  - `elapsed_hours`.

  It raises `AssertionError` when the longest example gives a non-finite loss or `peak_reserved_gb > 0.9 × gpu_total_gb`.

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_smoke_test_on_tiny_model(tmp_path):              # local tiny model folder, float32, cpu
      out = smoke_test(...); assert out["stop_resume_ok"] and out["examples_per_hour"] > 0
  def test_lora_seed_changes_init_only_by_seed(): ...       # same seed -> equal adapter tensors; other seed -> different
  def test_precision_settings(): ...
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_smoke.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement the three modules**

- [ ] **Step 4: Run the tests and confirm they pass**

  Run `uv run pytest tests/unit/test_smoke.py -v`. Expected: PASS.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(training): LoRA model factory and the smoke test"`.

---

### Task 13: Notebooks `00_prepare_data` and `01_label_check` (spec §5.4, §5.5, §5.12)

**Files:**
- Create: `src/nep_train/label_check.py`
- Create: `training/notebooks/00_prepare_data.ipynb`, `training/notebooks/01_label_check.ipynb`
- Create: `tests/integration/training_export.py`
- Test: `tests/unit/test_label_check.py`, `tests/integration/test_training_notebooks.py` (torch)

**Interfaces:**
- **`label_check.py`:**
  - `block_outcome(block: Block, anchor: str, state: str) -> str`: returns `"unchanged"`, `"undone"`, `"partly_kept"` or `"replaced"`. It is ported from `loss_type` and `restored` in the pilot script `label_headroom.py`, with the names of §5.12:
    - present gives `unchanged`;
    - the site is back to the anchor gives `undone`;
    - some line effects kept gives `partly_kept`;
    - none kept gives `replaced`.
  - `label_shares(table: pd.DataFrame) -> dict[str, float]`: returns `differs` (the share of arm B rows with `label_equals_next == False`), `unchanged_file` (B rows with `label_equals_current`) and `blocks_dropped`.
  - `stop_rule(shares: dict[str, float], min_differs: float = 0.10, max_unchanged: float = 0.25) -> list[str]`: returns the violated conditions by name, `"no_contrast"` or `"mostly_abstention"`. An empty list means go.
- **`training_export.py`.** `write_training_export(folder: Path) -> Path` builds a small export from the CI fixture:
  - copies of its trajectories, relabelled to splits `train`, `validation` and `test`;
  - a matching `anchors.parquet`, whose `status_h<h>` is `"observed"` when `anchor + h < n_steps` and `"censored_end_of_stream"` otherwise;
  - at least 12 train anchors, 3 validation anchors and 3 test anchors with `y_2` observed.
- **`00_prepare_data` settings cell:**
  - `STORAGE_ROOT` and `FAMILY`, from `NEP_STORAGE_ROOT` and `NEP_FAMILY`, with the Colab defaults `/content/drive/MyDrive/capstone_project/training` and `"qwen"`;
  - `FAMILY_CONFIG`;
  - `TOKENIZER_PATH = None` (None means the family's pinned tokenizer; tests give a local folder).

  Its steps:
  1. load the config and the export;
  2. build the train and validation tables for arms A and B with `min_follow_up = 2`;
  3. draw `validation_anchors` with `draw_ids`;
  4. write `examples.parquet` (train rows plus the drawn validation rows), `exclusions.parquet`, `validation_ids.json` and `provenance.json`;
  5. show the exclusion counts by reason and split, plus `dropped_diffs`.

  `provenance.json` holds:
  - the export version and the manifest sha;
  - `RETENTION_VERSION`;
  - the tokenizer ID and revision;
  - the table sha256;
  - the commit;
  - the counts.
- **`01_label_check`.** It reads the train rows only, and shows:
  - the shares;
  - the block outcomes at `y_2`;
  - step size (`line_work(y_1, y_2)`) as a median and the share under 10 lines;
  - the oracle scores of `y_1` and the B label on anchors observed at h = 4. These use `nep_eval.scoring.inputs.build_metric_inputs` and `METRICS` with `edit_f1`, `stable_f1` at k = 2, 3 and 4, and `future_at_w`.

  The last cell prints `stop_rule` and raises when it is non-empty.

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_block_outcomes_on_fixtures(): ...   # one fixture per outcome
  def test_stop_rule_thresholds():
      assert stop_rule({"differs": 0.09, "unchanged_file": 0.1}) == ["no_contrast"]
      assert stop_rule({"differs": 0.5, "unchanged_file": 0.26}) == ["mostly_abstention"]
      assert stop_rule({"differs": 0.10, "unchanged_file": 0.25}) == []
  # integration, torch:
  def test_prepare_and_label_check_notebooks(tmp_path):
      # export = write_training_export(tmp/storage/data/ci); tokenizer folder = tiny_model_dir(tmp)
      # family config = qwen.yaml with model/tokenizer -> tiny folder, export_dir -> data/ci, validation_anchors 3
      # execute 00 with STORAGE_ROOT/FAMILY_CONFIG/TOKENIZER_PATH replaced -> examples.parquet has arms A and B
      #   for the same example_ids, and validation rows == validation_ids.json
      # execute 01 with the same storage; the stop rule cell may raise on the tiny export, so the test
      #   replaces STOP_RULE_RAISES = True with False and checks the shares cell output exists
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_label_check.py tests/integration/test_training_notebooks.py -k "label_check or prepare" -v`. Expected: FAIL.

- [ ] **Step 3: Implement the module and both notebooks**

  Extend `test_committed_notebooks_have_no_outputs` to `training/notebooks`.

- [ ] **Step 4: Run the tests and confirm they pass**

  Run `uv run pytest tests/unit/test_label_check.py tests/integration/test_training_notebooks.py tests/unit/test_notebook_templates.py -v`. Expected: PASS.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(training): data preparation and label check notebooks"`.

---

### Task 14: Notebook `02_train`, scoring helpers and `03_score` (spec §5.6–§5.10, §6.1)

**Files:**
- Create: `training/notebooks/02_train.ipynb`, `training/notebooks/03_score.ipynb`
- Create: `src/nep_train/scoring.py`
- Create: `src/nep_train/run_notebook.py`
- Create: `training/configs/scoring.yaml`, `training/configs/scoring_metrics.yaml`
- Create: `training/README.md`
- Create: `training/decisions/.gitkeep`
- Test: `tests/unit/test_scoring_plan.py`, `tests/integration/test_training_notebooks.py` (torch)

**Interfaces:**
- **`run_notebook.py`:**
  - `execute(path: Path, out_path: Path, replacements: dict[str, str] | None = None, cwd: Path | None = None, timeout_s: int | None = None) -> None`:
    - same contract as `tests/integration/notebooks.execute_notebook`: each replacement key must occur exactly once in the first code cell;
    - it always writes the executed copy to `out_path`, also when a cell raises, and then re-raises;
    - the kernel cwd defaults to the notebook's folder;
    - it runs with `PYTHONUTF8=1`.
  - `python -m nep_train.run_notebook <in> <out>` is the entry point the GCP plan's `run_job.sh` calls. It exits 1 on a cell error.
- **`scoring.py`:**
  - `@dataclass(frozen=True) class ScoringSettings` fields:
    - `primary_trajectory_metric: str | None`
    - `primary_end_state_metric: str | None`
    - `min_follow_up: int | None`
    - `subset_rule: str | None` (`"uniform"` or `"per_developer"`)
    - `hours_budget: float` (`12.0`)
    - `spare: float` (`0.15`)
    - `timing_examples: int` (`100`)
    - `on_overflow: str` (`"stop"` or `"subset"`, default `"stop"`)
  - `require_settings(settings: ScoringSettings, settings_path: Path, repo: Path) -> str`:
    - raises `ValueError` naming each setting that is None;
    - raises `ValueError` if `git status --porcelain <path>` is non-empty;
    - refuses a trajectory metric among `durability`, `survival`, `rollback_at_h`, `line_burden` and `lead` (§5.10);
    - returns the commit.
  - `test_example_ids(trajectories, anchors, settings: ExampleSettings, count_tokens, min_follow_up: int) -> list[str]`: `build_example_table` on the test split with `arms=("A",)`.
  - `@dataclass(frozen=True) class ScoredModel: name: str; adapter_path: str | None; adapter_sha256: str | None`
  - `scoring_models(family: FamilyConfig, paths: FamilyPaths) -> list[ScoredModel]`:
    - returns `base`, then each main run of a seed whose both arms have `finished.json`, in plan order;
    - an incomplete pair is left out and printed (§5.9);
    - the sha is read from `final/adapter_sha256.txt` and re-checked with `adapter_sha256`.
  - `projected_hours(seconds_per_example: float, n_examples: int, n_models: int, spare: float) -> float`: `seconds × n × models × (1 + spare) / 3600`.
  - `draw_subset(example_ids: list[str], developer_of: dict[str, str], n: int, rule: str, seed: int) -> list[str]`:
    - `uniform` is a simple random sample;
    - `per_developer` draws round-robin over developers in shuffled order, from each developer's shuffled anchors, so every developer appears once `n ≥ developers`;
    - **[My call]** these are the two rules the deferred setting chooses between;
    - the result is sorted.
  - `model_config(base: InferenceConfig, model: ScoredModel, example_ids_path: Path, family: str) -> InferenceConfig`: `apply_overrides` with `condition_id = f"{family}-{model.name}"`, the adapter fields and `example_ids_path`.
- **`02_train` cells, in order:**
  1. Settings, read from env vars as in `00`, plus `NEP_LOCAL_ROOT` (default `/content/nep_local`).
  2. Colab setup.
  3. Config and provenance (`commit`, `environment` with `platform` from `"google.colab" in sys.modules` or `NEP_PLATFORM`).
  4. Example table: it checks the sha against `provenance.json`.
  5. Smoke test: skipped if `decisions/smoke.json` exists.
  6. Search trials: train each unfinished trial in `search_trials(...)`.
  7. Search decision: `pick_winner` per arm, writing `decisions/search_<arm>.json`. If an extra trial is asked for, train it here and decide again.
  8. Budget E: `hours_used` is the smoke test's `elapsed_hours` plus the trials' `elapsed_seconds`. It writes `decisions/budget.json` with every input of the formula.
  9. Main runs: train each unfinished run in `main_runs(...)`.
  10. Summary table: run, steps, final changed NLL, plateaued.
  11. Write `runs_complete.json`.

  Each training cell creates a fresh model through the factory and deletes the previous one first. `CI_STOP_AFTER_STEPS = None` is a test-only setting passed to `train_run`. When a run returns `"stopped"`, the cell raises `RuntimeError("stopped after CI_STOP_AFTER_STEPS")`, so nothing later runs on an unfinished run.
- **`03_score` cells:**
  1. Settings.
  2. Setup.
  3. `require_settings`, which records the commit.
  4. Test example list: it writes `scoring/test_examples.json`, or verifies an existing copy is identical.
  5. Models.
  6. Timing: it runs inference for `base` on the first `timing_examples` IDs as run `<family>-timing`. It reads seconds per example from that run's `sessions.jsonl` and `projected_hours`, and writes `scoring/scoring_plan.json`.
     - If the time does not fit, `on_overflow: stop` raises, with the two options of §5.10 in the message; `subset` draws once.
  7. Per model not yet scored:
     - writes its config to `scoring/configs/<name>.yaml`;
     - executes `evaluation/notebooks/inference.ipynb`, then `scoring_v1.ipynb`, with `run_notebook.execute`. The executed copies go to `scoring/logs/`.
  8. Writes `scoring_complete.json`.

  **Replacements** in the evaluation notebooks' settings cells. They are exact strings, so drift fails loudly:
  - `IN_COLAB = "google.colab" in sys.modules` becomes `IN_COLAB = False`;
  - the `DRIVE_ROOT` line in the `else` branch is set to `scoring/`;
  - `CONFIG_PATH`, `DATASET_ROOT`, `OPERATOR` and `RUN_ID` (`<family>-<name>`) are set;
  - for scoring, `RUN_ID`, `SCORING_CONFIG_PATH` (`training/configs/scoring_metrics.yaml`) and `DATASET_PATH` are set.
- **`scoring.yaml`:** all four deferred settings are `null`. The rest takes the defaults above.
- **`scoring_metrics.yaml`:** a copy of `evaluation/configs/scoring/example.yaml`, plus `stable_f1` at k = 2 and k = 4, so the manipulation check and the preferred metric exist.

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_require_settings_refuses_unset_and_uncommitted(tmp_path): ...
  def test_require_settings_refuses_conditional_metric(): ...
  def test_projected_hours(): assert projected_hours(2.0, 1592, 7, 0.15) == pytest.approx(2.0*1592*7*1.15/3600)
  def test_draw_subset_per_developer_covers_all_developers(): ...
  def test_scoring_models_drops_incomplete_pair(tmp_path): ...
  def test_run_notebook_saves_copy_on_error(tmp_path): ...
  # integration, torch, after the Task 13 test's storage:
  def test_train_notebook_end_to_end(tmp_path):
      # tiny family config: float32, cpu, effective_batch 4, microbatch 2, lr_grid [1.0e-3, 3.0e-3, 1.0e-2],
      #   search examples 8, gpu_hours/margin so that E = 16, validation interval 8
      # execute 02 once with CI_STOP_AFTER_STEPS = 1 -> CellExecutionError "stopped after CI_STOP_AFTER_STEPS";
      #   runs_complete.json absent
      # execute 02 again with None -> runs_complete.json present; six main runs with finished.json;
      #   decisions/search_A.json, search_B.json, budget.json exist; seed-0 runs continued their trial
  def test_score_notebook_end_to_end(tmp_path):
      # scoring.yaml copy with the four settings set (committed check bypassed by pointing settings_path
      #   at a file in a temporary git repo); inference config: tiny local model, cpu, float32, max_new_tokens 16
      # execute 03 -> seven scored folders; scoring_complete.json; each run's run_config adapter sha matches
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_scoring_plan.py tests/integration/test_training_notebooks.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement the modules, configs and notebooks**

  `training/README.md` covers:
  - the run order: `00` → `01` → stop rule → GPU test run → `02` → copy decisions to `training/decisions/<family>/` and commit → set and commit `scoring.yaml` → `03`;
  - resuming;
  - where files live;
  - the GCP route, pointing to `training/gcp/`.

- [ ] **Step 4: Run all tests**

  Run `uv run pytest -m "not hf" -q`. Expected: PASS.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(training): train and score notebooks, scoring plan and notebook runner"`.

---

## Verified only on a GPU (the GPU test run of spec §8, not in CI)

- `make_model_factory` from the pinned Hub revisions, in fp16 on a T4 and bf16 on an L4.
- The smoke test's memory gate and throughput, and setting `microbatch` in each family config.
- That `logits_to_keep` and gradient checkpointing work together with PEFT on both families.

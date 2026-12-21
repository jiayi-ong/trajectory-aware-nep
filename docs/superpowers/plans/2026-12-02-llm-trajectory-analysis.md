# LLM-assisted trajectory analysis (v1): implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a self-contained module that validates raw DECODE data, samples trajectories, computes deterministic measurements, labels each sampled trajectory with one schema-constrained Claude call (made concurrently), and consolidates aggregate findings into a committable results folder with a report notebook.

**Architecture:** The reusable code lives in a new package, `src/nep_traj_analysis/`. Each pipeline step is a small module, and `stages.py` composes them into three stages (`prepare`, `annotate`, `synthesize`). A thin CLI, `llm-trajectory-analysis/scripts/run.py`, runs one stage at a time. Every run writes two folders named by `run_id`:
- `outputs/llm-trajectory-analysis/<run_id>/`: raw outputs, gitignored;
- `llm-trajectory-analysis/results/<run_id>/`: aggregate outputs that may be committed.

**Tech stack:** Python 3.11, pandas and pyarrow (Parquet), numpy, rapidfuzz, PyYAML, `anthropic` 2.x (optional extra `llm`), and pytest. The plan reuses `nep_eval.config`, `nep_eval.diffs`, `nep_eval.store`, `nep_eval.parsing.fence_for` and `nep_eval.provenance`.

**Spec:** [`docs/superpowers/specs/2026-12-02-llm-trajectory-analysis-design.md`](../specs/2026-12-02-llm-trajectory-analysis-design.md) ("the design"). Requirements: [`docs/llm-assisted-trajectory-analysis.md`](../../llm-assisted-trajectory-analysis.md). Read both before starting. Section numbers below, such as "design 6.4", refer to the design.

## Global constraints

- Python `>=3.11,<3.12`. Code lives in `src/nep_traj_analysis/`. The area folder is `llm-trajectory-analysis/`. `nep_eval` is **not** modified.
- `anthropic` is installed through the optional extra `llm`. Only `request.py` imports it at module level. `stages.py` imports `request` inside the annotate and synthesize functions, so `prepare` runs without the extra.
- **Config:** every field is present in `example.yaml`, and there are no implicit defaults. Relative paths resolve against the repository root (`nep_eval.provenance.REPO_DIR`).
- **Text and paths:** all text I/O uses `encoding="utf-8"`, text files are written with `newline="\n"`, and only `pathlib` is used.
- **Raw data:** raw columns are never modified, and parsed values go into new columns. No row is ever dropped from a trajectory's sequence.
- **Prompts never contain** timestamps, gaps, computed measures, `user_id` or `model` (design decision 7).
- **Request parameters:** requests send no `thinking` field, no sampling parameters and no `fallbacks`. Example config: `model: claude-opus-5-5`, `effort: high`.
- **Errors:** HTTP 400, 401, 403 and 404 stop the run. Malformed answers are recorded and never resampled.
- **Prompt folders:** a released prompt folder is never edited. A change gets a new name.
- **Results folder:** it holds aggregate tables only. `run_files.assert_aggregate_only` enforces this at write time.
- **Tests:** they run with no network. Expected values are derived by hand.
- **CI command:** `uv run pytest -m "not hf and not llm"`. Lint: `uv run --with ruff ruff check --select F src tests` must report nothing.
- **Commits:** Conventional Commits with scope `llm-trajectory-analysis`, on branch `feat/llm-trajectory-analysis`.

## Review focus

These are the inputs most likely to bite in practice that the design does not spell out. Each line is pinned by a test in the task named in brackets.

1. **Real timestamps are pandas `datetime64[ns, UTC]` or ISO strings with offsets**, not epoch integers. Expected: they are detected, parsed consistently, and recorded in `columns.csv`; nothing is silently misordered. [Task 3: `test_tz_aware_inputs`]
2. **Parquet columns come back with nulls (`None`) in string and bool columns.** Expected: validation flags the nulls instead of raising `TypeError`. [Task 4: `test_parquet_nulls_are_flagged_not_crashing`]
3. **No trajectory gets a valid response** (all fail, or the cost cap is hit first). Expected: `synthesize` still writes the coverage and validation tables, shares come out as NaN rather than raising `ZeroDivisionError`, and the report sections read "unknown". [Task 13: `test_statistics_with_no_ok_groups`; Task 14: `test_cross_report_without_synthesis`]
4. **Schema-valid but impossible JSON:** a reference to `S10` in a 5-snapshot trajectory, a duplicated or missing `T<i>`, a phase whose end comes before its start, or an unknown `O<k>`. Expected: `invalid_output`, with the reasons listed. [Task 10]
5. **`annotate` is re-run after it has finished, or after a prompt file changed.** Expected: no new calls and identical tables on the re-run, and an error naming the hash mismatch when the prompt changed. [Task 12: `test_annotate_rerun_is_noop`, `test_annotate_refuses_changed_prompt`]

---

## File map

| File | Responsibility |
|---|---|
| `src/nep_traj_analysis/__init__.py` | Package marker, with a one-line docstring |
| `.../config.py` | Config dataclasses and `load_analysis_config` |
| `.../run_files.py` | Path resolution, the two run folders, `file_key`, metadata, logging, the aggregate-only guard |
| `.../decode.py` | Loading the Parquet set, parsing timestamps and booleans, ordering rows, `Trajectory` objects |
| `.../validation.py` | Validation rules, the column profile, flags and summary |
| `.../sampling.py` | Strata, eligibility, allocation, sampling |
| `.../measures.py` | Candidate formatting rules; group, snapshot and transition tables |
| `.../prompts.py` | Prompt catalog, newline normalization, hashing, rendering |
| `.../prompts/trajectory_v1/{system.md,user.md,schema.json}` | The trajectory prompt |
| `.../prompts/synthesis_v1/{system.md,user.md,schema.json}` | The synthesis prompt |
| `.../request.py` | Request parameters, the client, one streamed call, statuses, cost |
| `.../runner.py` | Thread pool, append-only records, resume, cost cap, progress, Ctrl+C |
| `.../annotations.py` | Reference checks and flattening of LLM JSON into five tables |
| `.../reports.py` | The Markdown table helper and the per-trajectory report |
| `.../statistics.py` | Cross-trajectory aggregate tables |
| `.../synthesis.py` | Trajectory summaries, the synthesis prompt, the cross-trajectory report, `load_run_results` |
| `.../stages.py` | `run_prepare`, `run_annotate`, `run_synthesize` |
| `llm-trajectory-analysis/{README.md, configs/example.yaml, scripts/run.py, notebooks/run_report.ipynb, results/.gitkeep, findings/.gitkeep}` | The committed area |
| `tests/unit/traj_helpers.py` | Shared builders: a DECODE row, a Parquet fixture, a fake client, fake responses |
| `tests/unit/test_traj_<module>.py` | One test file per module |
| `tests/integration/test_traj_pipeline.py` | All three stages end to end, with the fake client |
| `tests/integration/test_traj_llm_smoke.py` | Real-API smoke test (`llm` marker, opt-in) |
| Modify: `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml`, `README.md`, `CONTRIBUTION.md` | Dependency extra, package data, pytest marker, CI matrix, documentation rows |

Two modules are not in the design's layout. They are additions:
- **`stages.py`** keeps the CLI thin and lets the stages be tested.
- **`statistics.py`** separates the aggregate tables from the synthesis call, so neither file does two jobs.

---

### Task 1: Scaffold, config and CI

**Files:**
- Create: `src/nep_traj_analysis/__init__.py`, `src/nep_traj_analysis/config.py`, `llm-trajectory-analysis/configs/example.yaml`, `llm-trajectory-analysis/results/.gitkeep`, `llm-trajectory-analysis/findings/.gitkeep`
- Modify: `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml`
- Test: `tests/unit/test_traj_config.py`

**Interfaces:**
- Produces, in `config.py`:
  - `SamplingConfig(sampling_seed: int, coverage_ratio: float, min_snapshots: int, max_trajectory_chars: int, strata_edges: list[int], min_per_stratum: int)`
  - `Prices(input: float, output: float, cache_write: float, cache_read: float)`
  - `LlmConfig(model: str, effort: str, max_tokens: int, concurrency: int, sdk_max_retries: int, max_attempts: int, timeout_s: float, max_cost_usd: float, progress_interval_s: float, trajectory_prompt: str, synthesis_prompt: str, prices_usd_per_mtok: Prices, prices_source: str)`
  - `TrajectoryAnalysisConfig(run_id: str, description: str, dataset_dir: str, output_root: str, results_root: str, sampling: SamplingConfig, llm: LlmConfig)`

  All four are frozen dataclasses with no defaults.
  - `load_analysis_config(path: Path) -> TrajectoryAnalysisConfig`
  - `ConfigError`, re-exported from `nep_eval.config`
  - `EFFORTS = ("low", "medium", "high", "xhigh", "max")`
  - `RESUME_IGNORED_FIELDS = ("description", "llm.concurrency", "llm.max_cost_usd", "llm.progress_interval_s")`

- [ ] **Step 1: Add dependencies, package data, marker and CI.**
  - Run `uv add --optional llm anthropic`.
  - In `pyproject.toml`, add `[tool.setuptools.package-data]` with `nep_traj_analysis = ["prompts/*/*"]`.
  - Append to the pytest markers: `"llm: calls the real Claude API; opt-in with NEP_LLM_SMOKE=1; not run in CI"`.
  - In `ci.yml`, add `strategy.matrix.os: [ubuntu-latest, macos-latest]` and `runs-on: ${{ matrix.os }}`. Change the install command to `uv sync --python 3.11 --extra test --extra llm`, and the test command to `uv run pytest -m "not hf and not llm" -v`.
- [ ] **Step 2: Write the failing tests**

```python
REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "llm-trajectory-analysis/configs/example.yaml"

def test_example_config_loads() -> None:
    config = load_analysis_config(EXAMPLE)
    assert config.sampling.coverage_ratio == 0.02
    assert config.sampling.strata_edges == [2, 4, 9, 22]
    assert config.sampling.min_snapshots == 2 and config.sampling.max_trajectory_chars == 80000
    assert config.llm.model == "claude-opus-5-5" and config.llm.effort == "high"

def test_output_root_ignored_results_root_not(tmp_path) -> None:
    raw = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    ignored = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert f"{Path(raw['output_root']).parts[0]}/" in ignored
    assert f"{Path(raw['results_root']).parts[0]}/" not in ignored

@pytest.mark.parametrize("path, value", [
    (("sampling", "strata_edges"), [3, 4, 9, 22]),   # first edge != min_snapshots
    (("sampling", "strata_edges"), [2, 9, 4]),       # not strictly increasing
    (("sampling", "coverage_ratio"), 0.0),
    (("sampling", "coverage_ratio"), 1.5),
    (("llm", "concurrency"), 0),
    (("llm", "effort"), "extreme"),
])
def test_invalid_values_raise(tmp_path, path, value) -> None:
    # copy example.yaml, set the nested key, write to tmp_path, load
    with pytest.raises(ConfigError):
        load_analysis_config(written)

def test_unknown_key_raises(tmp_path) -> None: ...  # add "extra: 1" at top level → ConfigError
```

- [ ] **Step 3: Run and confirm failure.** `uv run pytest tests/unit/test_traj_config.py -v` → ImportError.
- [ ] **Step 4: Implement `config.py` and write `example.yaml`.** Copy `example.yaml` verbatim from design 6.2, replacing `<date>` with the date you read the pricing page. `load_analysis_config` calls `nep_eval.config.load_config`, then checks four things, raising `ConfigError` with the field name: the first strata edge equals `min_snapshots`, the edges strictly increase, `0 < coverage_ratio <= 1` and `concurrency >= 1`, and `effort` is in `EFFORTS`.
- [ ] **Step 5: Run the tests.** `uv run pytest tests/unit/test_traj_config.py -v` → PASS. Also run the full CI command: the existing suite must still pass.
- [ ] **Step 6: Commit.** `feat(llm-trajectory-analysis): add package scaffold, config and macOS CI`

---

### Task 2: Run files, metadata and logging

**Files:** Create `src/nep_traj_analysis/run_files.py`. Test: `tests/unit/test_traj_run_files.py`.

**Interfaces:**
- Consumes: `TrajectoryAnalysisConfig`, `RESUME_IGNORED_FIELDS` (Task 1), `nep_eval.provenance.REPO_DIR` and `collect_provenance`.
- Produces:
  - `resolve(path_text: str) -> Path`: an absolute path is returned unchanged; a relative path becomes `REPO_DIR / path_text`.
  - `RunPaths(raw_dir: Path, results_dir: Path)`, a frozen dataclass. `run_paths(config) -> RunPaths` builds `resolve(output_root)/run_id` and `resolve(results_root)/run_id`.
  - `file_key(group_id: str) -> str` returns `"g_" + sha256(group_id.encode("utf-8")).hexdigest()[:16]`.
  - `write_text(path: Path, text: str) -> None`: creates parent folders, writes UTF-8 with `newline="\n"`.
  - `write_csv(path: Path, df: pd.DataFrame) -> None`: UTF-8, `index=False`, `lineterminator="\n"`.
  - `build_metadata(config, dataset: dict, versions: dict) -> dict` returns the keys `run_id`, `description`, `created_utc`, `config` (`dataclasses.asdict`), `provenance` (`collect_provenance(REPO_DIR)` plus an `anthropic_version` key, read with `importlib.metadata` and None if missing), `dataset`, `versions` and `stages: {}`.
  - `write_metadata(paths: RunPaths, metadata: dict) -> None` writes the same YAML to `run_metadata.yaml` in both folders.
  - `read_metadata(paths: RunPaths) -> dict` reads the raw copy.
  - `set_stage(paths, stage: str, section: dict) -> None` reads, sets `stages[stage] = section`, and writes both copies.
  - `check_resume_config(saved_config: dict, config) -> None` raises `ValueError` listing every differing dotted key, ignoring `RESUME_IGNORED_FIELDS`.
  - `setup_logging(raw_dir: Path) -> logging.Logger` returns the logger `"nep_traj_analysis"`, with a console handler and `raw_dir/"run.log"` (UTF-8). The format is `"%(asctime)s %(levelname)s %(message)s"`. Repeated calls do not duplicate handlers.
  - `DENYLIST_COLUMNS` and `assert_aggregate_only(df: pd.DataFrame, name: str) -> None`.
    - `DENYLIST_COLUMNS` is a literal frozenset: `{"user_id", "rationale", "formatting_note", "evidence", "snapshot_id", "transition_id", "edit_completion_id", "source_row", "edit_full_file", "edit_full_snippet", "edit_snippet", "outcome", "outcome_snippet", "outcome_full_snippet", "outcome_full_file"}`. Do not import `decode`, which would create a cycle. `group_id` is allowed (design 6.11).
    - `assert_aggregate_only` also rejects any column ending in `_description`. It raises `ValueError` naming the table and the column.

- [ ] **Step 1: Write the failing tests**

```python
def test_file_key_is_safe_and_stable() -> None:
    key = file_key("a/b:c CON")
    assert key == "g_" + hashlib.sha256("a/b:c CON".encode("utf-8")).hexdigest()[:16]
    assert re.fullmatch(r"g_[0-9a-f]{16}", key)

def test_metadata_identical_in_both_folders(tmp_path) -> None:
    paths = RunPaths(tmp_path / "raw", tmp_path / "res")
    write_metadata(paths, {"run_id": "r", "stages": {}})
    set_stage(paths, "prepare", {"n_groups": 3})
    a = (paths.raw_dir / "run_metadata.yaml").read_bytes()
    assert a == (paths.results_dir / "run_metadata.yaml").read_bytes()
    assert read_metadata(paths)["stages"]["prepare"] == {"n_groups": 3}

def test_check_resume_config_ignores_allowed_fields() -> None:
    # saved = asdict(config); change concurrency + description → no error
    # change llm.model → ValueError whose message contains "llm.model"

def test_assert_aggregate_only() -> None:
    assert_aggregate_only(pd.DataFrame({"tag": ["x"], "n": [1]}), "ok")       # no error
    for bad in ["rationale", "user_id", "transition_id", "relation_description", "edit_full_file"]:
        with pytest.raises(ValueError, match=bad):
            assert_aggregate_only(pd.DataFrame({bad: [1]}), "t")

def test_write_text_uses_lf(tmp_path) -> None:
    write_text(tmp_path / "x.md", "a\nb\n")
    assert (tmp_path / "x.md").read_bytes() == b"a\nb\n"
```

- [ ] **Step 2: Run them.** They fail with ImportError.
- [ ] **Step 3: Implement `run_files.py`** with the interfaces above.
- [ ] **Step 4: Run them.** `uv run pytest tests/unit/test_traj_run_files.py -v` → PASS.
- [ ] **Step 5: Commit.** `feat(llm-trajectory-analysis): add run folders, metadata and logging`

---

### Task 3: Loading DECODE and forming trajectories

**Files:** Create `src/nep_traj_analysis/decode.py` and `tests/unit/traj_helpers.py`. Test: `tests/unit/test_traj_decode.py`.

**Interfaces:**
- Consumes: `run_files.file_key`.
- Produces:
  - `REQUIRED_COLUMNS`, the 14 field names from the analysis spec's table, in its order.
  - `TIMESTAMP_REPRS = ("epoch_s", "epoch_ms", "datetime_naive", "datetime_tz", "string_naive", "string_tz", "mixed", "empty")`.
  - `class MixedTimestampError(ValueError)`.
  - `load_dataset(dataset_dir: Path) -> tuple[pd.DataFrame, dict]`:
    - reads every `*.parquet` file, sorted by name, and concatenates them;
    - adds `source_file` (the file name) and `source_row` (the 0-based row within that file);
    - raises `FileNotFoundError` when there are no files, and `ValueError` listing any missing required columns;
    - returns `dataset = {"dir": str, "version": sha256 of "name:sha\n" lines, "files": [{"name", "sha256", "rows"}]}`.
  - `detect_timestamp_repr(values: pd.Series) -> str` ignores nulls.
    - Numbers: values below `1e11` are `epoch_s`, values from `1e11` up to `1e14` are `epoch_ms`, and anything else, or a mix, is `mixed`.
    - A `datetime64` dtype is `datetime_tz` or `datetime_naive`.
    - A string is zone-aware when it ends in `Z` or a `±HH:MM` or `±HHMM` offset. All aware gives `string_tz`, none gives `string_naive`, and a mix of the two, or of strings and numbers, gives `mixed`.
    - An all-null column is `empty`.
  - `parse_timestamps(values: pd.Series, repr_: str) -> pd.Series` returns naive `datetime64[ns]`. Epoch values and zone-aware values are converted to UTC and then made naive. Naive strings are kept as they are. Values that fail to parse become `NaT`.
  - `parse_bool(values: pd.Series) -> pd.Series`, of object dtype. `True`, `"true"`, `"True"` and `1` map to `True`; `False`, `"false"`, `"False"` and `0` map to `False`; anything else, including null, maps to `None`.
  - `add_parsed_columns(df) -> tuple[pd.DataFrame, dict[str, str]]` adds `edit_ts_parsed`, `outcome_ts_parsed` and `is_outcome_parsed`, and returns `{"edit_timestamp": repr, "outcome_timestamp": repr}`. It raises `MixedTimestampError`, naming the column and listing its representation counts, when either column is `mixed`.
  - `order_rows(df, valid_group: pd.Series) -> pd.DataFrame` keeps only the rows where `valid_group` is true. It sorts by (`outcome_completion_id`, `edit_ts_parsed`, `edit_completion_id`) with `NaT` last, and adds `snapshot_index`, an int counting from 0 within each group.
  - `Snapshot(snapshot_id: str, edit_completion_id: str, is_ai_completion: bool | None, edit_full_file: str, edit_snippet: str | None, outcome_variant_id: str | None)` and `Trajectory(group_id: str, file_key: str, snapshots: tuple[Snapshot, ...], outcome_variants: tuple[tuple[str, str], ...], ambiguous_pairs: tuple[tuple[str, str], ...])`. Both are frozen. **Neither has a timestamp field**, by design.
  - `outcome_variant_ids(texts: list[str | None]) -> list[str | None]` numbers distinct non-null values `O1`, `O2`, … in order of first appearance. A null stays `None`.
  - `build_trajectory(group_rows: pd.DataFrame) -> Trajectory` takes the rows of one group, already ordered. `ambiguous_pairs` lists consecutive snapshots with equal `edit_ts_parsed`.
- `traj_helpers.py` provides:
  - `decode_row(**overrides) -> dict`: a complete valid row with fake IDs;
  - `write_parquet(dir: Path, name: str, rows: list[dict]) -> Path`, which writes through pyarrow;
  - `traj_rows(group_id, files: list[str], start: int = 1_700_000_000) -> list[dict]`: one row per file text, with timestamps `start`, `start + 60`, and so on.

- [ ] **Step 1: Write the failing tests**

```python
def test_load_sorted_files_and_locators(tmp_path) -> None:
    write_parquet(tmp_path, "b.parquet", [decode_row(edit_completion_id="e3")])
    write_parquet(tmp_path, "a.parquet", [decode_row(edit_completion_id="e1"), decode_row(edit_completion_id="e2")])
    df, info = load_dataset(tmp_path)
    assert list(df["edit_completion_id"]) == ["e1", "e2", "e3"]
    assert list(df["source_file"]) == ["a.parquet", "a.parquet", "b.parquet"]
    assert list(df["source_row"]) == [0, 1, 0]
    assert [f["name"] for f in info["files"]] == ["a.parquet", "b.parquet"]

def test_missing_column_raises(tmp_path) -> None: ...   # drop "edit_snippet" → ValueError mentioning it

@pytest.mark.parametrize("values, expected", [
    ([1_700_000_000, 1_700_000_060], "epoch_s"),
    ([1_700_000_000_000, 1_700_000_060_000], "epoch_ms"),
    ([1_700_000_000, 1_700_000_000_000], "mixed"),
    (["2024-01-01T10:00:00", "2024-01-01T10:01:00"], "string_naive"),
    (["2024-01-01T10:00:00Z", "2024-01-01T10:01:00+08:00"], "string_tz"),
    (["2024-01-01T10:00:00Z", "2024-01-01T10:01:00"], "mixed"),
    ([None, None], "empty"),
])
def test_detect_timestamp_repr(values, expected) -> None: ...

def test_tz_aware_inputs() -> None:  # review focus 1
    s = pd.Series(pd.to_datetime(["2024-01-01T10:00:00Z", "2024-01-01T10:01:00Z"], utc=True))
    assert detect_timestamp_repr(s) == "datetime_tz"
    parsed = parse_timestamps(s, "datetime_tz")
    assert parsed.dt.tz is None and parsed.iloc[0] == pd.Timestamp("2024-01-01 10:00:00")
    off = pd.Series(["2024-01-01T18:00:00+08:00"])
    assert parse_timestamps(off, "string_tz").iloc[0] == pd.Timestamp("2024-01-01 10:00:00")

def test_parse_bool() -> None:
    out = parse_bool(pd.Series([True, "false", 1, 0, "True", None, "yes"], dtype=object))
    assert list(out) == [True, False, True, False, True, None, None]

def test_order_rows_ties_broken_by_edit_id_and_ambiguous_pairs() -> None:
    rows = [decode_row(outcome_completion_id="g", edit_completion_id="e2", edit_timestamp=5),
            decode_row(outcome_completion_id="g", edit_completion_id="e1", edit_timestamp=5),
            decode_row(outcome_completion_id="g", edit_completion_id="e0", edit_timestamp=9)]
    # → ordered e1, e2, e0; snapshot_index 0,1,2; build_trajectory(...).ambiguous_pairs == (("S0","S1"),)

def test_outcome_variant_ids() -> None:
    assert outcome_variant_ids(["x", "y", None, "x"]) == ["O1", "O2", None, "O1"]

def test_mixed_timestamps_stop(tmp_path) -> None: ...  # add_parsed_columns raises MixedTimestampError
```

- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement `decode.py` and `traj_helpers.py`.** Hash files with `hashlib.sha256` over their bytes.
- [ ] **Step 4: Run them.** `uv run pytest tests/unit/test_traj_decode.py -v` → PASS.
- [ ] **Step 5: Commit.** `feat(llm-trajectory-analysis): load DECODE parquet set and form trajectories`

---

### Task 4: Data validation

**Files:** Create `src/nep_traj_analysis/validation.py`. Test: `tests/unit/test_traj_validation.py`.

**Interfaces:**
- Consumes: `decode.REQUIRED_COLUMNS`. The output of `decode.add_parsed_columns`: the frame and the representations.
- Produces:
  - `VALIDATION_VERSION = "validation_v1"`
  - `MISSING_PLACEHOLDERS = ("None", "none", "null", "NULL", "nan", "NaN", "N/A", "n/a")`
  - `CODE_FIELDS = ("edit_full_file", "edit_full_snippet", "edit_snippet", "outcome", "outcome_snippet", "outcome_full_snippet", "outcome_full_file")`
  - `Rule(rule_id, scope, severity, treatment, description)`, frozen, and `RULES: tuple[Rule, ...]`: the 16 rules of design 6.4, in table order, with its scope, severity and treatment strings exactly as written there.
  - `FLAG_COLUMNS = ("rule_id", "severity", "scope", "group_id", "edit_completion_id", "source_file", "source_row", "field", "evidence", "recommended_treatment")`
  - `SUMMARY_COLUMNS = ("population", "rule_id", "severity", "description", "denominator_kind", "denominator", "n_affected", "rate")`
  - `is_missing_id(values: pd.Series) -> pd.Series`: true for null, empty after stripping, or a placeholder.
  - `column_profile(df: pd.DataFrame, reprs: dict[str, str]) -> pd.DataFrame` has the columns `column`, `dtype`, `n_null`, `n_empty`, `n_placeholder`, `timestamp_repr` and `n_parse_failures`. Parse failures are non-null raw values whose parsed value is `NaT`.
  - `validate(df: pd.DataFrame) -> pd.DataFrame` takes the frame after `add_parsed_columns` and returns flags with exactly `FLAG_COLUMNS`. Row rules produce one flag per affected row. Group rules produce one flag per affected group, with `edit_completion_id` empty. `V_SYNTAX_NOT_CHECKED` produces one dataset flag.
  - `summarize(flags: pd.DataFrame, n_rows: int, n_groups: int, population: str) -> pd.DataFrame` returns one row per rule in `RULES`, including rules with `n_affected = 0`.
    - The denominator kind is `rows` for row rules, `groups` for group rules, and `dataset` (denominator 1) for dataset rules.
    - `n_affected` counts distinct affected rows, or distinct groups.
    - `rate = n_affected / denominator`, and NaN when the denominator is 0.

**Rule notes**
- **`V_ID_CONFLICT` and `V_ID_DUPLICATE`:** rows that share an `edit_completion_id` within one group are compared on every `REQUIRED_COLUMNS` field.
- **Snippet rules:** they skip null snippets, and an empty snippet counts as contained.
- **Evidence text:** it never includes a code field's value. Use, for example, `"edit_snippet not found in edit_full_file"`.

- [ ] **Step 1: Write the failing tests.** Use one helper that builds a frame from `decode_row` dicts and runs `add_parsed_columns`.

```python
@pytest.mark.parametrize("rule_id, rows", [
    ("V_ID_MISSING", [decode_row(edit_completion_id="null")]),
    ("V_TS_UNPARSEABLE", [decode_row(edit_timestamp="not a time"), decode_row(edit_timestamp="2024-01-01T00:00:00")]),
    ("V_CODE_MISSING", [decode_row(edit_full_file=None)]),
    ("V_BOOL_UNPARSEABLE", [decode_row(is_outcome="yes")]),
    ("V_ID_CONFLICT", [decode_row(edit_completion_id="e"), decode_row(edit_completion_id="e", edit_full_file="other")]),
    ("V_ID_DUPLICATE", [decode_row(edit_completion_id="e"), decode_row(edit_completion_id="e")]),
    ("V_ID_CROSS_GROUP", [decode_row(outcome_completion_id="g1", edit_completion_id="e"), decode_row(outcome_completion_id="g2", edit_completion_id="e")]),
    ("V_TS_TIE", [decode_row(edit_completion_id="a", edit_timestamp=5), decode_row(edit_completion_id="b", edit_timestamp=5)]),
    ("V_META_USER", [decode_row(edit_completion_id="a", user_id="u1"), decode_row(edit_completion_id="b", user_id="u2")]),
    ("V_META_MODEL", [decode_row(edit_completion_id="a", model="m1"), decode_row(edit_completion_id="b", model="m2")]),
    ("V_SNIPPET_EDIT", [decode_row(edit_full_file="abc", edit_snippet="zzz")]),
    ("V_OUTCOME_ROW", [decode_row(outcome_full_file="abc", outcome_snippet="zzz")]),
    ("V_NO_AI_COMPLETION", [decode_row(is_outcome=False)]),
    ("V_EDIT_AFTER_OUTCOME", [decode_row(edit_timestamp=10, outcome_timestamp=5)]),
])
def test_rule_triggers(rule_id, rows) -> None:
    assert rule_id in set(validate(frame(rows))["rule_id"])

def test_clean_row_triggers_only_dataset_info() -> None:
    assert set(validate(frame([decode_row(is_outcome=True)]))["rule_id"]) == {"V_SYNTAX_NOT_CHECKED"}

def test_placeholder_in_code_is_not_missing() -> None:
    flags = validate(frame([decode_row(edit_full_file="None")]))
    assert "V_CODE_MISSING" not in set(flags["rule_id"])
    profile = column_profile(frame([decode_row(edit_full_file="None")]), {...})
    assert profile.set_index("column").loc["edit_full_file", "n_placeholder"] == 1

def test_evidence_never_contains_code() -> None:  # snippet text "SECRET_CODE" must not appear in any evidence string

def test_summary_denominators() -> None:
    # 3 rows in 2 groups; 1 row with V_SNIPPET_EDIT; group g1 with V_TS_TIE
    s = summarize(flags, n_rows=3, n_groups=2, population="all").set_index("rule_id")
    assert (s.loc["V_SNIPPET_EDIT", "denominator"], s.loc["V_SNIPPET_EDIT", "rate"]) == (3, 1 / 3)
    assert (s.loc["V_TS_TIE", "denominator_kind"], s.loc["V_TS_TIE", "rate"]) == ("groups", 0.5)
    assert len(s) == 16

def test_parquet_nulls_are_flagged_not_crashing(tmp_path) -> None:  # review focus 2
    write_parquet(tmp_path, "a.parquet", [decode_row(edit_snippet=None, is_outcome=None, user_id=None)])
    df, _ = load_dataset(tmp_path); df, reprs = add_parsed_columns(df)
    flags = validate(df)
    assert "V_BOOL_UNPARSEABLE" in set(flags["rule_id"])
    assert "V_SNIPPET_EDIT" not in set(flags["rule_id"])
```

- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement `validation.py`.**
- [ ] **Step 4: Run them.** `uv run pytest tests/unit/test_traj_validation.py -v` → PASS.
- [ ] **Step 5: Commit.** `feat(llm-trajectory-analysis): add data validation rules and summary`

---

### Task 5: Strata, eligibility and sampling

**Files:** Create `src/nep_traj_analysis/sampling.py`. Test: `tests/unit/test_traj_sampling.py`.

**Interfaces:**
- Consumes: `SamplingConfig`. A groups frame with the columns `group_id`, `n_rows`, `total_chars` and `n_validation_errors`.
- Produces:
  - `stratum_label(n_snapshots: int, edges: list[int]) -> str` returns `"[2,4)"`, `"[4,9)"`, `"[9,22)"` or `"[22,inf)"`, and `"below_min"` when `n_snapshots < edges[0]`.
  - `eligibility(groups: pd.DataFrame, sampling: SamplingConfig) -> pd.DataFrame` adds `stratum` (for every group), `eligible` (bool) and `drop_reason` (`;`-joined, in the order `too_few_snapshots;too_long;validation_error`, and `""` when eligible).
  - `allocate(n_eligible: dict[str, int], coverage_ratio: float, min_per_stratum: int) -> dict[str, int]` sets n_h = min(N_h, max(min_per_stratum, floor(coverage_ratio · N_h + 0.5))). This is explicit round-half-up, not Python's `round`, which rounds halves to even.
  - `draw_sample(groups: pd.DataFrame, sampling: SamplingConfig) -> pd.DataFrame` adds `sampled` (bool) and `inclusion_prob`. `inclusion_prob` is n_h / N_h for eligible groups and NaN otherwise.
    - It uses one generator, `numpy.random.default_rng(sampling_seed)`.
    - Strata are visited in ascending order of lower edge. Within each, the group IDs are sorted and `rng.choice(ids, size=n_h, replace=False)` is applied.

- [ ] **Step 1: Write the failing tests**

```python
def test_stratum_labels() -> None:
    edges = [2, 4, 9, 22]
    assert [stratum_label(n, edges) for n in (1, 2, 3, 4, 8, 9, 21, 22, 424)] == \
        ["below_min", "[2,4)", "[2,4)", "[4,9)", "[4,9)", "[9,22)", "[9,22)", "[22,inf)", "[22,inf)"]

def test_allocate_half_up_floor_and_cap() -> None:
    assert allocate({"a": 125}, 0.02, 0) == {"a": 3}         # 2.5 → 3 (banker's rounding would give 2)
    assert allocate({"b": 100}, 0.02, 10) == {"b": 10}       # floor binds
    assert allocate({"c": 4}, 0.02, 10) == {"c": 4}          # capped at N_h
    assert allocate({"d": 1575}, 0.02, 10) == {"d": 32}      # 31.5 → 32

def test_eligibility_reasons() -> None:
    # rows (n_rows, total_chars, n_validation_errors) → drop_reason:
    # (1, 10, 0) → "too_few_snapshots"; (5, 90_000, 1) → "too_long;validation_error"; (3, 500, 0) → ""

def test_sample_deterministic_and_order_independent() -> None:
    a = draw_sample(eligibility(groups, cfg), cfg)
    b = draw_sample(eligibility(groups.sample(frac=1, random_state=1), cfg), cfg)
    assert set(a.loc[a.sampled, "group_id"]) == set(b.loc[b.sampled, "group_id"])
    # sizes per stratum equal allocate(...); inclusion_prob == n_h / N_h; ineligible → NaN and never sampled
```

- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement `sampling.py`.**
- [ ] **Step 4: Run them.** They pass.
- [ ] **Step 5: Commit.** `feat(llm-trajectory-analysis): add stratified sampling with inclusion probabilities`

---

### Task 6: Deterministic measurements

**Files:** Create `src/nep_traj_analysis/measures.py`. Test: `tests/unit/test_traj_measures.py`.

**Interfaces:**
- Consumes:
  - from `nep_eval.diffs`: `split_lines`, `line_work`;
  - from `decode`: `outcome_variant_ids`, and the ordered rows (`order_rows` output, with parsed columns);
  - the flags frame (Task 4);
  - `run_files.file_key`.
- Produces:
  - `FORMAT_RULES_VERSION = "fmt_candidates_v1"`, and `FORMAT_RULES: dict[str, Callable[[str], str]]` with the keys `"fmt_trailing"`, `"fmt_intraline"` and `"fmt_all_ws"`, defined exactly as in design 6.5.
    - `fmt_trailing` turns `\r\n` and lone `\r` into `\n` and strips trailing spaces and tabs from each line.
    - `fmt_intraline` keeps each line's leading whitespace and collapses whitespace runs in the rest of the line to one space.
    - `fmt_all_ws` also strips leading whitespace and drops lines that are empty.
  - `char_similarity(a: str, b: str) -> float` returns `rapidfuzz.fuzz.ratio(a, b) / 100`.
  - `normalized_churn(a: str, b: str) -> float` returns `line_work(a, b) / (len(split_lines(a)) + len(split_lines(b)))`, and NaN when the denominator is 0.
  - `GROUP_MEASURE_COLUMNS`, `SNAPSHOT_COLUMNS` and `TRANSITION_COLUMNS` hold the columns of design 6.5, in the order written there. The group measures stop before `eligible`, which belongs to Task 5. The transition columns also include, per rule, `<rule>_only` and `<rule>_substantive_line_work`.
  - `group_measures(rows: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame`, one row per group.
  - `snapshot_table(rows: pd.DataFrame) -> pd.DataFrame` and `transition_table(rows: pd.DataFrame) -> pd.DataFrame`. Both take only the sampled groups' ordered rows.
    - `nearest_earlier_*` and `restores_earlier` compare `S<i>` with `S0..S<i-2>`. Ties go to the earliest snapshot. For `T1` the nearest-earlier values are empty, NaN or `""`.
    - `gap_s` is the gap from the previous snapshot in seconds, NaN when either timestamp is `NaT`.

- [ ] **Step 1: Write the failing tests.** These values are hand-derived.

```python
def test_normalized_churn() -> None:
    assert normalized_churn("a\nb\n", "a\nc\n") == 0.5        # 1 replaced line: work 2 / 4 lines
    assert normalized_churn("", "x\n") == 1.0
    assert math.isnan(normalized_churn("", ""))

@pytest.mark.parametrize("a, b, only", [
    ("x = 1  \r\ny\n", "x = 1\ny\n", {"fmt_trailing": True, "fmt_intraline": True, "fmt_all_ws": True}),
    ("x  =  1\n", "x = 1\n", {"fmt_trailing": False, "fmt_intraline": True, "fmt_all_ws": True}),
    ("if a:\n    b\n", "if a:\nb\n", {"fmt_trailing": False, "fmt_intraline": False, "fmt_all_ws": True}),
    ("a\n\nb\n", "a\nb\n", {"fmt_trailing": False, "fmt_intraline": False, "fmt_all_ws": True}),
    ("a\n", "b\n", {"fmt_trailing": False, "fmt_intraline": False, "fmt_all_ws": False}),
])
def test_formatting_rules(a, b, only) -> None:
    for rule, expected in only.items():
        norm = FORMAT_RULES[rule]
        assert (line_work(a, b) > 0 and norm(a) == norm(b)) is expected

def test_char_similarity() -> None:
    assert char_similarity("abc", "abd") == pytest.approx(4 / 6)

def test_transition_table_restoration_and_formatting() -> None:
    rows = ordered rows for files ["a\n", "b\n", "a\n"] in group "g"
    t = transition_table(rows).set_index("transition_id")
    assert list(t.index) == ["T1", "T2"]
    assert t.loc["T2", "restores_earlier"] and t.loc["T2", "nearest_earlier_id"] == "S0"
    assert t.loc["T2", "nearest_earlier_similarity"] == 1.0 and not t.loc["T1", "restores_earlier"]
    assert t.loc["T1", "gap_s"] == 60.0
    assert t.loc["T1", "fmt_trailing_substantive_line_work"] == 2

def test_snapshot_table_ids_and_flags() -> None:
    # files ["x", "x", "y"], outcome_full_file ["o", None, "o"], edit_snippet "x" in S0
    # → snapshot_id S0..S2; identical_to_prev [False, True, False]; outcome_variant_id ["O1", None, "O1"]
    # → edit_snippet_in_file True for S0; sim_to_final of S2 == 1.0

def test_group_measures_counts() -> None:
    # one group of 3 rows, files ["x", "x", "y"], timestamps [0, 0, 120]
    # → n_rows 3, n_unique_snapshots 2, n_consecutive_duplicates 1, total_chars 3, n_timestamp_ties 1, span_s 120.0
```

- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement `measures.py`.** Write each definition into its function's docstring, citing design 6.5.
- [ ] **Step 4: Run them.** They pass.
- [ ] **Step 5: Commit.** `feat(llm-trajectory-analysis): add deterministic tables and candidate formatting rules`

---

### Task 7: Prompt catalog and the `trajectory_v1` prompt

**Files:** Create `src/nep_traj_analysis/prompts.py` and `src/nep_traj_analysis/prompts/trajectory_v1/{system.md,user.md,schema.json}`. Test: `tests/unit/test_traj_prompts.py`.

**Interfaces:**
- Consumes: `decode.Trajectory`, `nep_eval.diffs.unified_diff_text`, `nep_eval.parsing.fence_for`.
- Produces:
  - `PROMPTS_DIR = Path(__file__).parent / "prompts"`.
  - `PromptSpec(name: str, system: str, user_template: str, schema: dict, sha256: str)`, frozen.
  - `normalize_newlines(text: str) -> str` turns `\r\n` and lone `\r` into `\n`.
  - `load_prompt(name: str, prompts_dir: Path = PROMPTS_DIR) -> PromptSpec` reads the three files as UTF-8 and normalizes their newlines. `prompts_dir` exists only so that tests can point at a copy. `stages.py` calls it as `prompts.load_prompt(...)`, through the module, so that tests can monkeypatch it. `sha256` is computed over `system + "\0" + user + "\0" + schema_text`, all normalized. If the folder is missing, it raises `FileNotFoundError` listing the available names.
  - `schema_enums(schema: dict) -> set[str]` returns every `enum` value, found recursively.
  - `render_trajectory(spec: PromptSpec, trajectory: Trajectory) -> str` calls `string.Template(spec.user_template).substitute(...)` with these placeholders:
    - `$n_snapshots`;
    - `$snapshot_blocks`;
    - `$transition_blocks`;
    - `$outcome_blocks`;
    - `$ordering_notes`.
    `user.md` begins with the line `Number of snapshots: $n_snapshots`. One fence, `fence_for(every text in the prompt)`, frames every code block.
    - **Snapshot block:** `### S<i> (AI completion event: yes|no|unknown)`, then `File:` and the framed `edit_full_file`, or `File: identical to S<i-1>.` for a consecutive duplicate. Then `Edit snippet:` and the framed snippet, or `Edit snippet: (none)`.
    - **Transition block:** `### T<i> (S<i-1> -> S<i>)`, then the framed unified diff, or `(no textual change)`.
    - **Outcome block:** `### O<k> (carried by S0, S2)`, then the framed text. If there are no variants, `(no outcome variants recorded)`.
    - **Ordering notes:** `S4 and S5 were recorded at the same time; their order is ambiguous.`, one line per pair, or `(none)`.
- **Prompt files** (the first drafts, reviewed with the research owner in Task 16):
  - **`schema.json`** follows design 6.6 and 6.7 exactly. That means the same field names, descriptive fields before label fields, and the enums listed there. Every object has `"additionalProperties": false` and lists all of its properties in `required`. There are no numeric, length or array-size constraints, because structured outputs reject them. Optional content is an empty string or an empty array. The `transitions` entries carry a `transition_id` string, and `phases` carry `start_snapshot` and `end_snapshot` as strings such as `"S3"`.
  - **`system.md`** covers every item in design 6.6's system-prompt list, defines every enum value (tags, boundary labels, link kinds, confidence levels, quality flags and all three provisional vocabularies, marked provisional), and states the `S<i>`, `T<i>`, `O<k>`, `C<j>` and `P<j>` reference format.

- [ ] **Step 1: Write the failing tests**

```python
def test_load_prompt_hash_ignores_crlf(tmp_path, monkeypatch) -> None:
    # copy trajectory_v1 into tmp_path/lf/trajectory_v1 and tmp_path/crlf/trajectory_v1 (CRLF-converted bytes)
    assert load_prompt("trajectory_v1", lf).sha256 == load_prompt("trajectory_v1", crlf).sha256
    # editing one character in system.md changes the hash

def test_schema_is_strict() -> None:
    # walk every {"type": "object"} node: additionalProperties is False and set(required) == set(properties)
    # no node contains minimum/maximum/minLength/maxLength/minItems/maxItems

def test_every_enum_defined_in_system() -> None:
    spec = load_prompt("trajectory_v1")
    missing = [v for v in schema_enums(spec.schema) if f"`{v}`" not in spec.system]
    assert missing == []

def test_render_contains_ids_and_no_leaks() -> None:
    traj = Trajectory("grp-1", "g_x", snapshots=(S0 "def f():\n    return 1\n", S1 identical, S2 "def f():\n    return 2\n"),
                      outcome_variants=(("O1", "def f(): return 3"),), ambiguous_pairs=(("S1", "S2"),))
    text = render_trajectory(load_prompt("trajectory_v1"), traj)
    for ref in ["S0", "S1", "S2", "T1", "T2", "O1"]: assert f"### {ref}" in text
    assert "identical to S0" in text and "S1 and S2 were recorded at the same time" in text
    assert text.startswith("Number of snapshots: 3")
    for leak in ["user-secret", "model-x", "1700000000", "2023-11-14"]: assert leak not in text   # fixture values

def test_render_non_ascii_and_crlf_round_trip(tmp_path) -> None:
    code = "s = 'é'\r\nt = 1\r\n"
    text = render_trajectory(spec, trajectory_with(code))
    write_text(tmp_path / "p.txt", text)
    assert (tmp_path / "p.txt").read_text(encoding="utf-8") == text and "é" in text
```

- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement `prompts.py` and write the three `trajectory_v1` files.**
- [ ] **Step 4: Run them.** They pass.
- [ ] **Step 5: Commit.** `feat(llm-trajectory-analysis): add prompt catalog and trajectory_v1 prompt`

---

### Task 8: Request module

**Files:** Create `src/nep_traj_analysis/request.py`. Test: `tests/unit/test_traj_request.py`. Add a fake client to `traj_helpers.py`.

**Interfaces:**
- Consumes: `PromptSpec`, `LlmConfig`, `Prices`.
- Produces:
  - `STATUSES = ("ok", "invalid_output", "max_tokens", "refusal", "api_error")`
  - `RECORD_KEYS = ("status", "request_id", "started_utc", "finished_utc", "latency_s", "stop_reason", "stop_details", "usage", "cost_usd", "raw_text", "parsed", "error_type", "error_message")`
  - `build_params(spec: PromptSpec, user_text: str, llm: LlmConfig) -> dict` returns exactly the keys `model`, `max_tokens`, `system`, `messages` (`[{"role": "user", "content": user_text}]`) and `output_config` (`{"effort": llm.effort, "format": {"type": "json_schema", "schema": spec.schema}}`).
  - `make_client(llm: LlmConfig) -> anthropic.Anthropic` builds `anthropic.Anthropic(max_retries=llm.sdk_max_retries, timeout=llm.timeout_s)`.
  - `cost_usd(usage: dict, prices: Prices) -> float` returns (input_tokens·input + output_tokens·output + cache_creation_input_tokens·cache_write + cache_read_input_tokens·cache_read) / 1e6, with `None` counted as 0.
  - `is_retryable(exc: anthropic.APIError) -> bool` is true for `APIConnectionError` (which includes `APITimeoutError`) and for `APIStatusError` with status 408, 409, 429 or ≥ 500. It is false for every other `APIStatusError`.
  - `call_model(client, params: dict, prices: Prices) -> dict` returns a record with exactly `RECORD_KEYS`.
    - It runs `with client.messages.stream(**params) as stream: message = stream.get_final_message()`, and joins the text blocks into `raw_text`.
    - Statuses come from `stop_reason`:
      - `"refusal"` gives `refusal`, and `stop_details` is saved through `model_dump()` when present;
      - `"max_tokens"` gives `max_tokens`;
      - `"end_turn"` gives `ok` when `json.loads` succeeds, and otherwise `invalid_output` with `error_message`;
      - any other stop reason gives `invalid_output` with the message `"unexpected stop_reason <x>"`.
    - A retryable `anthropic.APIError` gives `api_error`, with `error_type` set to the class name.
    - A non-retryable one, or any other exception, is re-raised.
    - `request_id = getattr(message, "_request_id", None)`. `usage` is a dict of the four token fields.
- `traj_helpers.FakeClient(responses: Callable[[dict], object])` exposes `.messages.stream(**params)`, a context manager whose `get_final_message()` returns `SimpleNamespace(content=[SimpleNamespace(type="text", text=...)], stop_reason=..., stop_details=None, usage=SimpleNamespace(input_tokens=..., output_tokens=..., cache_creation_input_tokens=0, cache_read_input_tokens=0))`. It can also be set to raise a given exception.

- [ ] **Step 1: Write the failing tests**

```python
def test_build_params_has_no_forbidden_keys() -> None:
    p = build_params(spec, "hi", llm)
    assert set(p) == {"model", "max_tokens", "system", "messages", "output_config"}
    assert p["output_config"]["effort"] == "high" and p["output_config"]["format"]["type"] == "json_schema"

def test_cost_formula() -> None:
    usage = {"input_tokens": 1_000_000, "output_tokens": 500_000, "cache_creation_input_tokens": None, "cache_read_input_tokens": 0}
    assert cost_usd(usage, Prices(4.0, 20.0, 5.0, 0.4)) == 4.0 + 10.0

@pytest.mark.parametrize("stop, text, status", [
    ("end_turn", '{"a": 1}', "ok"), ("end_turn", "{bad", "invalid_output"),
    ("max_tokens", '{"a"', "max_tokens"), ("refusal", "", "refusal"), ("pause_turn", "", "invalid_output"),
])
def test_status_mapping(stop, text, status) -> None:
    rec = call_model(FakeClient(lambda p: final(stop, text)), {...}, prices)
    assert rec["status"] == status and set(rec) == set(RECORD_KEYS)

def test_errors() -> None:
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    rate = anthropic.RateLimitError("r", response=httpx2.Response(429, request=req), body=None)
    assert call_model(FakeClient(raises=rate), {}, prices)["status"] == "api_error"
    assert call_model(FakeClient(raises=anthropic.APITimeoutError(request=req)), {}, prices)["status"] == "api_error"
    bad = anthropic.BadRequestError("b", response=httpx2.Response(400, request=req), body=None)
    with pytest.raises(anthropic.BadRequestError): call_model(FakeClient(raises=bad), {}, prices)
```

- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement `request.py`.**
- [ ] **Step 4: Run them.** They pass.
- [ ] **Step 5: Commit.** `feat(llm-trajectory-analysis): add streamed request with status and cost`

---

### Task 9: Runner

**Files:** Create `src/nep_traj_analysis/runner.py`. Test: `tests/unit/test_traj_runner.py`.

**Interfaces:**
- Consumes: `nep_eval.store.append_records` and `read_jsonl`, and a record dict shaped like `request.RECORD_KEYS`.
- Produces:
  - `FINAL_STATUSES = frozenset({"ok", "invalid_output", "max_tokens", "refusal"})`.
  - `WorkItem(group_id: str, params: dict)`, frozen.
  - `latest_by_group(records: list[dict]) -> dict[str, dict]` picks the record with the highest `attempt_index` for each group.
  - `plan_attempts(items: list[WorkItem], previous: list[dict], max_attempts: int) -> list[tuple[WorkItem, int]]`:
    - a group with no record is planned with attempt 0;
    - a group whose latest status is `api_error` and whose latest `attempt_index + 1 < max_attempts` is planned with `attempt_index + 1`;
    - every other group is skipped.
  - `format_progress(done: int, total: int, n_ok: int, n_failed: int, record: dict, total_cost: float, eta_s: float | None) -> str` produces the design 6.13 line. Example: `"[37/98 | ok 35 | failed 2] g_3fa1c09e2b7d4410 ok 41.2s in 7.1k out 5.3k $0.18 | total $6.42 | ~12 min left"`. It ends with `"| ~? left"` when `eta_s` is None. Token counts are shown in thousands with one decimal.
  - `run_calls(items, call_fn: Callable[[WorkItem], dict], responses_path: Path, concurrency: int, max_attempts: int, max_cost_usd: float, progress_interval_s: float, session_id: str, log: logging.Logger) -> dict`:
    - it returns `{"calls": int, "cost_usd": float, "stopped_by": None | "cost_cap" | "interrupt"}`;
    - each appended record is `{"group_id", "attempt_index", "session_id", "file_key", **record}`, and `file_key` is read from `item.params` under the key `"_file_key"`, which `stages` adds and strips before sending;
    - it uses `ThreadPoolExecutor(max_workers=concurrency)` with lazy submission (never more than `concurrency` calls in flight) and `wait(..., timeout=progress_interval_s, return_when=FIRST_COMPLETED)`;
    - on a timeout with nothing finished it logs `"waiting: <n> in flight, longest <s> s"`;
    - the running cost starts from the costs already in `responses_path`, and no submission starts once it is `>= max_cost_usd`;
    - **the first KeyboardInterrupt** stops submission, waits for the calls in flight and appends them;
    - **a second KeyboardInterrupt** during that drain re-raises at once;
    - an exception raised by `call_fn` (a fatal API error) cancels pending work and re-raises.

- [ ] **Step 1: Write the failing tests.** Every test uses a fake `call_fn` and `tmp_path`.

```python
def test_plan_attempts() -> None:
    prev = [{"group_id": "a", "attempt_index": 0, "status": "ok"},
            {"group_id": "b", "attempt_index": 0, "status": "api_error"},
            {"group_id": "c", "attempt_index": 1, "status": "api_error"}]
    plan = plan_attempts([W("a"), W("b"), W("c"), W("d")], prev, max_attempts=2)
    assert [(w.group_id, i) for w, i in plan] == [("b", 1), ("d", 0)]

def test_out_of_order_completion_keyed_by_group(tmp_path) -> None:
    # call_fn sleeps 0.2s for "a", 0s for "b"; concurrency 2 → file order b, a; each record's group_id matches its params

def test_cost_cap_stops_submission(tmp_path) -> None:
    # each call costs 1.0; max_cost_usd 2.0; concurrency 1; 5 items → exactly 2 calls; stopped_by == "cost_cap"

def test_resume_counts_previous_cost(tmp_path) -> None:
    # pre-existing record with cost 1.5, cap 2.0, cost 1.0 per call → 1 call then stop

def test_interrupt_drains_in_flight(tmp_path, monkeypatch) -> None:
    # monkeypatch runner.wait to raise KeyboardInterrupt on its first call, then delegate to the real wait
    # concurrency 2, 4 items → the 2 submitted calls are saved, no others; stopped_by == "interrupt"

def test_fatal_error_propagates(tmp_path) -> None:
    # call_fn raises ValueError for item "b" → run_calls raises ValueError

def test_format_progress() -> None:
    rec = {"group_id": "g_1", "file_key": "g_1", "status": "ok", "latency_s": 41.2, "cost_usd": 0.18,
           "usage": {"input_tokens": 7100, "output_tokens": 5300}}
    assert format_progress(37, 98, 35, 2, rec, 6.42, 720.0) == \
        "[37/98 | ok 35 | failed 2] g_1 ok 41.2s in 7.1k out 5.3k $0.18 | total $6.42 | ~12 min left"
```

- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement `runner.py`.** Import `wait` at module level (`from concurrent.futures import wait`) so that the test can monkeypatch it.
- [ ] **Step 4: Run them.** They pass. Run the file 3 times to check for flakiness.
- [ ] **Step 5: Commit.** `feat(llm-trajectory-analysis): add concurrent runner with resume, cost cap and progress`

---

### Task 10: Response checks and LLM tables

**Files:** Create `src/nep_traj_analysis/annotations.py`. Test: `tests/unit/test_traj_annotations.py`. Add `fake_trajectory_response(n_snapshots: int, outcome_ids: list[str]) -> dict` to `traj_helpers.py`. It builds a minimal valid response: one context, one phase covering everything, one `refactor` tag per transition with `boundary` set to `none`, and every list field filled at least once.

**Interfaces:**
- Consumes: the schema field names (Task 7) and `runner.latest_by_group`.
- Produces:
  - `TABLE_COLUMNS: dict[str, tuple[str, ...]]` with keys `contexts`, `segments`, `links`, `annotations` and `recommendations`. Every table begins with `("run_id", "group_id", "prompt_name", "prompt_sha")`.
    - `links` adds: `link_id`, `link_type` (`boundary` or `non_adjacent`), `from_ref`, `to_ref`, `label`, `confidence`, `rationale`, `evidence_refs`, `alternative_explanation`.
    - `annotations` adds: `annotation_id`, `scope`, `target_ref`, `tag`, `tag_kind`, `confidence`, `rationale`, `description`, `evidence_refs`, `alternative_explanation`.
    - `recommendations` adds: `recommendation_id`, `action_description`, `provisional_action`, `targets`, `rationale`, `confidence`.
    - `contexts` adds: `context_id`, `description`, `confidence`, `evidence_refs`.
    - `segments` adds: `phase_id`, `context_id`, `start_snapshot`, `end_snapshot`, `n_snapshots`, `intent_summary`, `confidence`, `evidence_refs`.
  - `check_response(parsed: dict, n_snapshots: int, outcome_ids: set[str]) -> list[str]` returns one reason per problem. It checks that:
    - every ref in any `evidence_refs`, `targets`, `from_snapshot`, `to_snapshot`, `start_snapshot`, `end_snapshot`, `target_ref` or `scope` is a defined `S`, `T`, `O`, `C` or `P` ID, or the literal `group` for scope;
    - the transition IDs are exactly `T1..T<n-1>`, each once;
    - each phase satisfies start ≤ end, and its `context_id` exists;
    - each `outcome_alignment` entry names an existing `O<k>`.
  - `flatten_response(parsed: dict, base: dict) -> dict[str, list[dict]]`. Annotation rows come from four places:
    - transition tags, with `tag_kind` `behavior`;
    - `formatting_aspects`, with `tag_kind` `formatting_aspect` and `description` set to `formatting_note`;
    - `group_behavior`, with `tag_kind` `episode`;
    - `quality_flags`, with `tag_kind` `quality_flag`;
    - `outcome_alignment`, with `tag_kind` `outcome_relation`, `tag` set to `provisional_relation` and `description` set to `relation_description`.

    Lists are joined with `;`.
  - `build_tables(records: list[dict], base_by_group: dict[str, dict]) -> dict[str, pd.DataFrame]` uses the latest record per group with status `ok`. Each frame has exactly `TABLE_COLUMNS[name]`, even when empty.

- [ ] **Step 1: Write the failing tests**

```python
def test_valid_response_has_no_reasons() -> None:
    assert check_response(fake_trajectory_response(4, ["O1"]), 4, {"O1"}) == []

@pytest.mark.parametrize("mutate, reason_part", [   # review focus 4
    (lambda r: r["transitions"][0]["evidence_refs"].append("S10"), "S10"),
    (lambda r: r["transitions"].append(dict(r["transitions"][0])), "T1"),
    (lambda r: r["transitions"].pop(), "T3"),
    (lambda r: r["phases"][0].update(start_snapshot="S3", end_snapshot="S1"), "P1"),
    (lambda r: r["outcome_alignment"][0].update(evidence_refs=["O9"]), "O9"),
])
def test_invalid_references(mutate, reason_part) -> None:
    r = fake_trajectory_response(4, ["O1"]); mutate(r)
    reasons = check_response(r, 4, {"O1"})
    assert reasons and any(reason_part in x for x in reasons)

def test_flatten_counts() -> None:
    tables = flatten_response(fake_trajectory_response(4, ["O1"]), BASE)
    links = tables["links"]
    assert sum(1 for l in links if l["link_type"] == "boundary") == 3          # one per transition
    assert {a["tag_kind"] for a in tables["annotations"]} >= {"behavior", "outcome_relation"}

def test_build_tables_uses_latest_ok_and_fixed_columns() -> None:
    # group a: attempt 0 api_error, attempt 1 ok → rows present; group b: invalid_output → absent
    # build_tables([], {}) → five empty frames with TABLE_COLUMNS
```

- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement `annotations.py`.**
- [ ] **Step 4: Run them.** They pass.
- [ ] **Step 5: Commit.** `feat(llm-trajectory-analysis): add response checks and LLM tables`

---

### Task 11: Per-trajectory report

**Files:** Create `src/nep_traj_analysis/reports.py`. Test: `tests/unit/test_traj_reports.py`.

**Interfaces:**
- Consumes: the `groups.csv` row (a dict), the flags, `transitions.csv`, the `build_tables` output, and the latest record.
- Produces:
  - `REPORT_SECTIONS = ("Scope and integrity", "Objectives and phases", "Transition evidence", "Boundaries and recurrence", "Outcome alignment", "Cleansing and normalization recommendations", "Uncertainties")`.
  - `markdown_table(df: pd.DataFrame) -> str`: a pipe table. It escapes `|` and replaces newlines in cells with spaces, and returns `"(no rows)"` when the frame is empty.
  - `render_trajectory_report(group: dict, flags: pd.DataFrame, transitions: pd.DataFrame, tables: dict[str, pd.DataFrame], record: dict | None) -> str`:
    - it starts with `# Trajectory <group_id> (<file_key>)`, then one `## <section>` per `REPORT_SECTIONS` entry, in order;
    - **Scope and integrity** always shows the group measures, the group's flags (`rule_id`, `severity`, `field`, `evidence`) and the response status;
    - **Transition evidence** joins `transition_id`, `gap_s`, `normalized_churn`, `char_similarity`, the three `<rule>_only` columns, `restores_earlier`, the LLM `boundary` label and the LLM tags;
    - **Uncertainties** lists `record["parsed"]["uncertainties"]`;
    - when the record is missing or not `ok`, every section after the first reads `unknown: no valid LLM response (status <status or "not attempted">)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_sections_in_order_for_ok_record() -> None:
    text = render_trajectory_report(group, flags, transitions, tables, ok_record)
    positions = [text.index(f"## {s}") for s in REPORT_SECTIONS]
    assert positions == sorted(positions)

def test_failed_record_marks_unknown() -> None:
    text = render_trajectory_report(group, flags, transitions, empty_tables, {"status": "refusal"})
    assert text.count("unknown: no valid LLM response (status refusal)") == len(REPORT_SECTIONS) - 1

def test_markdown_table_escapes() -> None:
    assert markdown_table(pd.DataFrame({"a": ["x|y\nz"]})) == "| a |\n|---|\n| x\\|y z |"
```

- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement `reports.py`.**
- [ ] **Step 4: Run them.** They pass.
- [ ] **Step 5: Commit.** `feat(llm-trajectory-analysis): add per-trajectory report`

---

### Task 12: Stages `prepare` and `annotate`, the CLI, and the pipeline test

**Files:** Create `src/nep_traj_analysis/stages.py` and `llm-trajectory-analysis/scripts/run.py`. Test: `tests/integration/test_traj_pipeline.py`.

**Interfaces:**
- Consumes: everything from Tasks 1–11.
- Produces:
  - `run_prepare(config: TrajectoryAnalysisConfig) -> RunPaths`. It raises `FileExistsError` if `raw_dir` already exists. In order, it:
    1. loads the data, adds the parsed columns, and writes `columns.csv` to both folders;
    2. runs `validate`, then writes `validation_flags.csv` to the raw folder and the `summarize(..., population="all")` table, as `validation_summary.csv`, to the results folder;
    3. orders the rows, using as valid groups those without `V_ID_MISSING` on `outcome_completion_id`;
    4. computes the group measures, eligibility and the sample, and writes `groups.csv` with `file_key`;
    5. writes `snapshots.csv` and `transitions.csv` for the sampled groups;
    6. renders `prompts/<file_key>.txt`;
    7. writes the metadata (the dataset info, and `versions` = validation, format rules, `"provisional_v0"`, and the prompt hashes of both configured prompts);
    8. calls `set_stage("prepare", {...counts per design 6.11})`.

    It logs one line per step with counts and elapsed time, and finally the counts per stratum and the total prompt characters.
  - `run_annotate(config, client=None) -> None`. It imports `request` inside the function.
    - **Before calling:** it runs `check_resume_config` on the saved metadata, then checks that `load_prompt(trajectory_prompt).sha256` equals the saved hash, raising `ValueError` naming the prompt otherwise.
    - **Calling:** it builds one `WorkItem` per sampled group, with `params = build_params(...)` plus `"_file_key"`. `call_fn` strips `_file_key`, runs `call_model`, then `check_response` using the snapshot count and the outcome IDs from `snapshots.csv`. If there are reasons, the status becomes `invalid_output` and `error_message` is the reasons joined with `"; "`. It then calls `run_calls` with `session_id = <utc timestamp>`.
    - **After calling:** it rebuilds the five `llm_*.csv` files in full and rewrites every `reports/<file_key>.md`. These are derived files, so regenerating them is allowed. It appends the session to `stages.annotate.sessions`, and updates `status_counts` and `total_cost_usd`.
  - `scripts/run.py` contains only `main(argv: list[str] | None = None) -> int`. It parses `--config` (required) and `--stage {prepare,annotate,synthesize}` (required), calls `load_analysis_config`, calls `setup_logging` on the raw folder (created for `prepare`), and dispatches. It returns 0.

- [ ] **Step 1: Write the failing integration test.** The fixture has 6 groups written to two Parquet files:
  - `g2a` and `g2b`: 2 snapshots each;
  - `g4`: 4 snapshots, including a restoration;
  - `g1`: 1 snapshot, so `too_few_snapshots`;
  - `glong`: 3 snapshots totaling 90,000 characters, so `too_long`;
  - `gbad`: 2 rows sharing an `edit_completion_id` with different code, so `validation_error`.

  The config sets `coverage_ratio: 1.0`, `min_per_stratum: 0`, and roots under `tmp_path`. The `FakeClient` answers each trajectory prompt with `fake_trajectory_response`, parsed from the `Number of snapshots:` header and the `### O<k>` headings.

```python
def test_prepare_outputs(tmp_path) -> None:
    paths = run_prepare(cfg)
    groups = pd.read_csv(paths.raw_dir / "groups.csv")
    assert dict(zip(groups.group_id, groups.drop_reason.fillna(""))) == {
        "g2a": "", "g2b": "", "g4": "", "g1": "too_few_snapshots", "glong": "too_long", "gbad": "validation_error"}
    assert set(groups.loc[groups.sampled, "group_id"]) == {"g2a", "g2b", "g4"}
    assert (paths.results_dir / "validation_summary.csv").exists()
    assert sorted(p.name for p in (paths.raw_dir / "prompts").iterdir()) == sorted(f"{file_key(g)}.txt" for g in ["g2a", "g2b", "g4"])
    with pytest.raises(FileExistsError): run_prepare(cfg)

def test_annotate_end_to_end(tmp_path) -> None:
    run_prepare(cfg); run_annotate(cfg, client=fake)
    seg = pd.read_csv(raw / "llm_segments.csv"); assert set(seg.group_id) == {"g2a", "g2b", "g4"}
    assert len(list((raw / "reports").glob("*.md"))) == 3
    assert read_metadata(paths)["stages"]["annotate"]["status_counts"] == {"ok": 3}

def test_annotate_rerun_is_noop(tmp_path) -> None:  # review focus 5
    run_prepare(cfg); run_annotate(cfg, client=fake); before = (raw / "llm_annotations.csv").read_bytes()
    run_annotate(cfg, client=fake)
    assert fake.calls == 3 and (raw / "llm_annotations.csv").read_bytes() == before

def test_annotate_refuses_changed_prompt(tmp_path, monkeypatch) -> None:  # review focus 5
    run_prepare(cfg); monkeypatch prompts.load_prompt to return a spec with a different sha256
    with pytest.raises(ValueError, match="trajectory_v1"): run_annotate(cfg, client=fake)

def test_invalid_refs_recorded_not_resampled(tmp_path) -> None:
    # fake returns a response referencing S10 for g4 → status invalid_output; rerun makes no new call for g4

def test_cli_prepare(tmp_path) -> None:
    assert main(["--config", str(cfg_path), "--stage", "prepare"]) == 0
```

- [ ] **Step 2: Run it.** It fails.
- [ ] **Step 3: Implement `stages.py` and `scripts/run.py`.**
- [ ] **Step 4: Run it.** `uv run pytest tests/integration/test_traj_pipeline.py -v` → PASS. Then run the whole CI command.
- [ ] **Step 5: Commit.** `feat(llm-trajectory-analysis): add prepare and annotate stages and CLI`

---

### Task 13: Cross-trajectory statistics

**Files:** Create `src/nep_traj_analysis/statistics.py`. Test: `tests/unit/test_traj_statistics.py`.

**Interfaces:**
- Consumes: `groups.csv`, `transitions.csv`, `snapshots.csv`, the `build_tables` frames, the latest records, and `summarize`.
- Produces: one function per table, each returning a frame with fixed columns. Here `ok` means the groups whose latest status is `ok`.
  - `coverage(groups, latest) -> DataFrame` has the columns `stratum`, `n_groups`, `dropped_too_few_snapshots`, `dropped_too_long`, `dropped_validation_error`, `n_eligible`, `n_sampled`, `n_ok`, `n_invalid_output`, `n_max_tokens`, `n_refusal`, `n_api_error` and `n_not_attempted`. It has one row per stratum, `below_min` included, plus `all`. The drop reasons can overlap, and the docstring says so.
  - `segment_sizes(segments) -> DataFrame` has the columns `measure` (`phases_per_trajectory` or `snapshots_per_phase`), `value` and `n`.
  - `tag_frequencies(annotations, transitions, snapshots, groups, ok) -> DataFrame` has the columns `scope`, `tag_kind`, `tag`, `stratum`, `n_assigned`, `denominator`, `share` and `weighted_share`.
    - The denominator d_g is the transitions of group g for transition scope, 1 for group scope, and its outcome variants for outcome-variant scope.
    - `share = Σx / Σd`.
    - `weighted_share = Σ_g (x_g / π_g) / Σ_g (d_g / π_g)`, given only on the `all` rows and NaN on the per-stratum rows.
    - Both are NaN when the denominator is 0.
  - `reversals(links, ok) -> DataFrame` has the columns `kind`, `links_per_trajectory` and `n_trajectories`. It counts every ok group, including those with 0 links.
  - `boundary_features(transitions, links, ok) -> DataFrame` has the columns `boundary_label`, `feature`, `n`, `mean`, `p10`, `p25`, `p50`, `p75` and `p90`.
    - The features are `gap_s`, `normalized_churn`, `char_similarity`, and the three `<rule>_substantive_line_work` columns.
    - `restores_earlier` is included as a feature whose `mean` is the rate.
    - NaN values are dropped per feature, so `n` counts the non-NaN values.
  - `formatting_rules(transitions, annotations, groups, ok) -> DataFrame` has the columns `rule`, `stratum`, `n_transitions`, `both`, `rule_only`, `llm_only` and `neither`. The population is the transitions in ok groups with `line_work > 0`. "LLM" means the transition has the `formatting_only` tag.
  - `formatting_aspects(annotations, transitions, ok) -> DataFrame` has the columns `aspect`, `n_assigned` and `n_transitions_with_change`.
  - `outcome_relations(annotations, snapshots, ok) -> DataFrame` has the columns `provisional_relation`, `n`, `denominator` and `share`.
  - `recommendation_actions(recommendations, ok) -> DataFrame` has the columns `provisional_action`, `n_recommendations`, `n_groups_with_action` and `denominator_groups`.
  - `uncertainty(tables) -> DataFrame` has the columns `table`, `confidence`, `n` and `share`, plus a row with `table` set to `annotations` and `confidence` set to `uncertain_tag`.
  - `cost_summary(records) -> DataFrame` has the columns `metric` and `value`, and covers every attempt: `calls`, `calls_<status>`, `input_tokens`, `output_tokens`, `cost_usd`, `latency_p50`, `latency_p90` and `latency_max`.
  - `STATISTICS_TABLES = ("coverage", "segment_sizes", "tag_frequencies", "reversals", "boundary_features", "formatting_rules", "formatting_aspects", "outcome_relations", "recommendation_actions", "uncertainty", "cost_summary")`, which are also the file stems.

- [ ] **Step 1: Write the failing tests.** These use small handmade frames and hand-derived numbers.

```python
def test_weighted_share() -> None:
    # g1: π=0.5, 2 transitions, 1 "refactor"; g2: π=1.0, 4 transitions, 0 "refactor"
    # share = 1/6; weighted = (1/0.5) / (2/0.5 + 4/1.0) = 2/8 = 0.25
    row = tf.query("tag == 'refactor' and stratum == 'all' and scope == 'transition'").iloc[0]
    assert row.share == pytest.approx(1 / 6) and row.weighted_share == pytest.approx(0.25)

def test_formatting_rules_confusion() -> None:
    # 3 changed transitions: (fmt_trailing_only, LLM formatting_only) = (T,T), (T,F), (F,F) → both 1, rule_only 1, neither 1

def test_coverage_counts_statuses() -> None: ...       # 1 ok, 1 refusal, 1 not attempted in "[2,4)"

def test_statistics_with_no_ok_groups() -> None:     # review focus 3
    # every function on empty tables + groups with no ok → frames with fixed columns, shares NaN, no exception
```

- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement `statistics.py`.**
- [ ] **Step 4: Run them.** They pass.
- [ ] **Step 5: Commit.** `feat(llm-trajectory-analysis): add cross-trajectory statistics`

---

### Task 14: Synthesis prompt, the `synthesize` stage and the cross-trajectory report

**Files:** Create `src/nep_traj_analysis/synthesis.py` and `src/nep_traj_analysis/prompts/synthesis_v1/{system.md,user.md,schema.json}`. Modify `stages.py`. Tests: `tests/unit/test_traj_synthesis.py`, and extend `tests/integration/test_traj_pipeline.py`.

**Interfaces:**
- Consumes: `statistics.*`, `prompts.load_prompt`, `request.call_model`, `runner.latest_by_group`, `run_files.assert_aggregate_only`, `reports.markdown_table`.
- Produces:
  - **`synthesis_v1/schema.json`** is strict in the same way as Task 7. Its fields:
    - `patterns`, `exceptions`, `uncertainty_and_coverage`, `implications_segmentation`, `implications_resampling_normalization` and `formatting_rule_evidence`, all strings;
    - `proposed_outcome_relation_labels[]` and `proposed_recommendation_actions[]`, each `{name, definition, example_group_ids[]}`;
    - `trajectories_to_review[]`, each `{group_id, reason}`.
  - **`synthesis_v1/system.md`** states these rules:
    - interpret only the supplied tables and summaries;
    - give no numbers that are not in the tables;
    - do not quote code;
    - provisional vocabularies are starting points, not findings.
  - **`synthesis_v1/user.md`** has the placeholders `$statistics` (each table as `### <name>` followed by its CSV text) and `$summaries` (one JSON line per ok trajectory).
  - `trajectory_summaries(tables, groups, ok) -> list[dict]`. Each entry has the keys `group_id`, `stratum`, `contexts`, `phases`, `links`, `outcome_descriptions`, `action_descriptions` and `formatting_notes`.
  - `render_synthesis(spec, stats: dict[str, DataFrame], summaries: list[dict]) -> str`.
  - `render_cross_report(metadata: dict, stats: dict[str, DataFrame], record: dict | None, file_keys: dict[str, str]) -> str` builds the report in this order:
    1. `# Cross-trajectory report: <run_id>`, with the description and the model;
    2. `## Statistics`, with one `### <table>` per `STATISTICS_TABLES` entry, embedded through `markdown_table`;
    3. `## LLM interpretation (synthesis_v1)`, with one subsection per schema field;
    4. the trajectories to review, each with its group ID, `file_key` and the local report path `outputs/llm-trajectory-analysis/<run_id>/reports/<file_key>.md`.

    When the record is missing or not `ok`, every interpretation subsection reads `unknown: no valid synthesis response (status <x>)`.
  - `load_run_results(results_dir: Path) -> dict` returns `{"metadata": dict, "validation_summary": df, "columns": df, <each STATISTICS_TABLES name>: df, "report": str}`. A missing file raises `FileNotFoundError` naming it.
  - `stages.run_synthesize(config, client=None) -> None`:
    1. raises `FileExistsError` if `cross_trajectory_report.md` already exists in the results folder;
    2. computes every statistic and adds the sampled-population validation rows (`summarize(..., population="sampled")`) to `validation_summary.csv`;
    3. checks every table with `assert_aggregate_only`, then writes it to the results folder;
    4. reuses a final record from `synthesis_responses.jsonl` if there is one, and otherwise makes one `call_model` and appends the record;
    5. writes `cross_trajectory_report.md`;
    6. calls `set_stage("synthesize", {...})`.

- [ ] **Step 1: Write the failing tests**

```python
def test_synthesis_schema_strict_and_enums_defined() -> None: ...   # the same checks as Task 7, on synthesis_v1

def test_render_synthesis_has_no_code() -> None:
    text = render_synthesis(spec, stats, summaries)
    assert "### coverage" in text and "def f()" not in text       # fixture code text never reaches this prompt

def test_cross_report_without_synthesis() -> None:    # review focus 3
    text = render_cross_report(meta, stats, {"status": "api_error"}, {})
    assert "## Statistics" in text and "unknown: no valid synthesis response (status api_error)" in text

# integration (extends test_traj_pipeline.py):
def test_synthesize_end_to_end(tmp_path) -> None:
    run_prepare(cfg); run_annotate(cfg, client=fake); run_synthesize(cfg, client=fake)
    res = load_run_results(results_dir)
    assert set(STATISTICS_TABLES) <= set(res) and "## LLM interpretation" in res["report"]
    for csv in results_dir.glob("*.csv"): assert_aggregate_only(pd.read_csv(csv), csv.name)
    with pytest.raises(FileExistsError): run_synthesize(cfg, client=fake)
```

- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement `synthesis.py`, the `synthesis_v1` files, and `run_synthesize`.** Extend the fake client so that it answers the synthesis system prompt with a valid synthesis JSON.
- [ ] **Step 4: Run them.** They pass. Then run the full CI command and the lint.
- [ ] **Step 5: Commit.** `feat(llm-trajectory-analysis): add synthesize stage and cross-trajectory report`

---

### Task 15: Area README, report notebook, and documentation rows

**Files:** Create `llm-trajectory-analysis/README.md` and `llm-trajectory-analysis/notebooks/run_report.ipynb`. Modify `README.md` (the repository-layout block and the Documentation list) and `CONTRIBUTION.md` (one row in "Where code belongs").

**Interfaces:**
- Consumes: `synthesis.load_run_results`.

- [ ] **Step 1: Write `llm-trajectory-analysis/README.md`.** It covers:
  - the purpose, in two lines, linking to the analysis spec and the design;
  - the layout table;
  - setup: `uv sync --extra test --extra llm`, and credentials (`ANTHROPIC_API_KEY` or `ant auth login`);
  - the three commands from design 6.13, identical on Windows and macOS;
  - what each stage writes;
  - **what may be committed**: `results/<run_id>/`, `notebooks/<run_id>_report.ipynb` and `findings/<run_id>.md`, aggregates only, with `cross_trajectory_report.md` reviewed before committing; raw outputs never;
  - how to keep a run;
  - the prompt-versioning rule: never edit a released folder;
  - the resume behavior and Ctrl+C.
- [ ] **Step 2: Build the notebook.** Before writing any figure code, invoke the `dataviz` skill.
  - Cell 1 sets `RUN_ID = "<run_id>"` and `RESULTS_DIR = Path("..") / "results" / RUN_ID`, then calls `load_run_results(RESULTS_DIR)`.
  - Then come the 12 question cells of design 6.12, in order. Each has a Markdown heading stating its question, and one code cell that displays a table or one matplotlib figure. The notebook reads nothing outside `RESULTS_DIR` and holds no interpretation text.
- [ ] **Step 3: Verify the notebook on a fake run.** Run the pipeline integration test once with `--basetemp=<scratchpad>/nbcheck`, copy the produced results folder to `llm-trajectory-analysis/results/fake_check/`, and execute it with `uv run --with nbclient --with ipykernel jupyter-execute llm-trajectory-analysis/notebooks/run_report.ipynb`, with `RUN_ID` temporarily set to `fake_check`. Expected: no errors. Then delete `results/fake_check/` and restore `RUN_ID`. Commit the template **without outputs**.
- [ ] **Step 4: Add the documentation rows.**
  - `README.md`: in the repository layout, add `llm-trajectory-analysis/  # LLM-assisted trajectory analysis of raw DECODE data: configs/, scripts/, notebooks/, results/, findings/` and `src/nep_traj_analysis/  # its package`. Add the spec and the design to the Documentation list.
  - `CONTRIBUTION.md`: add one row to "Where code belongs" with the same description, plus "results and notebook outputs: aggregates only".
- [ ] **Step 5: Commit.** `docs(llm-trajectory-analysis): add area README, report notebook and repo docs`

---

### Task 16: Real-API smoke test, prompt review gate, and first pilot

**Files:** Create `tests/integration/test_traj_llm_smoke.py`.

- [ ] **Step 1: Write the smoke test.** Mark it `@pytest.mark.llm` and `@pytest.mark.skipif(os.environ.get("NEP_LLM_SMOKE") != "1", reason="opt-in: spends money")`. It builds a synthetic Parquet set of 2 trajectories (3 and 4 snapshots, with small Python files) and runs all three stages with the real client, at `coverage_ratio: 1.0`, `min_per_stratum: 0` and `max_cost_usd: 2.0`. It asserts that:
  - every latest status is `ok`;
  - `cost_usd` > 0 for every record;
  - the stage tables are non-empty;
  - `cross_trajectory_report.md` exists.
- [ ] **Step 2: Check it skips by default.** `uv run pytest tests/integration/test_traj_llm_smoke.py -v` → 1 skipped.
- [ ] **Step 3: Commit.** `test(llm-trajectory-analysis): add opt-in real-API smoke test`
- [ ] **Step 4: STOP and hold the prompt review.** Show the research owner the `trajectory_v1` and `synthesis_v1` files, plus one rendered prompt from a `prepare` run on the real DECODE data (`coverage_ratio` 0.02). Apply the changes they request. The prompts have not yet been released, so editing them in place is allowed. Commit the result.
- [ ] **Step 5: STOP, and ask the research owner before spending money.** With their approval, check the current prices and the structured-output limits against the live docs (design section 8). Then run the smoke test with `NEP_LLM_SMOKE=1`, and report the measured cost per trajectory.
- [ ] **Step 6: Pilot, only with their approval.** Run `annotate` and `synthesize` on the 2% pilot. Execute the notebook copy as `notebooks/<run_id>_report.ipynb`, and report the cost, the status counts and the location of the results to the research owner. Commit nothing from the pilot unless they ask.

---

## Self-review notes

**Spec coverage:** every section of the design maps to a task.

| Design section | Task |
|---|---|
| 6.2 Config | 1 |
| 6.3 Stage `prepare` | 3, 5, 6 and 12 |
| 6.4 Data validation | 4 |
| 6.5 Deterministic measurements | 6 |
| 6.6 Prompts | 7 |
| 6.7 Evidence for the open definitions | 7, 10 and 13 |
| 6.8 Request module | 8 |
| 6.9 Runner and `annotate` | 9 and 12 |
| 6.10 `synthesize` | 13 and 14 |
| 6.11 Run folders and metadata | 2, 12 and 14 |
| 6.12 Report notebook | 15 |
| 6.13 Windows, macOS and progress | 1 (CI matrix), 2, 7 and 9 |
| 6.14 Tests | every task, plus 16 |

**Additions to the design layout:** `stages.py` and `statistics.py` (see the File map). A smaller choice: `file_key` travels inside `WorkItem.params["_file_key"]` and is removed before sending.

**Type checks:** `WorkItem`, `latest_by_group`, `RunPaths`, `PromptSpec` and `TABLE_COLUMNS` are named the same in every task that uses them.

# EDA raw-data validation notebooks: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Focused, deterministic notebooks in `eda/notebooks/` that read the raw DECODE Parquet files directly. They
check and write out the schema, properties, assumptions and defects that matter for data cleaning, normalization and
transformation.

**Architecture:** One notebook per question (02–09). Each notebook runs cell by cell from a parameters cell at the
top. Code that two or more notebooks use lives in a small tested package, `src/nep_eda/`. No notebook writes data for
another notebook. Each notebook saves aggregate CSVs, an assumptions table and a provenance record to `eda/results/`,
and has a findings file in `eda/findings/`. `eda/findings/raw_data_register.md` gathers every assumption.

**Tech Stack:** Python 3.11, pandas 3.1, numpy, scipy (sparse connected components), rapidfuzz, tree-sitter 0.27
(Python, JavaScript and TypeScript grammars), Jupyter via nbclient.

**Spec:** the design agreed on 2026-12-11. It drew on `llm-trajectory-analysis/findings/run_0001.md` §5 and
`llm-trajectory-analysis/notebooks/run_0001_review.ipynb` (branch `feat/llm-trajectory-analysis`), and on the
data-engineering findings 01–03 (branch `feat/jiayi/data-engineering`).

## Global Constraints

- Raw input comes only from `data/raw/decode/*.parquet`. The dataset version must start with `881621221ba0`, the same
  data as the DE notebooks.
- All developers are read; the future test split is not held out. Every findings file says so.
- Every notebook starts with a parameters cell tagged `parameters`. Shared names: `RAW_DIR`, `RESULTS_DIR`, `SEED`,
  `EXPECTED_DATASET_VERSION`.
- Committed outputs are aggregates only. The rule covers notebook outputs, CSVs and findings: no code text, snippet
  text or user IDs.
- Thresholds are fixed in the parameters cell before the run, with 2–3 sensitivity values. No threshold is tuned to an
  outcome.
- Determinism: explicit sort keys, `np.random.default_rng(SEED)` for samples, and no timings in CSVs.
- Leads 3 (redaction) and 8–9 (LLM labels) are out of scope. Nothing reads LLM labels or makes LLM calls.
- No attribution in commits or files. Notebooks run with `PYTHONUTF8=1`.
- No new dependency beyond the `notebooks` and `parsing` extras, whose lines are copied from the DE branch.

## Review Focus

1. Null text fields (`outcome` has 1 null; `edit_snippet` has 4,710 and `edit_full_snippet` has 3,092): every text
   function must accept `None` and report it, not crash or count it as a match.
2. The one group that repeats 11 edit IDs inside itself: stream positions and group transitions must not invent a
   transition of a snapshot to itself.
3. Timestamp ties inside a stream: order by (timestamp, edit ID) everywhere, so the result does not depend on file
   order.
4. Texts without a trailing newline (49 % of files) and empty texts: line functions use the project's rule,
   `nep_eval.diffs.split_lines` (split on LF only; a last line without LF still counts), and add no phantom lines.
5. Leaks into committed outputs: `save_table` refuses long strings and ID-shaped values, and its unit test pins this.

---

### Task 1: Setup (done in this commit)

- [x] Worktree `.claude/worktrees/analysis-eda` on `analysis/eda`, with the raw Parquet files copied into the
      gitignored `data/raw/decode/`.
- [x] `pyproject.toml`: the `notebooks` and `parsing` extras added, then `uv sync --extra test --extra notebooks
      --extra parsing --link-mode=copy`.
- [ ] Commit `pyproject.toml`, `uv.lock` and this plan.

### Task 2: `nep_eda.raw` and `nep_eda.results`

**Files:** Create `src/nep_eda/__init__.py`, `src/nep_eda/raw.py`, `src/nep_eda/results.py`,
`tests/unit/eda/test_raw.py`, `tests/unit/eda/test_results.py`.

**Interfaces (produces):**
- `REQUIRED_COLUMNS: tuple[str, ...]`: the 14 raw columns.
- `load_raw(raw_dir: Path) -> tuple[pd.DataFrame, dict]`: rows plus `source_file` and `source_row`, read in file-name
  order. The dict holds `version` (the SHA-256 of `"name:sha256\n"` lines) and `files` (name, sha256, rows).
- `snapshot_table(rows: pd.DataFrame) -> pd.DataFrame`: one row per `edit_completion_id`, with `user_id`,
  `edit_timestamp`, `is_outcome` and `edit_full_file` from the earliest raw row (`source_file`, `source_row`), plus
  `n_rows` and `n_groups`.
- `save_table(table: pd.DataFrame, path: Path) -> None`: refuses any string cell longer than `MAX_LABEL_CHARS = 80`,
  and any value that matches a 32/36/64/86-character hex or UUID pattern. Writes UTF-8 CSV with LF line endings and no
  index.
- `save_provenance(path: Path, settings: dict, dataset: dict) -> dict`: `collect_provenance(REPO_DIR)` plus the
  dataset and the settings. Paths are written relative to the repository. JSON with sorted keys.

- [ ] Tests:
  - `test_version_scheme`: two tiny Parquet files; the version equals the SHA-256 of the listing.
  - `test_missing_column_raises`.
  - `test_snapshot_table_keeps_earliest_row`.
  - `test_save_table_refuses_long_text`, `test_save_table_refuses_ids`, `test_save_table_writes_lf`.
  - `test_provenance_paths_relative`.
- [ ] Implement, run `uv run --no-sync pytest tests/unit/eda -q`, and commit.

### Task 3: Notebook 02 `schema_and_keys` + findings

Content as in the design: column profile, ID formats, timestamps, keys, field ownership, `is_outcome`, `model`,
encoding, and published figures. Outputs: `results/02_schema_and_keys_*.csv`, assumptions, provenance, and
`findings/02_schema_and_keys.md`. Run, check twice, commit.

### Task 4: `nep_eda.streams` and `nep_eda.language`

**Interfaces (produces):**
- `build_streams(rows: pd.DataFrame) -> pd.DataFrame`: one row per snapshot (`edit_completion_id`, `user_id`,
  `edit_timestamp`, `stream_id`, `stream_pos`), sorted by (`stream_id`, `stream_pos`). Streams are the connected
  components of groups that share an edit ID. Stream IDs are numbered by (first timestamp, first edit ID), and
  positions by (timestamp, edit ID). Asserts one developer per stream.
- `snapshot_family(text: str) -> str`: one of `"python"`, `"js_ts"` or `"tie"`. Compare the key (error-byte share,
  number of ERROR and MISSING nodes) for the Python grammar against the smaller of the JavaScript and TypeScript keys;
  the lower key wins.
- `even_sample(snapshots: pd.DataFrame, per_stream: int) -> pd.DataFrame`: the rows at positions
  round(linspace(0, n-1, min(n, per_stream))) of each stream.
- `vote_family(families: pd.DataFrame) -> pd.DataFrame`: per `stream_id`, `n_python`, `n_js_ts`, `n_tie` and
  `family` (the majority, ties ignored; `"unknown"` when equal). Splitting the sample from the vote lets notebook 03
  parse every snapshot once and derive both the all-snapshot and the sampled family. (Changed from the single
  `stream_family` of the first draft.)

- [ ] Tests:
  - `test_streams_join_overlapping_groups`.
  - `test_stream_positions_order_by_time_then_id`.
  - `test_streams_cross_developer_raises`.
  - `test_repeated_id_in_group_counted_once`.
  - `test_family_python`, `test_family_js`, `test_family_ts`, `test_family_tie_on_garbage`.
  - `test_even_sample_positions`, `test_vote_family`.
- [ ] Implement, test and commit.

### Tasks 5–10: Notebooks 03–08 (one task each, each with findings)

03 `groups_and_streams`, 04 `outcome_fields`, 05 `cross_group_outcomes`, 06 `edit_snippets`, 07 `full_file_windows`,
08 `file_identity`. The content of each is in the design. Each task: write the notebook, run it, write the *What we
see* cells and the findings, run it twice for determinism, check, commit.

### Task 11: Shared flags and notebook 09 `returns`

Move the window and cut checks of 07, and the signature of 08, into `nep_eda`, but only the functions 09 really uses.
Each move gets a unit test, and 07/08 are re-run to show unchanged CSVs. Then write notebook 09 and its findings.

### Task 12: Register and README

`findings/raw_data_register.md` is built from all `results/NN_*_assumptions.csv`. `eda/README.md` gains the notebook
list, the conventions and `nep_eda`.

## Verification (every task)

- `uv run --no-sync pytest tests/unit/eda -q`.
- `PYTHONUTF8=1 uv run --no-sync jupyter-execute --inplace eda/notebooks/NN_*.ipynb`, run twice; the CSVs must be
  byte-identical.
- grep for garbled characters, ID patterns and attribution before each commit.

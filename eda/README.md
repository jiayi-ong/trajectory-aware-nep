# EDA and data validation

This area explores and validates the **raw coding sequences**, before any preprocessing. Everything here is committed so the analysis can be read and checked by others.

**A self-contained stage that informs data engineering.** Every claim rests on the notebooks here. Ideas from earlier exploratory data engineering are credited as leads where they came from, and never used as evidence. The EDA decides the data-level matters: what each field means, which observations are invalid and dropped, what is imputed (nothing), how streams are formed, and how each step is labelled. The choices that belong to data engineering (sessions, cuts by edit distance, collapsing states, targets, splits) get facts and flags with their sizes, not decisions.

## Layout

| Folder | Contents |
|---|---|
| `notebooks/` | `NN_<topic>.ipynb`: one exploratory or validation step per notebook, committed with its outputs. |
| `findings/` | `NN_<topic>.md`: the written findings of the notebook with the same prefix. |
| `results/` | `NN_<topic>_<table>.csv`: small aggregate tables produced by that notebook. |
| `figures/` | `NN_<name>.svg`: concept figures that the notebook with the same prefix links to. They explain a method and show no result. |

The shared `NN_<topic>` prefix links a notebook to its findings and tables. Read `findings/` in order for the full record of the EDA.

## Raw-data validation notebooks (02–12)

These notebooks check the raw DECODE data directly. Each one reads the raw Parquet files itself: no notebook reads another notebook's output. Every assumption they test is collected in [`findings/raw_data_register.md`](findings/raw_data_register.md), grouped by topic, with what each implies. The verdicts, the EDA's data-level decisions and the flags for data engineering are in [`findings/consolidated_findings_and_decisions.md`](findings/consolidated_findings_and_decisions.md). Start there.

| Notebook | Question | Leads (run_0001 §5) |
|---|---|---|
| `02_schema_and_keys` | Columns, value formats, keys, which entity each field belongs to, text encoding, published counts | — |
| `03_groups_and_streams` | Overlap, pieces (streams of shared snapshots), ordering, the gap valley, content shared across developers, language family | — |
| `04_outcome_fields` | What the outcome fields hold; each group's own outcome; is the outcome y₀? | 1 (a–c) |
| `05_cross_group_outcomes` | Outcome fields on shared snapshots (a random permutation); recovery by elimination and its consistency; `is_outcome` as the request state | 1 (d), 5 |
| `06_edit_snippets` | What `edit_snippet` and `edit_full_snippet` are, and whose they are on shared rows | 6 |
| `07_full_file_windows` | Windows into large files; snapshots truncated at the end or start; sensitivity of the rules | 4 |
| `08_file_identity` | Do streams interleave files? Merge points, signatures, A-B-A returns by shape, the y₀ witness | 2 |
| `09_returns` | What kinds of events clear returns are | 7 |
| `10_completion_events` | Stitching request-linked pieces; where each y₀ sits; the label of every step | 1, 5 |
| `11_redaction` | Do redaction placeholders create edits that never happened? Which copy of a snapshot to keep | 3 (a) |
| `12_cleaning_funnel` | The EDA's cleaning together: what is left, is it lost evenly, and how large is each flag for data engineering? | — |

**Configuration.** The first code cell of each notebook (tagged `parameters`) holds every setting as an `UPPER_CASE` constant. The same names are used everywhere: `RAW_DIR`, `RESULTS_DIR`, `SEED`, `EXPECTED_DATASET_VERSION`, `NOTEBOOK`, then the notebook's own thresholds. Each run saves `results/NN_<topic>_provenance.json` with:
- the settings;
- the git commit;
- the dataset version: the SHA-256 over `name:sha256` lines of the Parquet files, the same scheme as `nep_traj_analysis.decode`.

**Shared code.** A function moves to `src/nep_eda/` (with tests in `tests/unit/eda/`) only when two or more notebooks use it:

| Module | Contents |
|---|---|
| `raw` | `load_raw` (rows and dataset version), `snapshot_table` |
| `streams` | `build_streams` (pieces: connected components of groups that share snapshots), `stitch_streams` (joins pieces whose request links are clean continuations) |
| `language` | `snapshot_family`, `even_sample`, `vote_family`, `error_key`, `parse` |
| `outcomes` | `own_outcomes` (a group's outcome from its unshared rows), `texts_without`, `shared_copies`, `leftover`, `recover_by_elimination`, `contradicted` (the consistency pass) |
| `events` | `resolve_outcomes` (one y₀ per group: own, recovered or representative), `place_events` (with the request check), `label_steps` |
| `capture` | `starts_mid_line` (windows), `ends_mid_line`, `distinct_neighbours`, `truncation_runs` (truncation at the end or start) |
| `transitions` | `similarity`, `kept_pairs` (kept vs merge-created), `capture_flagged`, `return_steps` (A-B-A returns), `change_shape` |
| `redaction` | `flip_kind`, `classify_change` (redaction flips between two texts), `choose_copy` (one text per snapshot) |
| `results` | `save_table` (refuses long text and ID-shaped values), `assumption_status`, `save_provenance` |
| `histograms` | `log_edges` (bars for whole numbers on a log axis), `draw_log_histogram`, `draw_histogram`, `mark_value` |

**Histograms.** Wherever a notebook examines a distribution, a histogram stands next to its table, with bars narrow enough to show the features the text relies on. On a log axis, the area of a bar is its share of the values.

**Running.** `PYTHONUTF8=1 uv run --extra notebooks --extra parsing jupyter-execute --inplace eda/notebooks/NN_<topic>.ipynb`. Most notebooks run in a few minutes on a laptop; 07, 09 and 12 take longest.

**Assumption tables.** Each notebook ends with `results/NN_<topic>_assumptions.csv`. Its columns are `id`, `statement`, `test`, `exceptions`, `cases`, `informs` and `status`. The status rule is the same everywhere:
- **holds** with no exception;
- **holds with exceptions** below 1 % of the cases;
- **fails** at 1 % or more;
- **cannot test** with no cases.

## Findings files

Each findings file has these sections, so that what was observed stays separate from what it is taken to mean:

1. **Question**: what the notebook set out to check.
2. **Data read**: the source, its version or checksum, and the split if splits exist.
3. **Observations**: what the data shows, with the numbers.
4. **Interpretation**: what we think the observations mean, and how sure we are.
5. **Implications**: the EDA's decisions, and the facts and flags handed to data engineering.

## What may be committed

- **Aggregates only**: counts, distributions and summary statistics. This applies to the CSVs in `results/` **and to the saved notebook outputs**. No code text and no raw developer or user IDs.
- Raw data stays in `data/raw/` at the repository root. `data/` is gitignored and is never committed.

## Rules

- Each notebook runs top to bottom from a fresh kernel, using only the files it declares.
- When a validation check or transformation becomes stable and is reused, move it into `src/nep_data/` with unit tests, and call it from the notebook.
- Record in the findings which data each notebook read. The raw data may later be split into train, validation and test. A preprocessing choice that was made after looking at data now in the test split must say so.

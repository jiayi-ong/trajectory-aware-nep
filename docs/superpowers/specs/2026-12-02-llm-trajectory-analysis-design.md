# LLM-assisted trajectory analysis: design (v1)

Date: 2026-12-02. Status: approved by the research owner on 2026-12-02.
Source requirements: [`docs/llm-assisted-trajectory-analysis.md`](../../llm-assisted-trajectory-analysis.md), called "the analysis spec" below.

## 1. Intent

The NEP project needs defensible rules for splitting raw DECODE coding sequences into coherent trajectory segments and for normalizing them, before they are used for training and evaluation. The analysis spec describes how to collect that evidence:
1. Validate the raw records.
2. Describe each trajectory with deterministic measurements.
3. Have an LLM read each whole trajectory and label its objectives, phases, context switches, returns, rollbacks and outcome relationships, each with evidence.
4. Compare those labels with the deterministic features across trajectories.

Three things in particular are **not yet defined, and this module's outputs should inform them**:
- the formatting-normalization rule;
- the vocabulary of outcome-relation labels;
- the list of cleansing and normalization recommendation actions.

The module therefore treats them as open questions to gather evidence on, not as fixed inputs.

This design is a small, self-contained sub-module that runs the analysis on a stratified sample of DECODE trajectories. It calls the Claude API concurrently, and it tracks cost, progress, retries and resume. Raw outputs stay local. Aggregate findings, and a notebook that reports them, can be pushed to the repository. It is a research prototype: every step should be easy to audit, and nothing beyond what the analysis needs is built.

## 2. Goals, non-goals, anti-goals

**Goals**
- Validate the raw data before any semantic analysis. Export rule-identified flags and failure rates with explicit denominators.
- Draw a reproducible stratified sample of eligible trajectories, with a configurable coverage ratio.
- Compute the deterministic group, snapshot and transition tables, except for parser-based measures (section 6.5).
- Make one whole-trajectory LLM call per sampled trajectory, concurrently, returning schema-constrained JSON with evidence references and confidence labels.
- Produce evidence that informs the three open definitions (section 6.7).
- Flatten the LLM outputs into linked tables. Render a per-trajectory report from the same records. Compute cross-trajectory statistics, and make one synthesis call that interprets them.
- Keep every run in folders named by its run ID, described by one metadata file. Keep raw, large or sensitive outputs separate from the aggregate findings that may be committed.
- Provide a notebook that reports a run's findings, one question per cell.
- Run the same CLI on Windows and macOS, with simple progress lines. Record cost, usage, status and raw response for every call, and resume without repeating finished calls.

**Non-goals for v1** (all listed again in section 10)
- Syntax status, structural (AST) diffs, and deterministic changed-symbol extraction.
- Windowed analysis of long trajectories. Trajectories over the size limit are dropped instead.
- Retention and persistence measurement, and the normalization-horizon comparison.
- Building the normalized dataset itself. That is the job of `data_engineering/` and `src/nep_data/`.
- The Message Batches API, agent frameworks, and multi-model routing.

**Anti-goals** (outcomes that would make this a failure even if it runs)
- LLM labels that cannot be traced to specific snapshots, transitions or outcome variants.
- Reports or notebooks whose numbers differ from the tables they summarize. Counts invented by the model.
- Frequencies without denominators or coverage, or pooled across strata without weighting.
- Raw records silently repaired, or rows silently dropped from a sequence.
- A different model silently substituted, or retries repeated until an output parses.
- LLM boundary labels driven by the same features they are later tested against.
- Starter vocabularies presented as findings, when they were only the labels the model was offered.
- Code text or user IDs in committed files.

## 3. Constraints

- **Provider.** Claude, through the official `anthropic` Python SDK. No agent framework.
- **Repository rules.** `CLAUDE.md` and `CONTRIBUTION.md` apply: typed dataclass configs; plain Google-style docstrings; tests for all `src/` code, with independently derived expected values; no data or raw outputs committed. Committed results and notebook outputs contain **aggregates only**, as in `eda/README.md`. The one exception is `boundary_points.csv` (section 6.10, amended 2026-12-03): numeric features per labelled transition, with no code and no transition, developer or user IDs.
- **Data use.** DECODE is anonymized, and its terms do not prohibit AI processing. `user_id` is still never placed in a prompt.
- **Platforms.** The CLI must work unchanged on Windows and macOS (section 6.13). CI runs on Linux, CPU only, with no network and no API key.
- **Leakage.** The LLM produces *retrospective* labels, so it may see the whole trajectory, including later snapshots and outcomes. These labels must never become predictor inputs.

## 4. Approaches

**Framework or plain SDK.** The work is a fixed sequence: one independent call per trajectory, then one synthesis call. The model never chooses its own steps. The `anthropic` SDK already retries 429, 5xx and connection errors with backoff, reports token usage on every response, and supports schema-constrained output. LangChain, Google ADK and the Claude Agent SDK would add a layer between the researcher and the exact prompt and response, without any capability this task needs. **Decision: plain SDK.**

**How the parallel calls are made** (the user picked A):

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | A thread pool with the synchronous client, N calls in flight. The main thread appends each finished call to JSONL. | Results in minutes, which suits prompt iteration and calibration on small samples. Works the same on every OS and in notebooks. Full price. |
| B | Message Batches API: one batch keyed by group ID, then poll and download. | 50% cheaper, and Anthropic handles rate limits. Results take minutes to hours, which slows iteration. Resume means tracking batch IDs. |
| C | Both, switched by config. | Fast iteration plus cheap full runs, but two transports to test, and the second is speculative until a full run is planned. |

Request building and response parsing do not depend on the transport, so adding B later is an isolated change.

## 5. Decisions made with the research owner

1. **Unit.** One trajectory is one `outcome_completion_id` group.
2. **Row semantics.** Each row is one snapshot: `edit_full_file` is the full-file code captured at `edit_timestamp`.
3. **`is_outcome`.** This is the authors' definition: the edit event is an AI-generated code completion.
   - It does not mark a terminal, accepted or correct state.
   - A group with no `True` rows is not invalid.
   - `edit_timestamp` later than `outcome_timestamp` is not a contradiction.
   - Within-row outcome mismatches are a separate schema inconsistency, to be flagged and investigated, not excluded automatically.
4. **Eligibility.** Drop trajectories with fewer than 2 snapshots or more than 80,000 characters in total (summed `edit_full_file`). The 99th percentile is 83,576. There is no separate snapshot-count cap.
5. **Sampling.** Stratified by snapshot count, with a configurable coverage ratio. The default is **2%**.
6. **Syntax status.** Omitted.
7. **Independent labels (option a).** The prompt shows code, diffs and order only, with no timestamps and no computed measures. Diff size stays visible, because the diffs are shown.
8. **Raw input.** A folder of Parquet files, concatenated.
9. **Open definitions are outputs.** The formatting-normalization rule, the outcome-relation labels and the recommendation actions are informed by the run (section 6.7). They are not fixed in advance.
10. **Run folders.** Outputs go to folders named by run ID, with one metadata file describing the run.
11. **Isolation.** Raw and large outputs are kept apart from consolidated reports, aggregate tables and notebooks. The aggregate findings can be pushed to GitHub.
12. **Notebook.** A simple notebook reports each run's findings, cell by cell.
13. **CLI.** It works on Windows and macOS and shows simple progress.
14. **Concurrency.** Approach A, a thread pool.
15. **Provider.** Claude, with no agent framework.

## 6. Design

### 6.1 Layout

```
llm-trajectory-analysis/                     # committed area, like eda/ and data_engineering/
  README.md                              # purpose, how to run on Windows and macOS, what may be committed
  configs/example.yaml
  scripts/run.py                         # --config PATH --stage prepare|annotate|synthesize
  notebooks/run_report.ipynb             # template: set RUN_ID, run top to bottom
  notebooks/<run_id>_report.ipynb        # executed copy for each run worth keeping
  results/<run_id>/                      # consolidated, aggregate-only: safe to commit (section 6.11)
  findings/<run_id>.md                   # the researcher's written findings (eda/ section format)
src/nep_traj_analysis/                   # reusable code, tested
  config.py  decode.py  validation.py  sampling.py  measures.py
  prompts.py  request.py  runner.py  annotations.py  reports.py  synthesis.py  run_files.py
  prompts/
    trajectory_v1/  system.md  user.md  schema.json
    synthesis_v1/   system.md  user.md  schema.json
outputs/llm-trajectory-analysis/<run_id>/    # raw and large outputs: gitignored (section 6.11)
data/raw/decode/*.parquet                # input: gitignored
tests/unit/test_traj_*.py                # one file per module, plus a tiny synthetic DECODE Parquet fixture
```

Responsibilities of the modules:
- `config.py`: `TrajectoryAnalysisConfig` dataclasses, loaded with `nep_eval.config.load_config`.
- `decode.py`: reads the Parquet set, adds source locators and parsed columns, and forms ordered trajectories.
- `validation.py`: validation rules, flags, the column profile and the failure-rate summary.
- `sampling.py`: eligibility, strata, the stratified sample and inclusion probabilities.
- `measures.py`: the deterministic group, snapshot and transition tables, and the candidate formatting rules.
- `prompts.py`: the prompt catalog. It loads versioned prompt folders, normalizes and hashes them, and renders them.
- `request.py`: one API call, covering parameters, streaming, status, usage and cost.
- `runner.py`: the thread pool, append-only records, resume, the cost cap and progress lines.
- `annotations.py`: validates LLM JSON and flattens it into the NLP tables.
- `reports.py`: per-trajectory Markdown from the tables.
- `synthesis.py`: cross-trajectory statistics, the synthesis call and the cross-trajectory report.
- `run_files.py`: resolves the two run folders, writes `run_metadata.yaml`, and maps group IDs to safe file names.

The package reuses existing code: `nep_eval.config.load_config` and `save_config`, `nep_eval.diffs` (`split_lines`, `unified_diff_text`, `line_work`), `nep_eval.store` (`append_records`, `read_jsonl`) and `nep_eval.provenance.collect_provenance`. It does not modify `nep_eval`. `anthropic` is added as an optional extra, `llm = ["anthropic"]`, and only `request.py` imports it.

### 6.2 Config

A single YAML file is loaded into frozen dataclasses with the existing `load_config`. There are no implicit defaults: every field appears in `example.yaml`. Relative paths are resolved against the repository root, so the script works from any working directory.

```yaml
run_id: decode_pilot_001
description: "Pilot: 2% stratified sample, trajectory_v1, Opus 5.5 at high effort"
dataset_dir: data/raw/decode            # every *.parquet file in it, sorted by name
output_root: outputs/llm-trajectory-analysis       # raw run folders (gitignored)
results_root: llm-trajectory-analysis/results      # consolidated run folders (committable)
sampling:
  sampling_seed: 20261202
  coverage_ratio: 0.02          # share of *eligible* trajectories, applied per stratum
  min_snapshots: 2              # drop below this
  max_trajectory_chars: 80000   # drop above this (summed edit_full_file)
  strata_edges: [2, 4, 9, 22]   # strata [2,4) [4,9) [9,22) [22,inf) on snapshot count
  min_per_stratum: 10
llm:
  model: claude-opus-5-5
  effort: high
  max_tokens: 32000
  concurrency: 4
  sdk_max_retries: 4            # SDK-level retries of 429, 5xx and connection errors
  max_attempts: 2               # run-level attempts per trajectory, for api_error only
  timeout_s: 600
  max_cost_usd: 50.0            # no new calls start past this running total
  progress_interval_s: 30       # heartbeat line while calls are running
  trajectory_prompt: trajectory_v1
  synthesis_prompt: synthesis_v1
  prices_usd_per_mtok:          # copied from the pricing page; record the date read
    input: 4.00
    output: 20.00
    cache_write: 5.00
    cache_read: 0.40
  prices_source: "https://platform.claude.com/docs/en/about-claude/pricing, read <date>"
```

### 6.3 Stage `prepare`

Each step is a separate function:

1. **Load.** Read every `*.parquet` file in `dataset_dir`, sorted by name, and concatenate them. Record each file's name, SHA-256 and row count. The dataset version is the SHA-256 of that list. Add the source locators `source_file` and `source_row`. Raw columns are never modified. Parsed values go into new columns (`edit_ts_parsed`, `is_outcome_parsed`, and so on).
2. **Validate** all rows (section 6.4).
3. **Form trajectories.** Group by `outcome_completion_id`. Order each group by parsed `edit_timestamp`, breaking ties by `edit_completion_id`. Ties are flagged and kept. Rows become `S0..Sn`. No row is ever dropped from a sequence.
4. **Group measures** for every group (section 6.5).
5. **Eligibility.** A group is eligible only if it has at least `min_snapshots` snapshots, at most `max_trajectory_chars` characters, and no `error`-severity validation flag. `drop_reason` is `too_few_snapshots`, `too_long` or `validation_error`, `;`-joined when several apply.
6. **Stratified sampling** over the eligible groups.
   - Within stratum h, with N_h eligible groups, draw n_h = min(N_h, max(min_per_stratum, round(coverage_ratio · N_h))) by simple random sampling without replacement.
   - The generator is `numpy.random.default_rng(sampling_seed)`, applied to the sorted group IDs.
   - Each sampled group records π_h = n_h / N_h. Pooled frequencies are weighted by 1/π.
7. **Snapshot and transition tables** for the sampled groups. Running only `prepare` with `coverage_ratio: 1.0` produces them for every eligible group at no API cost.
8. **Render prompts** for the sampled groups to `prompts/<file_key>.txt`. These are exactly what will be sent, and they can be read before any money is spent.

### 6.4 Data validation (`validation.py`)

The rules follow the analysis spec's "Data validation" section and are versioned as `VALIDATION_VERSION = "validation_v1"`. Validation records findings and never repairs a record. Each rule has a stable ID, a severity and a recommended treatment.

**Severities**
- **`error`**: the record is unusable, because it cannot be placed or its content is contradictory. The whole group becomes ineligible, since removing one row would invent a gap.
- **`warning`**: a valid observation that needs an uncertainty label or investigation. The group stays eligible.
- **`info`**: a recorded observation, not a defect.

**Dataset level: `columns.csv`.** One row per column, with its dtype, null count, empty-string count and literal-placeholder count.
- The placeholders are a fixed, versioned list: `None`, `none`, `null`, `NULL`, `nan`, `NaN`, `N/A`, `n/a`, and `""` after stripping.
- In code fields, a placeholder is counted but not treated as missing, because a file can legitimately contain `None`.
- For timestamp columns, the profile also records the detected representation (numeric seconds, numeric milliseconds, string with a time zone, or string without one) and the number of parse failures.
- Missing required columns stop the run.

**Rules**

| Rule ID | Scope | Check | Severity | Treatment |
|---|---|---|---|---|
| `V_ID_MISSING` | row | `outcome_completion_id` or `edit_completion_id` is null, empty or a placeholder | error | exclude group |
| `V_TS_UNPARSEABLE` | row | `edit_timestamp` does not parse in the detected representation | error | exclude group |
| `V_TS_MIXED_REPR` | dataset | timestamps mix representations (s and ms, or zone-aware and naive) | error | stop and ask |
| `V_CODE_MISSING` | row | `edit_full_file` is null (an empty string is a valid empty file) | error | exclude group |
| `V_BOOL_UNPARSEABLE` | row | `is_outcome` is not in {True, False, "true", "false", 0, 1} | error | exclude group |
| `V_ID_CONFLICT` | group | rows share an `edit_completion_id` but differ in content | error | exclude group |
| `V_ID_DUPLICATE` | group | rows share an `edit_completion_id` and are identical | warning | label uncertain |
| `V_ID_CROSS_GROUP` | dataset | an `edit_completion_id` appears in more than one group | warning | investigate |
| `V_TS_TIE` | group | snapshots share an `edit_timestamp` | warning | label uncertain (ordering ambiguity) |
| `V_META_USER` | group | more than one distinct `user_id` | warning | investigate |
| `V_META_MODEL` | group | more than one distinct `model` | warning | investigate |
| `V_SNIPPET_EDIT` | row | `edit_snippet` or `edit_full_snippet` is not contained verbatim in `edit_full_file` | warning | investigate |
| `V_OUTCOME_ROW` | row | `outcome_snippet` or `outcome_full_snippet` is not contained in the same row's `outcome_full_file` | warning | investigate |
| `V_NO_AI_COMPLETION` | group | no row has `is_outcome = True` | info | none |
| `V_EDIT_AFTER_OUTCOME` | row | `edit_timestamp` is later than `outcome_timestamp` | info | none |
| `V_SYNTAX_NOT_CHECKED` | dataset | syntax status is not measured in v1 | info | none |

Repeated code under different `edit_completion_id` values is not a duplicate; it is measured as `identical_to_prev`. Timestamp gaps mean unobserved intervals, not inactivity.

**Timestamps.** v1 uses only the order of timestamps and their differences, so a consistent but unknown time zone changes no measure. Naive timestamps stay naive, and the summary says so. Mixed representations stop the run instead of being guessed.

**Outputs**
- `validation_flags.csv` (raw folder): `rule_id`, `severity`, `scope`, `group_id`, `edit_completion_id`, `source_file`, `source_row`, `field`, `evidence` (a short description with no code), `recommended_treatment`.
- `validation_summary.csv` (results folder): one row per rule, with `rule_id`, `severity`, `description`, `denominator_kind` (rows, groups or dataset), `denominator`, `n_affected`, `rate`. Unusable records (errors) are kept distinct from valid observations that need labels (warnings).

### 6.5 Deterministic measurements (definitions)

Each definition also goes into the docstring of the function that computes it.

**`groups.csv`**: one row per group, all 5,831. Columns:
- `group_id`, `file_key`;
- `n_rows`, `n_unique_snapshots`, `n_consecutive_duplicates`, `total_chars`;
- `first_ts`, `last_ts`, `span_s`, `n_timestamp_ties`;
- `n_user_ids`, `n_models`, `n_ai_completions`, and `n_outcome_variants_<field>` for each of the four outcome fields;
- `n_validation_errors`, `n_validation_warnings`;
- `eligible`, `drop_reason`, `stratum`, `sampled`, `inclusion_prob`.

**`snapshots.csv`**: one row per snapshot of a sampled group. Columns:
- `group_id`, `snapshot_id` (`S<i>`);
- source locators: `edit_completion_id`, `source_file`, `source_row`;
- `edit_timestamp` (raw), `gap_s`, `is_ai_completion`, `chars`, `lines`;
- `identical_to_prev`, `edit_snippet_in_file`;
- `outcome_variant_id` (`O<k>`), `outcome_row_consistent`;
- `sim_to_final`.

**`transitions.csv`**: one row per consecutive pair, `T<i>` = `S<i-1>` → `S<i>`.
- **Basic measures:** `gap_s`, `lines_added`, `lines_removed`, and `line_work` (from `nep_eval.diffs.line_work`).
- **`normalized_churn`** = `line_work / (lines(a) + lines(b))`. It lies in [0, 1] and is NaN when both texts are empty. NaN cases are counted.
- **`char_similarity`** = `rapidfuzz.fuzz.ratio(a, b) / 100`.
- **`nearest_earlier_id`** and **`nearest_earlier_similarity`**: the most similar snapshot among `S0..S<i-2>`.
- **`restores_earlier`**: the new snapshot exactly equals a non-adjacent earlier one. This marks a rollback *candidate*.
- **Candidate formatting rules.** These are versioned as `FORMAT_RULES_VERSION = "fmt_candidates_v1"`. None of them is "the" rule: section 6.7 compares them.

  | Rule | Normalization applied before comparing |
  |---|---|
  | `fmt_trailing` | line endings to LF; strip trailing whitespace per line |
  | `fmt_intraline` | `fmt_trailing`, plus collapse whitespace runs *inside* lines, keeping leading indentation |
  | `fmt_all_ws` | `fmt_intraline`, plus strip leading indentation and drop blank lines |

  For each rule there are two columns. `<rule>_only` is true when `line_work > 0` but the texts are equal after normalization. `<rule>_substantive_line_work` is `line_work` on the normalized texts.

  `fmt_all_ws` deliberately ignores indentation. Indentation changes behavior in Python, so if the data contains Python, this rule should disagree with the LLM labels on block changes. The comparison will show whether it does.

### 6.6 Prompt catalog and the trajectory prompt

Each prompt is a folder `prompts/<name>/` containing three files:
- `system.md`: the fixed instructions.
- `user.md`: a `string.Template` with `$`-placeholders.
- `schema.json`: the structured-output schema.

`prompts.load_prompt(name)` reads the files as UTF-8, converts CRLF to LF (section 6.13), and returns the texts plus one SHA-256 over them. The name and hash go into every response record, and resume refuses to continue if they changed. **A released prompt folder is never edited.** A change gets a new name, such as `trajectory_v2`. `schema.json` is the single source of truth for all vocabularies, and a unit test checks that every enum value is defined in `system.md`.

**`trajectory_v1` system prompt**
- It requires whole-trajectory interpretation: temporal phases, non-adjacent comparisons, reversals, recurrent contexts and outcome relationships. Per-snapshot descriptions joined together are not enough.
- It defines the tags, with their inclusion criteria, and the confidence levels `high`, `medium`, `low` and `unknown`. Confidence levels are defined by evidence, not as probabilities.
- It defines the evidence reference format: `S<i>`, `T<i>`, `O<k>`.
- It states these rules:
  - labels describe evidence, not discard decisions;
  - several compatible tags may apply;
  - file identity is inferred, never confirmed;
  - snapshots are observations, so no edit may be invented across the gaps between them;
  - an AI completion event (`is_outcome`) is not a terminal, accepted or correct state;
  - persistence, syntactic validity and correctness are separate judgments;
  - neither the last snapshot nor any outcome is assumed to be correct.
- For the provisional vocabularies (section 6.7), it tells the model to describe what it sees in its own words *first*, and to use `other` when no starter label fits.

**`trajectory_v1` user message**
- A header giving the snapshot count.
- For each `S<i>`: whether it is an AI completion event; the full `edit_full_file`, or "identical to `S<i-1>`" for a consecutive duplicate; and `edit_snippet`.
- For each `T<i>`: the unified diff.
- The distinct outcome variants `O<k>` (`outcome_full_file`), with the snapshots that carry each one.
- Snapshot pairs whose order is ambiguous, without their times.

**Never in the prompt:** timestamps, gaps, any computed measure (churn, similarity, the formatting-rule columns, `restores_earlier`, `nearest_earlier_*`), `user_id`, or `model`.

**Output schema (`trajectory_v1/schema.json`).** Within each object, descriptive fields come before label fields, so the model describes the evidence before it picks a label.
- `contexts[]`: `context_id` (`C<j>`), `description`, `confidence`, `evidence_refs[]`.
- `phases[]`: `phase_id` (`P<j>`), `context_id`, `start_snapshot`, `end_snapshot`, `intent_summary`, `confidence`, `evidence_refs[]`.
- `transitions[]`: exactly one entry per `T<i>`.
  - `rationale`;
  - `tags[]`, from `functional_addition`, `behavior_change`, `formatting_only`, `incomplete_edit`, `refactor`, `rollback`, `context_switch`, `context_return`, `no_change`, `uncertain`;
  - `boundary` (`none`, `phase_boundary` or `context_switch`), `confidence`, `evidence_refs[]`, `alternative_explanation`;
  - `formatting_note` and `formatting_aspects[]` (provisional, section 6.7). These are filled in whenever the transition contains any formatting change, including mixed transitions.
- `links[]`: `from_snapshot`, `to_snapshot`, `rationale`, `kind` (`context_return`, `rollback` or `recurrence`), `confidence`, `evidence_refs[]`.
- `group_behavior[]`: `rationale`, then a tag from `steady_progression`, `exploratory_deviation` or `mixed_context`, with its `scope`, `confidence` and `evidence_refs[]`.
- `outcome_alignment[]`: one entry per `O<k>`. `relation_description` (free text), `provisional_relation` (provisional, section 6.7), `confidence`, `evidence_refs[]`.
- `quality_flags[]`: one of `suspected_truncation`, `outcome_mismatch`, `ordering_ambiguity` or `missing_context`, with a target ref, `rationale` and `confidence`.
- `recommendations[]`: `action_description` (free text), `provisional_action` (provisional, section 6.7), `targets[]`, `rationale`, `confidence`.
- `uncertainties[]`: free text.

### 6.7 Evidence for the three open definitions

For each open definition there is a provisional starter vocabulary that includes `other`, a free-text field the model fills first, and a table that compares the two. None of the provisional vocabularies is presented as a finding. They are versioned as `provisional_v0` inside `schema.json`. The final vocabularies are decided by the researcher, from this evidence, and adopted in the next prompt version.

| Open definition | Evidence collected | Aggregate output (results folder) |
|---|---|---|
| Formatting-normalization rule | Three deterministic candidate rules (section 6.5); the LLM's `formatting_only` tag; `formatting_aspects[]` from `indentation`, `trailing_whitespace`, `line_endings`, `blank_lines`, `line_wrapping`, `spacing_within_lines`, `quote_style`, `import_order`, `comments_only`, `other`; and a `formatting_note`. The model never sees the rule columns. | `formatting_rules.csv`: for each candidate rule, the counts of agreement with the LLM `formatting_only` tag (both, rule only, LLM only, neither), per stratum and pooled. `formatting_aspects.csv`: aspect counts. |
| Outcome-relation labels | `relation_description` (free text), then `provisional_relation` from `matches_final`, `matches_earlier_snapshot`, `extends_final`, `diverges`, `unknown`, `other`. | `outcome_relations.csv`: provisional-label counts, including `other`, with denominators. |
| Recommendation actions | `action_description` (free text), then `provisional_action` from `split_at`, `link_episodes`, `collapse_redundant`, `exclude_snapshots`, `exclude_trajectory`, `flag_only`, `other`. | `recommendation_actions.csv`: provisional-action counts, including `other`, with denominators. |

The synthesis call (section 6.10) reads the free-text descriptions and proposes revised vocabularies, each with definitions and example group IDs. It reports no counts, because every number comes from the tables.

### 6.8 Request module (`request.py`)

- **`build_params(prompt, user_text, config) -> dict`** sets `model`, `max_tokens`, `system`, `messages` and `output_config = {effort, format: json_schema}`. It sends no `thinking` field, because Claude Opus 5.5 always thinks adaptively and effort is the control. It sends no sampling parameters and no `fallbacks`.
- **`call_model(client, params, pricing) -> dict`** streams the request, because `max_tokens` is large: `client.messages.stream(...)`, then `get_final_message()`. It returns one record with these fields:
  - `status`, `request_id`, `started_utc`, `finished_utc`, `latency_s`, `stop_reason`;
  - `usage` (input, output, cache-creation and cache-read tokens);
  - `cost_usd`, `raw_text`, `parsed`, `error_type`, `error_message`.
- **Cost** = Σ tokens × price / 10⁶ over the four usage fields. Thinking tokens are billed as output and are already included in `output_tokens`.
- **Statuses**:
  - `ok`;
  - `invalid_output`: the JSON does not parse, or the reference checks fail;
  - `max_tokens`;
  - `refusal`, with `stop_details` saved;
  - `api_error`: a 429, 5xx, connection or timeout error that persists after the SDK's retries.

  Errors 400, 401, 403 and 404 are defects in the config or the code. They **stop the run**.
- **No refusal fallback, on purpose.** The SDK guidance would enable server-side `fallbacks` by default. That would silently relabel some trajectories with a different model and confound the label set.

### 6.9 Runner (`runner.py`) and stage `annotate`

**Runner.** `run_calls(items, call_fn, responses_path, concurrency, max_attempts, max_cost_usd, progress_interval_s)`. `call_fn` is injected, so tests can pass a fake.
- **Concurrency.** At most `concurrency` calls are in flight, and new work is submitted lazily.
- **Writing.** The main thread waits on completions with `wait(..., timeout=progress_interval_s, return_when=FIRST_COMPLETED)`. It appends each finished record to `responses.jsonl` with `append_records`. There is a single writer, so no locking is needed. Records are keyed by `group_id` and `attempt_index`, never by arrival order.
- **Resume.** `read_jsonl` tolerates a truncated tail. Groups whose latest status is final (`ok`, `invalid_output`, `max_tokens`, `refusal`) are skipped. `api_error` groups are retried while `attempt_index < max_attempts`. Malformed answers are never resampled.
- **Consistency on resume.** The config saved in `run_metadata.yaml` must equal the current config, ignoring `concurrency`, `max_cost_usd`, `progress_interval_s` and `description`. The prompt hashes and the sampled group list must also match. Any difference raises an error.
- **Cost cap.** The running total includes earlier sessions. Once it passes `max_cost_usd`, no new calls start. Calls already in flight finish and are saved.
- **Interrupting.** The first Ctrl+C stops new submissions, waits for in-flight calls to finish, and saves them, since they are already paid for. A second Ctrl+C exits at once, and only those in-flight calls are lost; resume redoes them.
- **Progress.** Section 6.13.

**Stage `annotate`.**
1. **Call** the model for each sampled trajectory, using its rendered prompt.
2. **Validate** each `ok` response:
   - every `S`, `T`, `O`, `C` and `P` reference exists;
   - there is exactly one entry per `T<i>`;
   - phases are contiguous ranges within the trajectory.

   A failure changes the status to `invalid_output` and records the reasons. The response is not resampled.
3. **Flatten** the responses into five tables in the raw folder. Every row carries `run_id`, `group_id`, `prompt_name` and `prompt_sha`, and evidence refs are joined with `;`.
   - `llm_contexts.csv` and `llm_segments.csv`.
   - `llm_links.csv`: one row per transition boundary, including `none`, and one row per non-adjacent link.
   - `llm_annotations.csv`: one row per tag assignment. Columns: `scope`, `target_ref`, `tag`, `tag_kind` (`behavior`, `episode`, `quality_flag`, `formatting_aspect`, `outcome_relation`), `confidence`, `rationale`, `evidence_refs`, `alternative_explanation`.
   - `llm_recommendations.csv`.
4. **Per-trajectory reports** (`reports.py`) go to `reports/<file_key>.md` in the raw folder. They are rendered only from the tables and the validated JSON. Their fixed sections:
   - scope and integrity: validation flags and status;
   - objectives and phases;
   - transition evidence;
   - boundaries and recurrence;
   - outcome alignment;
   - cleansing and normalization recommendations;
   - uncertainties.

   If a trajectory has no valid response, its sections read "unknown: no valid LLM response (status X)".

### 6.10 Stage `synthesize`

1. **Statistics** (`synthesis.py`) are computed from the joined tables and written as aggregate CSVs to the **results** folder:
   - `coverage.csv`: per stratum, the total, dropped by reason, eligible, sampled, and counts per response status.
   - `validation_summary.csv`: copied from `prepare`. It also includes the rates restricted to the sampled groups.
   - `segment_sizes.csv`: distribution counts of phases per trajectory and of snapshots per phase.
   - `tag_frequencies.csv`: per scope, with explicit denominators, per stratum and pooled, both unweighted and weighted by 1/π.
   - `reversals.csv`: `rollback` and `context_return` links per trajectory, as a distribution.
   - `boundary_features.csv`: for each LLM boundary label, the n, mean and quantiles (p10, p25, p50, p75, p90) of `gap_s`, `normalized_churn`, `char_similarity` and each rule's `substantive_line_work`, plus the rate of `restores_earlier`. This is the core evidence on whether change-point features recover the reviewed boundaries. The model never saw these features.
   - `boundary_points.csv` (amended 2026-12-03): one row per labelled transition of an ok group, with `group_id`, `boundary_label`, the same features and `restores_earlier`, and no transition ID. It lets the report notebook pair two features of the same transition (its part 7) and resample whole trajectories for its tests (parts 6 and 7). It is the one per-transition table in the results folder. It is written apart from the other statistics, so it is not part of the synthesis input or the report.
   - `formatting_rules.csv`, `formatting_aspects.csv`, `outcome_relations.csv` and `recommendation_actions.csv` (section 6.7).
   - `uncertainty.csv`: the share of `low` and `unknown` confidence, and of `uncertain` tags.
   - `cost_summary.csv`: calls by status, total tokens and cost, and latency quantiles.
2. **Synthesis call** (`synthesis_v1`), through the same `request.py`. Its input is the statistics as CSV text, plus a compact summary per trajectory: contexts, phases, links, the free-text outcome and action descriptions, and formatting notes. The prompt forbids quoting code. It returns JSON with fixed sections:
   - patterns;
   - exceptions;
   - uncertainty and coverage;
   - implications for segmentation;
   - implications for resampling and normalization;
   - formatting-rule evidence;
   - proposed outcome-relation labels, with definitions and example group IDs;
   - proposed recommendation actions, with definitions and example group IDs;
   - representative and ambiguous trajectories to review.

   The model reports no counts. If the prompt would exceed the context window, the stage stops with a clear error. The raw response goes to `synthesis_responses.jsonl` in the raw folder.
3. **`cross_trajectory_report.md`** (results folder) embeds the statistics tables verbatim, followed by the synthesis sections, clearly labeled as LLM interpretation. Drill-down references name group IDs and the matching `file_key`. The per-trajectory reports themselves stay in the raw folder, which is local.

### 6.10a Stage `pool` (amended 2026-12-10)

An optional stage, with no API calls, that gives the report a cumulative view: the results tables recomputed on every run up to and including this one, as one sample. Committed results can't be merged for this: they are aggregates, from which a trajectory sampled by two runs can't be removed. The stage therefore reads the raw folders.

1. **Select runs.** Every raw run folder whose run ID sorts at or before this run's. A run is pooled only if it has finished `annotate` and matches this run in the dataset version, `min_snapshots`, `max_trajectory_chars`, `strata_edges`, the rule and vocabulary versions, the trajectory prompt name and hash, the model and the effort. Other runs are skipped and recorded with the reason. This run must have finished `annotate`.
2. **Each trajectory once.** A group sampled by several runs keeps the rows and answer of the earliest run whose latest answer is `ok`. Without one, it keeps the latest run with any answer, and otherwise the latest run that sampled it. `sampled` is the union of the runs' samples; the runs' populations (`group_id`, `eligible`, `stratum`) must be identical.
3. **Same statistics.** The step 1 tables of section 6.10 and `boundary_points.csv` are computed by the same code as `synthesize`. The weights of section 6.3 still apply: each run is a stratified simple random sample of the same eligible population, so within a stratum no group is more likely than another to be in the union, and `N_h / n_ok,h` is computed on the pooled answered groups. `cost_summary` counts every annotate attempt of every pooled run.
4. **Write** `results/<run_id>/cumulative/`: the tables, `boundary_points.csv` and `pool_metadata.yaml` (pooled runs with their sample, answered and supplied counts and cost, skipped runs, duplicate groups and the run kept, the shared settings, provenance). There is no synthesis call and no report. The stage refuses if the folder exists, and changes no run folder.

### 6.11 Run folders, metadata and what may be committed

Every run has two folders with the same `<run_id>`:

```
outputs/llm-trajectory-analysis/<run_id>/        # RAW: gitignored; row-level, code-bearing or large
  run_metadata.yaml  run.log
  columns.csv  validation_flags.csv
  groups.csv  snapshots.csv  transitions.csv
  prompts/<file_key>.txt
  responses.jsonl  synthesis_responses.jsonl
  llm_contexts.csv  llm_segments.csv  llm_links.csv  llm_annotations.csv  llm_recommendations.csv
  reports/<file_key>.md

llm-trajectory-analysis/results/<run_id>/        # CONSOLIDATED: aggregates, plus boundary_points.csv; safe to commit
  run_metadata.yaml
  columns.csv  validation_summary.csv  coverage.csv  segment_sizes.csv  tag_frequencies.csv
  reversals.csv  boundary_features.csv  boundary_points.csv  formatting_rules.csv  formatting_aspects.csv
  outcome_relations.csv  recommendation_actions.csv  uncertainty.csv  cost_summary.csv
  cross_trajectory_report.md
  cumulative/                                    # optional, written by stage pool (section 6.10a)
    pool_metadata.yaml  validation_summary.csv  boundary_points.csv  <the step 1 tables>
```

**`run_metadata.yaml`** is the one file that describes the run. `run_files.py` writes the same content to both folders. (Amended 2026-12-10: provenance no longer records a `git_dirty` flag; commit code changes before running a stage. Run metadata written earlier still has the key.)

```yaml
run_id: decode_pilot_001
description: "Pilot: 2% stratified sample, trajectory_v1, Opus 5.5 at high effort"
created_utc: ...
config: {...}                   # the full resolved config
provenance:                     # nep_eval.provenance.collect_provenance() + anthropic version
  git_commit: ...
  ...
dataset: {dir: ..., version: <sha256>, files: [{name, sha256, rows}, ...]}
versions: {validation: validation_v1, format_rules: fmt_candidates_v1, vocabularies: provisional_v0,
           prompts: {trajectory_v1: <sha256>, synthesis_v1: <sha256>}}
stages:                         # each stage adds its own section when it finishes
  prepare: {finished_utc, n_groups, n_eligible, dropped_by_reason, sampled_by_stratum, flags_by_severity}
  annotate: {sessions: [{started_utc, finished_utc, calls, cost_usd}], status_counts, total_cost_usd}
  synthesize: {finished_utc, cost_usd}
```

**Rules**
- Stages write row-level, code-bearing and large files **only** to the raw folder, and aggregate tables **only** to the results folder. The one exception is `boundary_points.csv` (section 6.10): one row per labelled transition, holding only numeric features, the boundary label and the group ID.
- Every results-folder table is checked when written, and a test checks it again: no table may have a denylisted column, such as `user_id`, any `edit_*` or `outcome_*` code field, `rationale`, `*_description`, `formatting_note`, `transition_id` or `snapshot_id`. The ID columns are denylisted so that no table can be keyed by snapshot or transition. (Amended 2026-12-03: an earlier version said a test also refused tables with one row per transition; the check has always been by column. `boundary_points.csv` has one row per transition but no transition ID.)
- Group IDs may appear in the results folder, as drill-down references in the cross-trajectory report. They are not developer or user IDs.
- **Committing is the researcher's choice.** Results folders of scratch runs can simply be deleted. Before committing, review `cross_trajectory_report.md`, because it is model prose: the prompt forbids code quotes, but nothing guarantees it.
- Each stage fails fast if the inputs it needs are missing. It refuses to overwrite its own outputs, except for appending to `responses.jsonl` on resume and adding its own `stages` section to `run_metadata.yaml`.

### 6.12 Report notebook

`llm-trajectory-analysis/notebooks/run_report.ipynb` is a template. Its first cell sets `RUN_ID`. It reads **only** `llm-trajectory-analysis/results/<RUN_ID>/`, so anyone with the repository can run it without raw data. Its saved outputs are aggregates, plus the per-transition scatter plots of `boundary_points.csv` (amended 2026-12-03). To keep a run, save an executed copy as `notebooks/<run_id>_report.ipynb` and commit it with the results folder. (Amended 2026-12-10: the first cell also sets `SCOPE`. `"cumulative"` reads `results/<RUN_ID>/cumulative/` (section 6.10a) instead; parts 9, 10 and 12 then omit the synthesis text, which exists per run only. An executed copy of that view is saved as `notebooks/<run_id>_cumulative_report.ipynb`.) The researcher writes the interpretation in `findings/<run_id>.md`, using `eda/README.md`'s five sections, which keeps observation separate from interpretation.

Each cell answers one question, with a Markdown heading and a table or a simple matplotlib figure. Interpretation goes in the findings file, not the code.

1. Run overview: description, model, prompts, dataset version, sample per stratum, total cost and status counts.
2. Data validation: failure rates by rule and severity, with denominators.
3. Coverage and exclusions per stratum.
4. Segment sizes.
5. Transition-tag frequencies, unweighted and weighted.
6. Boundary labels against deterministic features. This is the core question.
7. Formatting-normalization evidence: agreement of each candidate rule with the LLM labels, and the formatting aspects found.
8. Outcome relations: provisional-label counts, and the synthesis's proposed labels.
9. Recommendation actions: provisional-action counts, and the proposed actions.
10. Uncertainty and failures.
11. Synthesis narrative, shown as LLM interpretation.
12. Cost and latency.

### 6.13 Running on Windows and macOS, and progress

**One command on both systems.** Run it from any directory inside the repository:

```
uv run python llm-trajectory-analysis/scripts/run.py --config llm-trajectory-analysis/configs/example.yaml --stage prepare
uv run python llm-trajectory-analysis/scripts/run.py --config llm-trajectory-analysis/configs/example.yaml --stage annotate
uv run python llm-trajectory-analysis/scripts/run.py --config llm-trajectory-analysis/configs/example.yaml --stage synthesize
uv run python llm-trajectory-analysis/scripts/run.py --config llm-trajectory-analysis/configs/example.yaml --stage pool   # optional (6.10a)
```

**Portability rules**
- **Paths.** Only `pathlib` is used. Relative config paths are resolved against the repository root, which is found from the package location, so the working directory does not matter.
- **Encoding and line endings.** Every text read and write uses `encoding="utf-8"`, because the Windows default code page would corrupt code text. Text files are written with `newline="\n"`.
- **Prompt hashes.** Prompt files are normalized from CRLF to LF before hashing and sending. With `core.autocrlf=true`, which is set on the development machine, Windows checks them out with CRLF. Without normalization, the hashes and prompts would differ across systems, and a run started on one could not be resumed on the other. For the same reason, the committed `cross_trajectory_report.md` is normalized from CRLF to LF when the notebook loads it (amended 2026-12-10); before, its sections could not be found in a Windows checkout.
- **File names.** Per-group file names use `file_key = "g_" + sha256(group_id)[:16]`. This avoids characters that Windows forbids, reserved names such as `CON`, collisions that differ only in case (macOS and Windows file systems ignore case by default), and long paths. The mapping is kept in `groups.csv`.
- **Threads, not processes.** This avoids the spawn and fork differences between systems.
- **Credentials.** The SDK reads `ANTHROPIC_API_KEY`, or a profile from `ant auth login`, the same way on both systems.

**Progress.** Plain log lines go to the console and `run.log`. There is no new dependency, and the lines also work inside notebooks.
- `prepare` prints one line per step, with counts and elapsed time:
  ```
  validate: 53,614 rows, 0 errors, 412 warnings (4.2 s)
  ```
- `annotate` prints one line per finished call:
  ```
  [37/98 | ok 35 | failed 2] g_3fa1c09e2b7d4410 ok 41.2s in 7.1k out 5.3k $0.18 | total $6.42 | ~12 min left
  ```
  It prints a heartbeat every `progress_interval_s` while nothing finishes:
  ```
  waiting: 4 in flight, longest 95 s
  ```
  The time-left estimate is the remaining count divided by the observed completion rate, and it is labeled as an estimate.

**Verification.** The tests run locally on Windows during implementation, and on Linux in CI. CI also runs on macOS (`macos-latest` is added to the matrix, as approved).

### 6.14 Tests

All tests run in CI, with no network, and every expected value is derived by hand.
- **`decode`:** sorted file order, source locators, ordering and tie-breaking, on a tiny synthetic Parquet fixture with fake IDs.
- **`validation`:** one handmade case per rule, both triggered and not triggered. The cases cover the `None` placeholder in code, mixed timestamp representations stopping the run, and the denominators.
- **`sampling`:** eligibility, including `validation_error`; allocation with the floor; seed determinism, including with shuffled rows; π.
- **`measures`:** churn; all three formatting rules, including an indentation-only change that only `fmt_all_ws` ignores; `restores_earlier`, `nearest_earlier_*`, and empty-text NaN.
- **`prompts`:**
  - every `S`, `T` and `O` ID appears in the rendered prompt;
  - no timestamp, gap, measure or `user_id` value appears;
  - every enum value is defined in `system.md`;
  - the same hash comes out for LF and CRLF copies of a prompt;
  - the hash changes when the content changes.
- **`request`:** the cost formula, and status mapping from fake final messages.
- **`runner`:** a fake `call_fn` completing out of order; resume and `max_attempts`; the cost cap; a truncated tail; Ctrl+C draining in-flight calls, simulated by raising `KeyboardInterrupt` from the wait.
- **`annotations`:** handwritten JSON produces the expected rows, and a missing transition or an unknown reference produces `invalid_output`.
- **`reports`:** all fixed sections are present, and a failed trajectory gets "unknown" sections.
- **`run_files`:**
  - `run_metadata.yaml` is identical in both folders;
  - `file_key` is stable and file-name safe;
  - the denylist test on results tables passes;
  - the example config's `output_root` is gitignored and its `results_root` is not.
- **Manual smoke test** (marked `llm`, not in CI): 2–3 real trajectories end to end. It confirms streaming plus structured output on the chosen model, and that the recorded cost matches the console.

## 7. Calls I made (please check)

1. **Placement.** A new committed area, `llm-trajectory-analysis/`, holds the configs, the script, the notebooks, the results and the findings, beside `eda/` and `data_engineering/`. The code and prompts are in `src/nep_traj_analysis/`. The raw run folders are in `outputs/llm-trajectory-analysis/`. The repository's `configs/` gitignore test does not scan this area, so the package's own test checks both roots.
2. **Three stages** behind one script. Validation, the sample and the rendered prompts can be inspected before money is spent.
3. **Results are always written to `llm-trajectory-analysis/results/<run_id>/`, and committing them is your choice.** The alternative was a separate `publish` stage. I chose the simpler option.
4. **Aggregate-only results:** no row per snapshot or transition, and no rationales. Group IDs are allowed, as drill-down references.
5. **Validation severity.** An `error` makes the whole group ineligible, because removing a row would invent a gap. The rule list and the placeholder list are mine, drawn from the spec's checklist.
6. **Allocation.** Proportional, with a floor of 10 per stratum, and 1/π weighting. The coverage ratio applies to the eligible trajectories (about 4,900), which gives about 100 trajectories at 2%.
7. **Prompt content.** Full snapshots, with consecutive duplicates collapsed; unified diffs; `edit_snippet`; distinct `outcome_full_file` variants; an AI-completion marker; and ambiguous-order pairs without times. The other outcome fields are only checked deterministically.
8. **Three candidate formatting rules**, plus starter vocabularies that include `other`, with descriptions written before labels. Starter labels can anchor the model even so. The `other` rate and the free-text descriptions are how anchoring would show up.
9. **Model.** `claude-opus-5-5` at high effort, with a $50 cost cap. A rough guess, not a measurement: $15–30 per 2% run.
10. **No refusal fallback**, and **no prompt caching**.
11. **Ctrl+C** drains in-flight calls and saves them, because they are already paid for.
12. **CI matrix.** Add `macos-latest` to `.github/workflows/ci.yml` beside `ubuntu-latest` (approved). Windows is verified by local runs on the development machine. It can be added to the matrix later.

## 8. Left to the builder

- The exact Markdown layout and column order, within the stated columns.
- The wording of the prompts, within the content required in sections 6.6 and 6.7. Prompts are a methodological artifact, so the first version is reviewed with the research owner before the first paid run.
- How CI gets `anthropic` for the `request` tests: an extra in the workflow, or tests that avoid importing it.
- Before the first paid run, checking against the live docs: structured-output schema limits, current prices, and streaming support for the chosen model.
- The real timestamp representation, which is inspected and recorded in `columns.csv`. If it is ambiguous, stop and ask.
- Figure styling in the notebook, using the `dataviz` skill.

## 9. Open questions

None. The builder-check questions were answered and are recorded in section 5. The CI matrix (section 7, item 12) was approved for macOS.

## 10. Excluded from v1 (intentionally)

- Syntax status, structural (AST) diffs, and deterministic changed-symbol extraction. These were the research owner's decision, and validation records `V_SYNTAX_NOT_CHECKED`.
- Trajectories over 80k characters are dropped. There is no windowed analysis and no reconciliation across windows.
- Retention and persistence measures, and the normalization-horizon comparison (snapshot count, elapsed time, edit magnitude). These are the next step, built on these tables.
- The Message Batches transport, prompt caching, and a pre-run token or cost estimate. `prepare` reports prompt characters only.
- Repeated LLM runs to measure label agreement, and confidence intervals for frequencies. With about 100 trajectories, frequencies are descriptive.
- An ablation with timestamps in the prompt. This can be added later as a `trajectory_v1_ts` prompt run on the same sample.
- A per-user sampling cap. User concentration has not been checked.
- Automatic notebook execution per run. A researcher saves the executed copy by hand.
- Change-point and clustering experiments on the boundary features. These belong in a later notebook that reads these tables.

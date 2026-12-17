# LLM-assisted trajectory analysis

This area runs the trajectory analysis of [`docs/llm-assisted-trajectory-analysis.md`](../docs/llm-assisted-trajectory-analysis.md) on raw DECODE data. Deterministic code validates, samples and measures the trajectories, and Claude labels a stratified sample of them. The results inform the formatting-normalization rule, the outcome-relation labels and the recommendation actions. The design is [`docs/superpowers/specs/2026-12-02-llm-trajectory-analysis-design.md`](../docs/superpowers/specs/2026-12-02-llm-trajectory-analysis-design.md). Code comments cite its sections as "design N".

## Layout

| Location | Contents |
|---|---|
| `configs/` | Run configs. `example.yaml` is the commented template. |
| `scripts/run.py` | The entry point of group runs (trajectory_v1). It runs one stage of one run. |
| `scripts/label_windows.py` | The entry point of window runs (trajectory_v2 and v3); see [Window labelling](#window-labelling-trajectory_v2-and-trajectory_v3). |
| `notebooks/run_report.ipynb` | Report template in 13 parts (see [The report notebook](#the-report-notebook)). It reads only `results/<run_id>/`, or its `cumulative/` folder. |
| `results/<run_id>/` | Aggregate tables, run metadata and the cross-trajectory report, plus `boundary_points.csv`: one row of numeric features per labelled transition. These can be committed. |
| `results/<run_id>/cumulative/` | The same tables for every run up to this one, each trajectory once (see [Pooling runs](#pooling-runs)). These can be committed. |
| `findings/<run_id>.md` | The researcher's interpretation of a run. |
| `../src/nep_traj_analysis/` | The package: decoding, validation, sampling, measures, prompts, requests, statistics, discrimination tests, pooling and stages. |
| `../outputs/llm-trajectory-analysis/<run_id>/` | Raw run outputs: row-level, code-bearing and large files. This folder is gitignored and is never committed. |

## Setup

```
uv sync --extra test --extra llm
```

The `llm` extra installs the `anthropic` SDK, `python-dotenv` and `jsonschema`. Only `annotate` and `synthesize` call the API; `prepare` needs no credentials.

**Credentials.** Put your API key in a `.env` file at the repository root (not in this folder):

```
ANTHROPIC_API_KEY=sk-ant-...
```

- `.env` is gitignored. Never put the key in a config file or anything committed.
- Before `annotate` and `synthesize`, `scripts/run.py` adds the file's variables to the environment and logs their names, never their values.
- A variable already set in your environment wins over the file. To use the file's key, unset the environment one.
- Without `.env`, set `ANTHROPIC_API_KEY` in the environment instead, or use a saved SDK profile.
- If no credentials are found, the stage stops before making any call.

## Running a run

Copy `configs/example.yaml`, give it a new `run_id` and a description, and check `dataset_dir`. Then run the three stages in order. Each command is the same on Windows and macOS, and works from any folder in the repository:

```
uv run python llm-trajectory-analysis/scripts/run.py --config llm-trajectory-analysis/configs/example.yaml --stage prepare
uv run python llm-trajectory-analysis/scripts/run.py --config llm-trajectory-analysis/configs/example.yaml --stage annotate
uv run python llm-trajectory-analysis/scripts/run.py --config llm-trajectory-analysis/configs/example.yaml --stage synthesize
```

Read a few files in `prompts/` after `prepare`, before you spend money on `annotate`. They are exactly what is sent to the model.

Commit code changes before running a stage. `run_metadata.yaml` records the git commit, which identifies the code only if all of it was committed; nothing records uncommitted changes.

| Stage | API calls | Writes to the raw folder | Writes to the results folder |
|---|---|---|---|
| `prepare` | none | `columns.csv`, `validation_flags.csv`, `groups.csv`, `snapshots.csv`, `transitions.csv`, `prompts/<file_key>.txt`, `run.log` | `columns.csv`, `validation_summary.csv`, `run_metadata.yaml` |
| `annotate` | one per sampled trajectory | `responses.jsonl`, the five `llm_*.csv` tables, `reports/<file_key>.md` | the `annotate` section of `run_metadata.yaml` |
| `synthesize` | one | `synthesis_prompt.txt`, `synthesis_responses.jsonl` | the aggregate tables, `boundary_points.csv`, `cross_trajectory_report.md` |
| `pool` (optional) | none | a line in `run.log` | `cumulative/`: the aggregate tables, `boundary_points.csv` and `pool_metadata.yaml`, for every run up to this one |

`run_metadata.yaml` is written to both folders. It holds the full config, the git commit, the dataset checksums, the rule and prompt versions, and a summary of each stage.

Running `prepare` alone with `coverage_ratio: 1.0` gives the deterministic tables for every eligible trajectory at no cost.

## Pooling runs

`--stage pool` recomputes the results tables on all runs to date as one sample, and writes them to `results/<run_id>/cumulative/`. It makes no API calls. Run it after `annotate`, with the config of the newest run:

```
uv run python llm-trajectory-analysis/scripts/run.py --config llm-trajectory-analysis/configs/run_0002.yaml --stage pool
```

- **Which runs.** Every run in the raw output folder whose run ID sorts at or before this one, so a pool never changes when later runs are added. The results folders can't simply be merged: their tables are aggregates, from which a trajectory sampled twice can't be removed. So the pool reads the raw run folders, which must be present on the machine.
- **Only runs that measured the same way.** A run is pooled only if it matches this run's dataset version, eligibility settings (`min_snapshots`, `max_trajectory_chars`, `strata_edges`), rule and vocabulary versions, trajectory prompt and its hash, model and effort. Coverage, seed and budget may differ. Any other run, or one that hasn't finished `annotate`, is skipped; the log and `pool_metadata.yaml` say why.
- **Each trajectory once.** A trajectory sampled by several runs keeps the answer of the earliest run whose latest answer is `ok`. Without one, it keeps the latest run's answer. `pool_metadata.yaml` lists these trajectories and the run kept for each.
- **The weights still hold.** Each run draws a simple random sample within each stratum, from the same eligible trajectories. Within a stratum, no trajectory is more likely than another to be in the union, so the response-adjusted weights (`N_h / n_ok,h`) apply to the pooled sample unchanged.
- **Cost** in `cost_summary.csv` counts every annotate call of every pooled run, including the calls on trajectories sampled twice.
- **No synthesis.** The pool has no cross-trajectory report: the synthesis model interprets one run at a time.
- **Provenance.** `pool_metadata.yaml` records the git commit. Commit your changes before running it, so that the commit holds the code that produced the folder.
- Like the other stages, `pool` refuses to overwrite: delete `cumulative/` to redo it.

## Resuming and stopping

- **Re-run `annotate` to resume.** It calls only the trajectories without a final answer. A trajectory with an `invalid_output`, `refusal` or `max_tokens` answer is not called again; one with only `api_error` attempts is retried, up to `max_attempts` attempts in total. The LLM tables and the reports are rebuilt from `responses.jsonl` after each session.
- **Resuming checks the config and prompts.** The config must be unchanged, except for `description`, `llm.concurrency`, `llm.max_cost_usd` and `llm.progress_interval_s`. The prompt files must also be unchanged.
- **Ctrl+C.** The first Ctrl+C stops new calls and waits for the calls already in flight, which are saved. A second Ctrl+C exits at once; calls still in flight are lost, but they are retried on the next run.
- **Cost cap.** `annotate` stops starting new calls once the run's total cost reaches `llm.max_cost_usd`.
- **Refusals.** `annotate` also stops starting new calls after the first refused call. A refusal usually comes from the prompt rather than the input, so the other calls would most likely be refused too. The API bills some refusal categories, and repeated refusals can get the model suspended for the organization. Ask for the evidence behind a label, never for the model's reasoning or a written account of following the prompt's rules, and do not tell the model that its answers will train another model.
- **Stages never overwrite their outputs.** `prepare` refuses to run in a folder that already holds a prepared run. `synthesize` refuses if the report exists. To redo it, delete `cross_trajectory_report.md`. A saved synthesis answer is reused if its input is unchanged. Re-running `synthesize` also writes any results table added to the code since; run_0001's `boundary_points.csv` was added this way, reusing the saved answer at no cost.

## Window labelling (trajectory_v2 and trajectory_v3)

Runs from `run_0003` on label **windows of clean streams** rather than groups, following the EDA. The design is [`docs/superpowers/specs/2026-12-13-stream-window-labelling-design.md`](../docs/superpowers/specs/2026-12-13-stream-window-labelling-design.md).

- **Input:** the clean streams of `nep_data`. Build them first; see [`data_engineering/README.md`](../data_engineering/README.md#clean-streams).
- **What is labelled:** each window shows up to 16 steps of one stream, plus up to 2 context steps before them. The prompt shows the first state and then one diff per step, with a facts line where the records show an AI completion or an anonymization difference.
- **What the model returns** depends on the prompt; each prompt has its own answer module in `src/nep_traj_analysis/windows/`:
  - `trajectory_v2` (`answers.py`, runs `run_0003` and `run_0004`): for each step, a boundary (`none`, `phase_boundary` or `context_switch`), tags and file identity, plus the window's phases and contexts. Answers whose boundaries disagree with their phases are recorded as `invalid_output`.
  - `trajectory_v3` (`answers_v3.py`, runs `run_0007` and `run_0008`): for each step, whether it starts a new objective (`intent_change`: `yes`, `no` or `unclear`), the file identity, the edit kind, the observed changes that support these labels, the preceding and current objective, and an uncertainty note. No phases, contexts or tags. The label table adds `cut`, which is `yes` when a step starts a new objective or moves to a different file, `no` when it does neither, and `unclear` otherwise; a segment is one objective. Rule breaks of the prompt are listed per row, not enforced.
- **Schema enforcement:** `api_schema` in the run config. With `true` (v3), the API enforces the schema while the model writes; with `false` (v2), the schema is appended to the system prompt. Every answer is checked locally either way.
- **Which developers:** windows are drawn only from **reserved developers**, which are a seeded 10 % hash rule plus their whole content clusters. The list is written to the raw folder as `reserved_developers.csv`. Data engineering keeps these developers out of its test split. Keep `sampling.seed` the same across runs: it also decides who is reserved.
- **Fresh windows:** `sampling.exclude_runs` lists earlier runs whose drawn windows cannot be drawn again, so that a new prompt is measured on windows nobody has read. `run_0007` excludes `run_0003`'s windows.
- **Stages:** two, with no synthesize, pool or report stage:

```
uv run python llm-trajectory-analysis/scripts/label_windows.py --config llm-trajectory-analysis/configs/run_0003.yaml --stage prepare
uv run python llm-trajectory-analysis/scripts/label_windows.py --config llm-trajectory-analysis/configs/run_0003.yaml --stage annotate
```

  - `prepare` writes `windows.csv`, `steps.csv` and `prompts/` to the raw folder, and `windows_by_stratum.csv` to the results folder.
  - `annotate` writes `responses.jsonl` and `labels.csv` to the raw folder, plus `phases.csv` and `contexts.csv` for v2.
- **Joining labels:** `labels.csv` has one row per step, keyed by `source_key` and `target_key`, so it joins the clean `steps` table directly. Labels with `is_context` true come from context steps.
- **Repeat runs:** `run_0004` repeats `run_0003`, and `run_0008` repeats `run_0007`, with the same windows and prompts, to measure how stable the labels are.
- **Runs without labels:** `run_0005` and `run_0006` used the wording of `trajectory_v3` at commit `8151488`, which asked for a `rationale` before the labels and said that the labels would train a cheaper detector. The API refused every call (stop reason `refusal`, category `reasoning_extraction`), so they hold no labels.
- **Review:** `notebooks/run_0003_pilot_review.ipynb` reads both runs' raw folders and the clean streams, and writes aggregate tables (`pilot_*.csv`) to `results/run_0003/`. The interpretation is in `findings/run_0003.md`.
  `notebooks/run_0007_pilot_review.ipynb` does the same for `run_0007` and `run_0008`, and also reads the step locations of data-engineering notebook 02; its interpretation is in `findings/run_0007.md`.
  Its section 8 compares both runs with a blind second reading of 76 steps, whose locked labels sit in the raw folder (`run_0007/blind_review/`).
- **Human labelling:** any window-labelling run can get a blind human sheet; see [Human labelling](#human-labelling). `run_0007` has one, `run_0007_h1`.

## Human labelling

An optional step after a window-labelling run: people label chosen steps of the run on a blind sheet, and their answers are scored against the run's labels and can complete them. The design is [`docs/superpowers/specs/2026-12-14-human-labelling-design.md`](../docs/superpowers/specs/2026-12-14-human-labelling-design.md); the code is `src/nep_traj_analysis/human/`.

1. **Configure a sheet** in `configs/sheets/<sheet_name>.yaml`:
   - `runs`: one run, or a run and its repeat;
   - `draw.stratify_by`: a label field, such as `intent_change`. A step's stratum is its label, or `both <label>` / `runs differ` over two runs;
   - `draw.quotas`: a number of steps, or `all`, per stratum;
   - `draw.max_per_window` and `draw.seed`;
   - `assign`: who labels which items, or `null` for everyone labelling every item. With `labellers: [L1, L2, L3, L4, L5]`, `per_item: 3` and a `seed`, each item goes to 3 of the 5 labellers, and each stratum is spread over them (`human/assign.py` states the rule). 100 items then give each labeller 60 items, and each pair of labellers 30 shared items. Each labeller also gets their own seeded order of windows, so that tiring or learning the rules does not fall on the same items for everyone.

   The strata and quotas set the use:
   - **reinforce what the model is sure of:** quotas on the strata where the runs agree;
   - **let people decide where it is unsure:** `all` on `both unclear` and `runs differ`;
   - **a full audit:** `all` everywhere.

   A sheet has its own config, so a run's config stays as it was run.
2. **Build the sheet:** copy `notebooks/human_sheet.ipynb` to `<sheet_name>_sheet.ipynb`, set `CONFIG`, and run it with `PYTHONUTF8=1 uv run --extra notebooks jupyter-execute --inplace <notebook>`. It draws the items and rebuilds every window from the clean streams. It stops if a window differs from the prompt the runs sent by a single byte. It writes three things to `<output_root>/<first run>/human/<sheet_name>/`:
   - `sheet/labelling_sheet.html`: one self-contained page with:
     - each window as the prompt shows it;
     - the full file before and after each step to label;
     - the prompt's rules, word for word;
     - a form with one fixed choice per enum field of the prompt's schema, plus a checkbox "the written rules do not settle this step".

     The form follows from the prompt version, so a new version needs no new code. The page holds no labels, strata or window IDs. A rebuild gives the same bytes.
   - `key/items.csv`, `key/provenance.json` and, with `assign`, `key/assignment.csv`: keep these from the labellers.
   - an empty `responses/` folder.
3. **Send the page** to each labeller, with a neutral code (L1, L2, ...); with `assign`, the codes of the config. Without `assign`, everyone labels every item. With it, a labeller types their code and the page lists only their items; a code without items shows a message, which catches typos. The page holds dataset code: share it only with the labellers, and never publish it.
4. **Collect the exports:** each labeller exports one JSON file from the page. Save it in `responses/`, one file per labeller; a newer export replaces the older file.
5. **Review:** copy `notebooks/human_review.ipynb` to `<sheet_name>_review.ipynb`, set `CONFIG` and `RULES`, and run it.
   - Each rule set in `RULES` is applied to the same answers: majority or unanimous, the fewest votes, whether `unclear` is a vote or an abstention, whether the run's label votes, and which confidence levels count. The default, "humans decide", takes the majority of the people's answers and only scores the model against it.
   - It measures:
     - human vs human agreement;
     - each run vs the consensus, by stratum and weighted back to the frame;
     - each run vs each labeller;
     - the flagged steps;
     - human answers that break the prompt's rules.
   - It writes the final labels to `review/`: the consensus where people agree, `unclear` where they dispute, otherwise the run's label, with a source column per field. Aggregate tables go to `results/<first run>/human/<sheet_name>/`.

## Prompt versions

Prompts live in `src/nep_traj_analysis/prompts/<name>/`. Every answer is checked locally against its prompt's `schema.json`, including patterns and enums. An answer that breaks the schema is recorded as `invalid_output`, with the failing fields. The API can enforce a schema only if it compiles to a small enough grammar. `trajectory_v1`'s schema is too large, so it is appended to the system prompt instead. `synthesis_v1`'s compiles, so the API enforces it as well.

**Never edit a released prompt folder.** To change a prompt, copy the folder to a new name, such as `trajectory_v2`, edit the copy, and point a new run's config at it. Each run records the hash of each prompt, and `annotate` and `synthesize` refuse to continue if a prompt changed after `prepare`.

## The report notebook

`notebooks/run_report.ipynb` has 13 parts. Set `SCOPE` in its first code cell: `"run"` shows one run's sample, and `"cumulative"` shows the pool of [Pooling runs](#pooling-runs). In the cumulative view, part 1 lists the pooled runs, and parts 9, 10 and 12 leave out the synthesis model's text.

1. Run overview: the config, the data and the cost.
2. Data validation: how often each rule fires, and out of what.
3. Coverage: dropped, sampled and answered trajectories per stratum.
4. Segment sizes: phases per trajectory and snapshots per phase.
5. Transition tags: how often each behavior tag is assigned.
6. Boundaries: each code-computed feature by the model's boundary label, with tests.
7. Features in pairs: a scatter matrix of every pair of features, and tests of whether a pair separates boundaries better than either feature alone.
8. Formatting normalization: the candidate rules against the model's formatting labels.
9. Outcome relations.
10. Recommendation actions.
11. Uncertainty and failures.
12. Synthesis narrative: the model's interpretation, not a measurement.
13. Cost and latency.

**How parts 6 and 7 test separation.** Both compare the boundary transitions (`phase_boundary` or `context_switch`) with the `none` transitions, using `boundary_points.csv`.
- Separation is measured by the AUC: the chance that a random boundary transition has a larger value than a random `none` transition. In part 7 the value is the score of a model that combines the pair.
- Transitions of one trajectory are not independent. The 95% intervals therefore come from a trajectory bootstrap (`nep_eval.analysis.bootstrap`), which resamples whole trajectories `N_BOOT` times from the seed `SEED`; both are set in the notebook's first cell.
- Mann-Whitney p-values (part 6) and likelihood-ratio p-values (part 7) are also shown, with Holm adjustment. They assume independent transitions, so here they are too small.
- Part 7 combines each pair in a logistic regression and scores it leave-one-trajectory-out, so a two-feature model is not favored just because it fits its own data.
- The tests describe the answered sample, unweighted. With few trajectories (21 in run_0001, 79 in run_0002's cumulative view), the intervals are wide.

## What may be committed

- `results/<run_id>/`: aggregate tables, run metadata and the cross-trajectory report. A check at write time refuses any table with code, model rationales or row-level IDs. **Review `cross_trajectory_report.md` before committing it.** It contains model prose: the prompt forbids quoting code, but nothing guarantees that.
- `results/<run_id>/boundary_points.csv` is the one per-transition table. It holds only the group ID, the model's boundary label and the numeric features of each labelled transition: no transition ID, no code and no prose. The same write-time check applies. It is never sent to the synthesis model and does not appear in the report.
- `results/<run_id>/cumulative/`: the same tables for the pool, checked the same way, plus `pool_metadata.yaml`. It has no model prose.
- `notebooks/<run_id>_report.ipynb` and `notebooks/<run_id>_cumulative_report.ipynb`: executed copies of the report template, in the run and cumulative views. They read only the results folder, so their outputs are aggregates, plus the part 7 scatter plots of `boundary_points.csv`.
- `findings/<run_id>.md`: the researcher's interpretation.

Never commit the raw folder, data, credentials or the per-trajectory reports, which contain code-derived prose. A scratch run's results folder can simply be deleted.

## Keeping a run

1. Run the three stages.
2. Copy `notebooks/run_report.ipynb` to `notebooks/<run_id>_report.ipynb`, set `RUN_ID`, and run it. For the cumulative view, run `pool`, then save a copy with `SCOPE = "cumulative"` as `notebooks/<run_id>_cumulative_report.ipynb`.
3. Write `findings/<run_id>.md` using the five sections of [`eda/README.md`](../eda/README.md#findings-files): question, data read, observations, interpretation, and implications for data engineering. This keeps observation separate from interpretation.
4. Review `results/<run_id>/cross_trajectory_report.md`, then commit the results folder, the notebook copy and the findings file.

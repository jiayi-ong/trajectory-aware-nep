# Data engineering

This area turns DECODE's raw coding sequences into the data the evaluation reads:
- trajectories in the evaluation data contract (spec §6 of the
  [iteration 1 design](../docs/superpowers/specs/2026-11-29-nep-eval-iteration1-design.md));
- a manifest of anchors with their windows, follow-up status, weights and strata.

The trajectories load with `nep_eval.data` without further cleaning.

The suite builds on the formal EDA's decisions D1–D10
([`eda/findings/consolidated_findings_and_decisions.md`](../eda/findings/consolidated_findings_and_decisions.md)) and
follows the guiding principles of [`docs/data-engineering.md`](../docs/data-engineering.md). Every rule it applies was
written down before its data was seen, in [`protocol.md`](protocol.md): the measurement contract, the construction
rules, and one decision record per notebook.

![Split unit, developer, stream and state; sessions and segments as two independent partitions of one stream](figures/01_unit_hierarchy.svg)

*Figure: the units the suite builds on. Notebook 01 builds streams, states and steps; notebook 04 builds sessions, and notebook 09 builds segments.*

## Layout

| Location | Contents |
|---|---|
| `protocol.md` | The rules: the measurement contract, the construction rules T/A/W/R/V and decision records DR-01 to DR-12, with DR-04b for a coarser clock that was tested and not adopted. |
| `notebooks/` | `NN_<topic>.ipynb`: the suite, run in order, one step per cell, committed with outputs. **Live:** edit and re-run these. |
| `runs/` | `<run ID>/`: one folder per saved run, with its own copy of the notebooks, findings and results, and a run note. **Never edited.** See [Saved runs](#saved-runs). |
| `figures/` | Concept diagrams embedded in the notebooks: methods, not results. |
| `findings/` | `NN_<topic>.md`: the written findings of each notebook (Question, Data read, Observations, Interpretation, Implications). |
| `results/` | `NN_<topic>_<table>.csv`: aggregate tables, and `NN_<topic>_provenance.json` with the settings and git commit of the run. |
| `configs/` | `clean_streams.yaml`, the settings of notebook 01. The other notebooks keep their settings in their first cell. |
| `archive/` | Discontinued rounds, one folder each, named after the git tag at which the round re-runs. See [`archive/README.md`](archive/README.md). |
| `../src/nep_data/` | The step functions the notebooks call, with unit tests under `tests/unit/data_engineering/` and `tests/unit/`. |

Naming and the commit rules are the same as in [`eda/README.md`](../eda/README.md):
- CSVs and notebook outputs hold aggregates only;
- no code text and no raw identifiers are committed;
- row-level tables go to `data/processed/<topic>/` (gitignored), each with a `provenance.json`.

## The suite

![The twelve notebooks in run order; 06 to 12 depend on the teacher's labels](figures/00_suite_map.svg)

*Figure: the run order, and which notebooks re-run when the production labels arrive.*

| # | Notebook | What it builds | Depends on labels |
|---|---|---|---|
| 01 | [clean_streams](notebooks/01_clean_streams.ipynb) | Clean streams, states and steps under D1–D10, checked count by count against the EDA | no |
| 02 | [locations](notebooks/02_locations.ipynb) | Where each step edits (named units), a feature and not a cut | no |
| 03 | [splits](notebooks/03_splits.ipynb) | Developer-cluster splits 80/10/10, with labelled developers kept out of test | the reserved list only |
| 04 | [states_and_clock](notebooks/04_states_and_clock.ipynb) | Distinct states (consecutive repeats collapsed), change sizes, presentation classes, sessions; a test of a coarser clock | no |
| 05 | [syntax_and_mid_edit](notebooks/05_syntax_and_mid_edit.ipynb) | Syntax per state; `mid_edit` per step | no |
| 06 | [continuity](notebooks/06_continuity.ipynb) | Continuity per step: continues / uncertain / ends | yes (`file_identity`) |
| 07 | [cut_labels_and_features](notebooks/07_cut_labels_and_features.ipynb) | The teacher's cut labels joined to steps, and the detector's declared features | yes |
| 08 | [cut_detector](notebooks/08_cut_detector.ipynb) | The model ladder, one held-out evaluation, and three frozen cut variants | yes |
| 09 | [segments_and_typology](notebooks/09_segments_and_typology.ipynb) | Segments under each variant, rule strata and clusters, and the adopted typology | through the cuts |
| 10 | [evaluation_manifest](notebooks/10_evaluation_manifest.ipynb) | One row per anchor: target, window exposure and status for h ∈ {1, 2, 4, 8}, weights and strata | through the strata |
| 11 | [adequacy](notebooks/11_adequacy.ipynb) | Effective sample size and the ±0.10 gate per reporting cell | through the strata |
| 12 | [export](notebooks/12_export.ipynb) | `nep_eval` trajectories, manifest and anchors, verified with `nep_eval`'s loaders | through the strata |
| 13 | [save_run](notebooks/13_save_run.ipynb) | A permanent copy of the finished run: documents, data snapshot and `run.yaml` | no: it only copies |

**Status.** The live notebooks show run `de-v2.0-labels-run_0007`. Notebook 08's adequacy gate is not passed. Read the
[run note](runs/de-v2.0-labels-run_0007/README.md) before using the data: it says what the labels limit and what they
do not.

## Saved runs

| Run | Labels | Export | Gate (08) | Note |
|---|---|---|---|---|
| `de-v2.0-labels-run_0007` | `run_0007` (302 steps) | `de-v2.0-dedb4b9b020f` | not passed | [run note](runs/de-v2.0-labels-run_0007/README.md) |

**Live and saved are kept apart.**
- **The live notebooks** in `notebooks/` are the ones to change for the next iteration. Until they are re-run, they show
  the outputs and notes of the latest run.
- **A saved run** in `runs/<run ID>/` is a copy of their state when that run was finished. It is for reading and
  comparing, and it is never edited.

**To re-run a saved run,** check out its git tag, which has the run's name. The notebooks call code in `src/`, which keeps
changing, so the copies in `runs/` may not run on later code.

**To compare two runs,** compare their `results/` folders: `git diff --no-index runs/<run A>/results runs/<run B>/results`.

**To check the data of a run,** compare the files with the hashes in its `run.yaml` (`nep_data.runs.changed_files`).

## Running the suite

Run the notebooks in order, from the repository root, each from a fresh kernel:

```
uv sync --extra test --extra notebooks --extra parsing
PYTHONUTF8=1 uv run --extra notebooks --extra parsing jupyter-execute --inplace data_engineering/notebooks/NN_<topic>.ipynb
```

**Timing.** Notebook 01 takes four to seven minutes, 04 seven to eighteen, 09 about three, and 10 about two. The others
take a minute or two each.

**Provenance.** Each notebook reads its upstream tables with their provenance, and asserts that they come from the
same DECODE version. A setting that an upstream notebook declares is read from that notebook's provenance, never
declared twice.

**Output.** The final output is `data/processed/nep_de_v2/<version>/`:
- `trajectories.jsonl`, the dataset;
- `manifest.yaml`, its `nep_eval` manifest;
- `anchors.parquet`, which joins on `example_id`.

The version is the construction version plus a hash of the trajectories file, so it changes whenever the content
does. A version is written once: notebook 12 checks an existing version and never overwrites it.

## When the production labels arrive

Follow protocol §4:

1. **Set the runs.** Set `LABEL_RUNS` in the first cell of notebook 06, which owns that setting. Notebook 07 reads it
   from 06's provenance.
   - **One prompt.** All runs in `LABEL_RUNS` must share one prompt (`prompt_sha`), and the loader refuses a mix.
     If the production labels used a revised prompt, replace the pilot run instead of adding to it.
   - **Repeat runs.** Set `REPEAT_RUNS` in 07 to repeats made with the same prompt, or to `[]`. Repeats under another
     prompt would measure agreement between prompts, not the teacher's reliability.
   - **Reference sheets.** Add any blind or human reference sheet to `REFERENCE_LABELS` in 06.
2. **Re-run 06 → 12, unchanged.** The rules decide again, as declared:
   - the ladder rung (08);
   - the tree trigger (08);
   - the thresholds (08);
   - the adequacy gate (08);
   - the typology and its adoption (09);
   - the reporting gate (11).
3. **Check the reserved set.** 07 asserts that every labelled developer is in 03's reserved set and outside test. If
   the new runs reserve other developers, that assert fails. Re-drawing the split is then a new protocol version.
4. **Rewrite the notes.** In 06–12, rewrite the status line, "What we see", "What it means" and "Conclusions of this
   run" from the new outputs, and then the findings. Drop "provisional" where 08's gate passes.
5. **Save the run.** Write its run note, `runs/<run ID>/README.md`, with the sections of the existing one. Commit, set
   `RUN_ID` in notebook 13 and run it. Commit its output, create the git tag, and add the run to the table above.

Notebooks 01–05 do not change.

## Clean streams (01)

Notebook 01 applies D1–D10 with the settings in `configs/clean_streams.yaml`.
- It runs one step per section, calling the step functions of `src/nep_data/clean_streams.py`.
- After each step it shows the step's counts next to the EDA's committed results, and asserts that they are equal.

**Outputs.**
- `snapshots`, `events`, `streams`, `states`, `steps` and `developer_clusters`, as Parquet in
  `data/processed/clean_streams/`.
- The funnel of every checked count, in `results/01_clean_streams_funnel.csv`.

**Steps.** A step is keyed by its two states (`source_key`, `target_key`), and LLM labels join on these keys. The steps
table carries the EDA's flags for analysis. Nothing is dropped beyond the EDA's capture defects.

**LLM labels.** `labels.csv` of a window-labelling run (`outputs/llm-trajectory-analysis/<run_id>/`) joins the steps
table on (`source_key`, `target_key`).
- **Missing labels.** A step without a label row was not labelled: its window was not drawn, or its answer was
  invalid. It is unknown, never "no change".
- **Context rows.** Rows with `is_context` true are context steps, and their labels are kept apart.
- **The `cut` label** (from `trajectory_v3` on) says whether a step ends one segment and starts the next:
  - `yes`: a new objective or a different file;
  - `no`: neither;
  - `unclear`: otherwise. Notebook 08 bounds the effect of `unclear` with its sparse and dense variants.

**Reserved developers.** The labelling runs draw windows only from reserved developers
(`outputs/llm-trajectory-analysis/<run_id>/reserved_developers.csv`, see
[`llm-trajectory-analysis/README.md`](../llm-trajectory-analysis/README.md#window-labelling-trajectory_v2-and-trajectory_v3)).
Notebook 03 keeps them, with their content clusters, out of the test split.

## Locations (02)

Notebook 02 measures where each step edits the file: the named units that hold its changed lines, found with
tree-sitter (`src/nep_data/locations.py`).
- **Units:** top-level functions, classes and module-level blocks, or also methods.
- **Outputs:**
  - `data/processed/locations/step_locations.parquet`, with a location switch per step;
  - aggregate tables in `results/02_locations_*.csv`.
- **Role.** Location is a feature, not a cut: see [`findings/02_locations.md`](findings/02_locations.md).

## Rules

- **Inputs.** Raw input is read from `data/raw/`. Nothing under `data/` is committed.
- **Choosing techniques.** Compare techniques on properties of the resulting trajectories, or on the validation
  split. Never choose a technique by its model scores on the test split.
- **Documenting rules.** Every normalisation, filtering or weighting rule is recorded in `protocol.md` and versioned
  (`construction_version`), because it changes the dataset that evaluation sees.
- **Saved runs.** Nothing under `runs/` is edited after it is saved, except a run note that needs correcting, or
  a link whose target has moved.
- **Rules set after the data.** A rule changed after its data was seen is reported as exploratory, with its reason.

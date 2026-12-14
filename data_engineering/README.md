# Data engineering

This area turns the raw coding sequences into **normalized trajectories** that meet the evaluation data contract (spec §6 of the [iteration 1 design](../docs/superpowers/specs/2026-11-29-nep-eval-iteration1-design.md)). Those trajectories must load with `nep_eval.data` without further cleaning.

## Layout

| Location | Contents |
|---|---|
| `notebooks/` | `NN_<topic>.ipynb`: in-depth, trajectory-level comparisons of preprocessing and normalisation techniques. |
| `findings/` | `NN_<topic>.md`: the written findings of the notebook with the same prefix. |
| `results/` | `NN_<topic>_<table>.csv`: small aggregate tables produced by that notebook. |
| `configs/` | YAML configs for runs of the stable pipeline. |
| `scripts/` | Entry points that run the stable pipeline from a config. |
| `../src/nep_data/` | The stable transformation code, as a package with unit tests under `tests/unit/`. |

Naming, the sections of a findings file and the commit rules (aggregates only, in CSVs and notebook outputs) are the same as in [`eda/README.md`](../eda/README.md).

## From notebook to pipeline

1. Explore and compare a technique in `notebooks/`, and write up what it does to the trajectories in `findings/`.
2. Once the technique is chosen and stable, move it into `src/nep_data/` as small, composable, tested steps.
3. Run it through a script in `scripts/` with a config in `configs/`.
4. Write the output to `data/processed/<version>/` (gitignored), with the manifest that evaluation expects: `dataset_name`, `dataset_version` and `normalization`.

## Clean streams

[`notebooks/01_clean_streams.ipynb`](notebooks/01_clean_streams.ipynb) applies the EDA's cleaning decisions D1–D10 ([`eda/findings/consolidated_findings_and_decisions.md`](../eda/findings/consolidated_findings_and_decisions.md)), with the settings in `configs/clean_streams.yaml`.
- It runs one step per section, calling the step functions of `src/nep_data/clean_streams.py`, which are tested in `tests/unit/data_engineering/`.
- After each step it shows the step's counts next to the EDA's committed results, and asserts that they are equal.

Run it from the repository root (about four to seven minutes):

```
uv sync --extra test --extra notebooks --extra parsing
PYTHONUTF8=1 uv run --extra notebooks --extra parsing jupyter-execute --inplace data_engineering/notebooks/01_clean_streams.ipynb
```

It writes `snapshots`, `events`, `streams`, `states`, `steps` and `developer_clusters` as Parquet to `data/processed/clean_streams/`, with `provenance.json`. It also writes the aggregate funnel of every checked count to `results/01_clean_streams_funnel.csv`.
- A step is keyed by its two states (`source_key`, `target_key`), and LLM labels join on these keys.
- The steps table carries the EDA's flags for analysis. Nothing is dropped beyond the EDA's capture defects.

**Reserved developers.** The LLM labelling pilots draw windows only from reserved developers (`outputs/llm-trajectory-analysis/<run_id>/reserved_developers.csv`, see [`llm-trajectory-analysis/README.md`](../llm-trajectory-analysis/README.md#window-labelling-trajectory_v2)). Keep them, with their content clusters, out of the test split.

## Rules

- Raw input is read from `data/raw/`. Nothing under `data/` is committed.
- Compare techniques on properties of the resulting trajectories, or on the validation split. Never choose a technique by its model scores on the test split.
- Every normalisation, filtering or down-sampling rule is documented and versioned, because it changes the dataset that evaluation sees.

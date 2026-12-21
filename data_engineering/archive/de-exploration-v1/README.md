# Exploratory round of data engineering (archived)

These notebooks were the first, exploratory round of data engineering on DECODE. They worked on streams that the
round built for itself, before the formal EDA existed. They compared candidate techniques: trajectory units,
parsing and mid-edit states, redundancy and formatting, boundary features, change-point segmentation, segment
typology, horizons and adequacy.

**Status.** The formal EDA (`eda/`) and the formal data-engineering suite (`data_engineering/notebooks/`) replace
this round. Its results are kept for provenance, because the EDA credits some of its ideas as leads. The formal
suite cites these files only as leads, never as evidence.

## Layout

| Folder | Contents |
|---|---|
| `notebooks/` | `NN_<topic>.ipynb`, committed with their outputs. |
| `findings/` | `NN_<topic>.md`, the written findings of each notebook. |
| `results/` | `NN_<topic>_<table>.csv`, the aggregate tables. |
| `configs/` | `notebooks.yaml`, the settings of every notebook. |

## Re-running

The notebooks read `data_engineering/configs/notebooks.yaml` and write to `data_engineering/results/`, which were
their paths when they ran. To re-run one, check out the tag that marks that state, where the paths and the code
are as they were:

```
git checkout de-exploration-v1
PYTHONUTF8=1 uv run --extra notebooks --extra parsing jupyter-execute --inplace data_engineering/notebooks/NN_<topic>.ipynb
```

Their code is still in `src/nep_data/`. The formal suite reuses `formatting`, `parsing`, `edits`, `agreement`,
`segmentation`, `clustering`, `precision` and `interim`. Only this archive imports `config`, `labels`, `scopes`
and `features`.

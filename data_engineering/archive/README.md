# Archived rounds of data engineering

Each folder is a discontinued round of data engineering, kept as a record. The suite in
[`data_engineering/notebooks/`](../notebooks/) replaces them. It cites them as leads at most, never as evidence.

**Naming.** A folder is named after the git tag at which its round re-runs. Saved runs follow the same rule
(`runs/<run ID>/`).

| Round | What it holds | Its location at the tag |
|---|---|---|
| [`de-exploration-v1`](de-exploration-v1/README.md) | Eight notebooks that compared candidate techniques: trajectory units, parsing and mid-edit states, formatting, boundary features, change-point segmentation, segment typology, horizons and adequacy | `data_engineering/` (`notebooks/`, `findings/`, `results/`, `configs/`) |
| [`de-normalization-v1`](de-normalization-v1/README.md) | A rule-based detector of segment boundaries with its labeling tools, an exporter from DECODE to `nep_eval` trajectories, count-only analyses of its v1 export, and a draft of normalization decisions | `normalization/` |

**Re-running a round.** Check out its tag, where the paths and the code are as they were. Then follow the round's README.

**Former paths.** At the tag `de-v2.0-labels-run_0007`, the first round is in `data_engineering/exploration/`.

**Rules.**
- Nothing in a round is developed further. Only links are repaired when a file they point to moves.
- To archive another round, tag its last state `de-<topic>-v<N>`, move its folder here under that name, and add a row
  to the table.

"""The reconciled labels in two forms.

- For data engineering: the labels.csv and windows.csv of a labelling run. It lists label runs by folder name (notebook
  06, LABEL_RUNS), so an accepted round is used by naming it there. Notebooks 06 to 12 need no
  code change; notebook 13 also copies a run's run_metadata.yaml, which a round does not have.
- For the repository: every labeller's cut and the final one, by step number, without dataset IDs.
"""
import pandas as pd

from nep_traj_analysis.reconcile.rules import CUT, LABELLED, TOO_FEW

# The columns nep_data.cut_labels reads from a run's labels.csv, and is_context.
DE_LABEL_COLUMNS = ["run_id", "window_id", "t", "stream_id", "pos", "source_key", "target_key", "is_context", "cut",
                    "intent_change", "file_identity", "edit_kind", "confidence", "prompt_sha"]


def de_tables(steps: pd.DataFrame, run_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds the two tables.

    - Settled steps carry their label.
    - Contested steps carry "unclear": data engineering leaves them out of training, but counts them in the bounds on
      the cut rate. Dropping them would hide that the hard steps exist.
    - Steps with too few votes are left out, because people did not judge them.

    Args:
        steps: The output of rules.reconcile.
        run_id: The round's name, such as v3_b1_r1.

    Returns:
        The labels, with the outcome as an extra column. `confidence` is empty: it belongs to one labeller, not to a
        reconciled label. And the windows, with each window's stratum and inclusion probability.
    """
    labels = steps[steps["outcome"] != TOO_FEW].assign(run_id=run_id, is_context=False, confidence="")
    windows = labels.drop_duplicates("window_id")[["window_id", "stratum", "inclusion_prob"]]
    return labels[[*DE_LABEL_COLUMNS, "outcome"]].reset_index(drop=True), windows.reset_index(drop=True)


def step_table(labels: pd.DataFrame, steps: pd.DataFrame) -> pd.DataFrame:
    """Every labeller's cut and the final one, one row per step. This table may be committed.

    Steps and windows carry the numbers that the pages show (H001, W01), so the agreement figures can be recomputed
    without the dataset's IDs. Their intervals come out slightly different, because the resampling draws windows by
    name. The LLM's evidence and all code are left out.

    Args:
        labels: The table of all labels that `steps` was reconciled from.
        steps: The output of rules.reconcile, in item order.

    Returns:
        item_id, window, stratum, one column per labeller, final_cut, result (how the step was settled) and good. A
        labeller's cell holds their cut, or the step's status if they gave none, or "" if the step was not theirs.
    """
    numbers = {window: f"W{i:02d}" for i, window in enumerate(steps["window_id"].unique(), start=1)}
    shown = labels.assign(shown=labels[CUT].where(labels["status"] == LABELLED, labels["status"]))
    cells = shown.pivot(index="item_id", columns="labeller", values="shown")[list(labels["labeller"].unique())]
    table = steps[["item_id", "stratum", CUT, "outcome", "good"]].rename(columns={CUT: "final_cut", "outcome": "result"})
    table.insert(1, "window", steps["window_id"].map(numbers))
    table = table.merge(cells.fillna("").reset_index(), on="item_id", validate="one_to_one")
    return table[["item_id", "window", "stratum", *cells.columns, "final_cut", "result", "good"]]

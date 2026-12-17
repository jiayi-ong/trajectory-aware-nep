"""The reconciled batch in the form that data engineering reads: the labels.csv and windows.csv of a labelling run.

Data engineering lists label runs by folder name (notebook 06, LABEL_RUNS), so an accepted batch is used by naming it
there. No code changes on that side.
"""
import pandas as pd

from nep_traj_analysis.reconcile.rules import TOO_FEW

# The columns nep_data.cut_labels reads from a run's labels.csv (data-engineering branch), and is_context.
DE_LABEL_COLUMNS = ["run_id", "window_id", "t", "stream_id", "pos", "source_key", "target_key", "is_context", "cut",
                    "intent_change", "file_identity", "edit_kind", "confidence", "prompt_sha"]


def de_tables(steps: pd.DataFrame, batch: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds the two tables.

    - Settled steps carry their label.
    - Contested steps carry "unclear": data engineering leaves them out of training, but counts them in the bounds on
      the cut rate. Dropping them would hide that the hard steps exist.
    - Steps with too few votes are left out, because people did not judge them.

    Args:
        steps: The output of rules.reconcile.
        batch: The batch name, used as run_id.

    Returns:
        The labels, with the outcome as an extra column. `confidence` is empty: it belongs to one labeller, not to a
        reconciled label. And the windows, with each window's stratum and inclusion probability.
    """
    labels = steps[steps["outcome"] != TOO_FEW].assign(run_id=batch, is_context=False, confidence="")
    windows = labels.drop_duplicates("window_id")[["window_id", "stratum", "inclusion_prob"]]
    return labels[[*DE_LABEL_COLUMNS, "outcome"]].reset_index(drop=True), windows.reset_index(drop=True)

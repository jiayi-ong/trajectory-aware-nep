"""Continuity of the artifact across a step, kept apart from intent (protocol DR-06, docs/data-engineering.md §6).

Persistence follow-up asks whether an edit is still present in later states of **the same file**. A clean stream
is one file's history as the recorder saw it, but a step can still replace the file's content with that of
another file (a paste over, a different file under one name), or join two captures whose order is unknown.
Following an edit across such a step would read its absence from another file as a loss.

Each step gets one status:
- `ends`: the teacher (trajectory_v3) labels the step `different_file`. Only labelled steps can get it.
- `uncertain`: the step's similarity is below `low_sim` and the teacher has not labelled it `same_file`; or the
  order of its two captures is unknown at a timestamp tie.
- `continues`: everything else.

Intent cuts and sessions play no part here: neither ends follow-up (protocol §1).
"""
import pandas as pd

__all__ = ["STATUSES", "continuity_status"]

STATUSES = ("continues", "uncertain", "ends")


def continuity_status(sim: pd.Series, order_unknown_tie: pd.Series, file_identity: pd.Series,
                      low_sim: float) -> pd.Series:
    """Applies the continuity rule to aligned step columns.

    Args:
        sim: The character similarity of each step's two states (the EDA's `similarity`, in [0, 1]).
        order_unknown_tie: Whether each step joins two captures of equal time whose order is unknown.
        file_identity: The teacher's `file_identity` ("same_file", "different_file", "unclear"), or missing for an
            unlabelled step.
        low_sim: Similarity below which a step is dissimilar (the EDA's 0.5).

    Returns:
        "continues", "uncertain" or "ends" per step, aligned with `sim`.
    """
    teacher = file_identity.astype("object")
    ends = (teacher == "different_file").to_numpy()
    dissimilar_unconfirmed = ((sim < low_sim) & (teacher != "same_file")).to_numpy()
    uncertain = dissimilar_unconfirmed | order_unknown_tie.astype(bool).to_numpy()
    status = pd.Series("continues", index=sim.index, name="continuity")
    status[uncertain] = "uncertain"
    status[ends] = "ends"
    return status

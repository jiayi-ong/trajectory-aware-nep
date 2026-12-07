"""The LLM's transition labels from the llm-trajectory-analysis runs, placed in the streams of notebook 01.

The runs labelled *group* transitions T<i> (snapshot S<i-1> to S<i> of one
group). This module joins each label to the two snapshots it connects and to
their positions in the stream, so that a label on a transition that skips
stream snapshots can be read as a label on an interval of stream steps
(run_0002 section 5.4, "Evaluation"). The labels are a reference, not the truth
(run_0002 assumption C).
"""
from pathlib import Path

import pandas as pd

from nep_traj_analysis.run_files import read_csv

__all__ = ["load_llm_transitions"]


def load_llm_transitions(run_dirs: list[Path], group_obs: pd.DataFrame) -> pd.DataFrame:
    """Loads one row per labelled transition per run, joined to its snapshots.

    Args:
        run_dirs: Raw run folders of llm-trajectory-analysis, each holding
            snapshots.csv, llm_links.csv and llm_annotations.csv.
        group_obs: Notebook 01's map with columns group_id, snapshot_index,
            obs_id, stream_id and stream_pos.

    Returns:
        Columns run, group_id, transition_index, boundary (none,
        phase_boundary or context_switch), boundary_confidence, stream_id,
        from_obs, to_obs, from_pos, to_pos, and one boolean column
        tag_<name> per behavior tag that occurs in the runs.

    Raises:
        ValueError: If a run numbered a group's snapshots differently from
            group_obs, which would put labels on the wrong snapshots.
    """
    position = group_obs.set_index(["group_id", "snapshot_index"])
    tables = []
    for run_dir in run_dirs:
        snapshots = read_csv(run_dir / "snapshots.csv")
        snapshots["snapshot_index"] = snapshots["snapshot_id"].str[1:].astype(int)
        joined = snapshots.join(position["obs_id"], on=["group_id", "snapshot_index"])
        if (joined["obs_id"] != joined["edit_completion_id"]).any():
            raise ValueError(f"{run_dir.name}: snapshot numbering differs from group_obs")

        links = read_csv(run_dir / "llm_links.csv")
        boundary = links[links["link_type"] == "boundary"]
        table = pd.DataFrame({
            "run": run_dir.name,
            "group_id": boundary["group_id"].to_numpy(),
            "transition_index": boundary["link_id"].str[1:].astype(int).to_numpy(),
            "boundary": boundary["label"].to_numpy(),
            "boundary_confidence": boundary["confidence"].to_numpy(),
        })

        notes = read_csv(run_dir / "llm_annotations.csv")
        behavior = notes[(notes["scope"] == "transition") & (notes["tag_kind"] == "behavior")]
        for tag in sorted(behavior["tag"].unique()):
            tagged = set(zip(behavior.loc[behavior["tag"] == tag, "group_id"], behavior.loc[behavior["tag"] == tag, "target_ref"]))
            table[f"tag_{tag}"] = [(g, f"T{i}") in tagged for g, i in zip(table["group_id"], table["transition_index"])]
        tables.append(table)

    table = pd.concat(tables, ignore_index=True)
    tag_columns = [c for c in table.columns if c.startswith("tag_")]
    table[tag_columns] = table[tag_columns].fillna(False).astype(bool)
    start = position.loc[list(zip(table["group_id"], table["transition_index"] - 1))]
    end = position.loc[list(zip(table["group_id"], table["transition_index"]))]
    table["stream_id"] = end["stream_id"].to_numpy()
    table["from_obs"], table["to_obs"] = start["obs_id"].to_numpy(), end["obs_id"].to_numpy()
    table["from_pos"], table["to_pos"] = start["stream_pos"].to_numpy(), end["stream_pos"].to_numpy()
    return table

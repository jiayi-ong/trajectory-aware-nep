"""Which steps a batch holds: every labelled step of a seeded draw of whole windows.

Why whole windows:
- A window is read from its start, so labelling one more of its steps costs little extra reading.
- The share of cuts stays the natural one. Drawing steps by their LLM label would change it, and data engineering's
  weights, which are per window, would no longer be right.
"""
import numpy as np
import pandas as pd

KEY_COLUMNS = ["item_id", "window_id", "t", "stream_id", "pos", "source_key", "target_key", "stratum",
               "inclusion_prob"]
STEP_KEYS = ["window_id", "t", "stream_id", "pos", "source_key", "target_key"]


def step_frame(labels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The steps that the LLM runs labelled. Context steps are left out: they are shown, not labelled.

    Args:
        labels: Each run's labels.csv, by run ID.

    Returns:
        One row per step, with STEP_KEYS, in order of window and step.

    Raises:
        ValueError: If the runs do not label the same steps, or used different prompts.
    """
    shas = {run: sorted(set(table["prompt_sha"])) for run, table in labels.items()}
    if len({sha for run_shas in shas.values() for sha in run_shas}) != 1:
        raise ValueError(f"the runs did not all use one prompt: {shas}")
    frames = {run: table.loc[~table["is_context"].astype(bool), STEP_KEYS].astype({"t": int})
              .sort_values(["window_id", "t"]).reset_index(drop=True) for run, table in labels.items()}
    first, frame = next(iter(frames.items()))
    for run, other in frames.items():
        if not other.equals(frame):
            raise ValueError(f"run {run} does not label the same steps as {first}")
    return frame


def draw_items(frame: pd.DataFrame, windows: pd.DataFrame, min_steps: int, seed: int) -> pd.DataFrame:
    """Draws whole windows until the batch has enough steps, and numbers their steps.

    1. Shuffle the windows of each stratum with the seed.
    2. Take the first k windows of every stratum (all of them where a stratum has fewer), for the smallest k that
       gives at least min_steps steps.
    3. Shuffle the drawn windows, and number their steps H001, H002, ... window by window.

    Because k depends on the windows' lengths, long windows are very slightly more likely to be drawn than short
    ones. The inclusion probabilities ignore this.

    Args:
        frame: One row per labelled step, from step_frame.
        windows: The run's windows: window_id, stratum and inclusion_prob (its chance to be in the run).
        min_steps: The fewest steps the batch may have.
        seed: Seeds the shuffles.

    Returns:
        One row per step of the batch, with KEY_COLUMNS. inclusion_prob is the window's chance to be in the batch: its
        chance to be in the run, times the share of the stratum's labelled windows drawn here.

    Raises:
        ValueError: If the runs have fewer than min_steps labelled steps.
    """
    if len(frame) < min_steps:
        raise ValueError(f"sample.min_steps is {min_steps}, but the runs labelled only {len(frame)} steps")
    rng = np.random.default_rng(seed)
    steps_in = frame.groupby("window_id").size()
    labelled = windows[windows["window_id"].isin(steps_in.index)]
    order = {stratum: list(rng.permutation(sorted(part["window_id"]))) for stratum, part in labelled.groupby("stratum")}
    k = next(k for k in range(1, len(frame) + 1) if steps_in[[w for ids in order.values() for w in ids[:k]]].sum()
             >= min_steps)
    drawn = [w for ids in order.values() for w in ids[:k]]
    share = {stratum: len(ids[:k]) / len(ids) for stratum, ids in order.items()}

    place = {window: i for i, window in enumerate(rng.permutation(drawn))}
    items = frame[frame["window_id"].isin(place)].merge(labelled[["window_id", "stratum", "inclusion_prob"]],
                                                        on="window_id", validate="many_to_one")
    items["inclusion_prob"] = items["inclusion_prob"] * items["stratum"].map(share)
    items = items.assign(_place=items["window_id"].map(place)).sort_values(["_place", "t"]).reset_index(drop=True)
    items.insert(0, "item_id", [f"H{i:03d}" for i in range(1, len(items) + 1)])
    return items[KEY_COLUMNS]

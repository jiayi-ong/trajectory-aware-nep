"""Which labelled steps of a run go on a human labelling sheet (human labelling design, section 2).

One mechanism covers the uses of a sheet: the strata come from one label field of the runs, and each stratum gets a
quota, a number of steps or "all".
- Reinforcing what the model is sure of: quotas on the strata where the runs agree.
- Humans deciding where the model is unsure: "all" on "both unclear" and "runs differ".
- A full audit: "all" on every stratum.
"""
from collections import Counter

import numpy as np
import pandas as pd

from nep_traj_analysis.human.config import ALL

KEY_COLUMNS = ["item_id", "window_id", "t", "source_key", "target_key", "stratum", "stratum_steps", "stratum_items"]


def stratum(labels: list[str]) -> str:
    """The stratum of a step, from the labels that the runs gave it in the stratify_by field.

    Args:
        labels: The step's label in each run, in config order (one or two).

    Returns:
        The label itself for one run; for two runs, "both <label>" when they agree, else "runs differ".
    """
    assert len(labels) in (1, 2), "a sheet has one run or a run and its repeat"
    if len(labels) == 1:
        return labels[0]
    return f"both {labels[0]}" if labels[0] == labels[1] else "runs differ"


def possible_strata(options: list[str], n_runs: int) -> list[str]:
    """Every stratum that `stratum` can return for a field with these options."""
    return list(options) if n_runs == 1 else [f"both {option}" for option in options] + ["runs differ"]


def check_quotas(quotas: dict[str, int | str], options: list[str], n_runs: int) -> None:
    """Raises ValueError if a quota names a stratum that cannot occur, such as a misspelt one."""
    unknown = sorted(set(quotas) - set(possible_strata(options, n_runs)))
    if unknown:
        raise ValueError(f"draw.quotas: no such strata {unknown}; possible: {possible_strata(options, n_runs)}")


def step_frame(labels: dict[str, pd.DataFrame], field: str) -> pd.DataFrame:
    """The labelled steps that every run answered, with each run's label of `field` and the step's stratum.

    Context steps are left out: their labels are kept apart from the run's labels.

    Args:
        labels: Each run's labels.csv, by run ID, in config order.
        field: The stratify_by field.

    Returns:
        One row per step: window_id, t, source_key, target_key, one column per run with its label, and stratum.

    Raises:
        ValueError: If the runs do not label the same steps, or used different prompts.
    """
    shas = {run: set(table["prompt_sha"]) for run, table in labels.items()}
    if len(set().union(*shas.values())) != 1:
        raise ValueError(f"the runs did not all use one prompt: {shas}")
    frame = None
    for run, table in labels.items():
        part = table.loc[~table["is_context"].astype(bool), ["window_id", "t", "source_key", "target_key", field]]
        part = part.astype({"t": int}).rename(columns={field: run})
        if frame is None:
            frame = part
            continue
        merged = frame.merge(part, on=["window_id", "t", "source_key", "target_key"], how="outer", indicator=True)
        if (merged["_merge"] != "both").any():
            raise ValueError(f"run {run} does not label the same steps as {next(iter(labels))}")
        frame = merged.drop(columns="_merge")
    frame["stratum"] = [stratum(list(row)) for row in frame[list(labels)].itertuples(index=False)]
    return frame.sort_values(["window_id", "t"]).reset_index(drop=True)


def draw_items(steps: pd.DataFrame, quotas: dict[str, int | str], max_per_window: int | None,
               seed: int) -> pd.DataFrame:
    """Draws the steps to label: quotas[s] steps (or all of them) from each stratum s.

    - Strata with the fewest candidate windows draw first, so that a window limit still leaves them windows to draw
      from (ties keep the order of `quotas`).
    - Within a stratum, the steps are shuffled with the seed and taken in that order, skipping windows that already
      hold max_per_window items. Before the limit, every step of a stratum has the same chance; with it, the chances
      are close to equal but not exactly so.
    - The drawn steps are put in a seeded random order, then grouped by window (in order of first appearance) and by
      step within a window, so that a labeller reads each window once.

    Args:
        steps: One row per candidate step, with columns window_id, t and stratum (more columns are kept).
        quotas: A number of steps, or "all", per stratum.
        max_per_window: The most items from one window, or None for no limit.
        seed: Seeds the shuffles and the order.

    Returns:
        The drawn rows, with item_id (H01, H02, ...) first, stratum_steps (the stratum's candidate steps) and
        stratum_items (its drawn steps) last.

    Raises:
        ValueError: If a stratum cannot fill its quota.
    """
    rng = np.random.default_rng(seed)
    windows_per_stratum = steps.groupby("stratum")["window_id"].nunique()
    order = sorted(quotas, key=lambda name: windows_per_stratum.get(name, 0))
    per_window: Counter = Counter()
    picked = []
    for name in order:
        pool = steps[steps["stratum"] == name]
        pool = pool.iloc[rng.permutation(len(pool))]
        quota = len(pool) if quotas[name] == ALL else quotas[name]
        taken = 0
        for row in pool.to_dict("records"):
            if taken == quota:
                break
            if max_per_window is not None and per_window[row["window_id"]] >= max_per_window:
                continue
            picked.append({**row, "stratum_steps": len(pool)})
            per_window[row["window_id"]] += 1
            taken += 1
        if taken < quota:
            raise ValueError(f"stratum {name!r}: only {taken} of {quota} steps found in windows below the limit")
    drawn = pd.DataFrame(picked)
    drawn = drawn.iloc[rng.permutation(len(drawn))].reset_index(drop=True)
    first_seen = {window: i for i, window in reversed(list(enumerate(drawn["window_id"])))}
    drawn = drawn.assign(_first=drawn["window_id"].map(first_seen)).sort_values(["_first", "t"], kind="stable")
    drawn = drawn.drop(columns="_first").reset_index(drop=True)
    width = max(2, len(str(len(drawn))))
    drawn.insert(0, "item_id", [f"H{i:0{width}d}" for i in range(1, len(drawn) + 1)])
    drawn["stratum_items"] = drawn["stratum"].map(drawn["stratum"].value_counts())
    return drawn

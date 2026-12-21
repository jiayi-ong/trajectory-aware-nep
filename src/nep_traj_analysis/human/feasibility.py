"""Can a batch's settings all hold at once, on the windows that were drawn?

Some conflicts show in the config alone, such as too few people for the number of steps: config.load_batch_config
refuses those. The rest depend on the windows:
- The draw takes whole windows, so a batch can be larger than sample.min_steps, and too large for the people.
- A window is never split between people, so their loads may not divide into assign.human_steps.
"""
import pandas as pd

from nep_traj_analysis.human.config import BatchConfig

OK, TIGHT, OUT_OF_REACH, NOT_MET = "ok", "ok, but no room for a skip", "out of reach", "NOT MET"


def check_batch(config: BatchConfig, items: pd.DataFrame, assignment: pd.DataFrame) -> pd.DataFrame:
    """Compares what the settings ask for with what the batch has.

    Only NOT_MET means that a setting is broken. OUT_OF_REACH is for the target of good labels, which is reported and
    not enforced. If the labels are enough but one person has too many steps, another seed may find a better deal: the
    assignment rule does not search through every one.

    Args:
        config: The batch config.
        items: The batch's steps, one row each.
        assignment: From assign.assign_items.

    Returns:
        One row per check: check, needed, has, result and advice ("" when the result is OK).
    """
    people, n_steps = config.labellers.human, len(items)
    by_people = assignment[assignment["labeller"].isin(people)]
    load = by_people["labeller"].value_counts().reindex(people, fill_value=0)
    per_step = by_people.groupby("item_id").size().reindex(items["item_id"], fill_value=0)
    rows = []

    needed = config.assign.min_labels * n_steps - (len(assignment) - len(by_people))
    has = round(sum(config.shares(n_steps)[code] for code in people) * n_steps)
    rows.append(("labels people can give", f"at least {needed}", has, OK if has >= needed else NOT_MET,
                 f"draw at most {config.most_steps} steps, or raise human_steps, or add people"))
    if config.assign.human_steps is not None:
        most = int(load.max())
        rows.append(("most steps for one person", f"at most {config.assign.human_steps}", most,
                     OK if most <= config.assign.human_steps else NOT_MET,
                     f"raise human_steps to {most}, lower min_steps, or try another assign.seed"))
    fewest, votes = int(per_step.min()), config.reconcile.min_human_votes
    rows.append(("fewest people on a step", f"at least {votes}", fewest,
                 NOT_MET if fewest < votes else TIGHT if fewest == votes else OK,
                 "a step that one person skips can end with too few votes; raise min_labels for a margin"))
    target = config.reconcile.target_labels
    rows.append(("steps, for the target of good labels", f"at least {target}", n_steps,
                 OK if n_steps >= target else OUT_OF_REACH, "draw more steps, or lower target_labels"))
    table = pd.DataFrame(rows, columns=["check", "needed", "has", "result", "advice"])
    table.loc[table["result"] == OK, "advice"] = ""
    return table

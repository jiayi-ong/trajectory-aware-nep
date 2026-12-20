"""The evaluation manifest: window exposure, follow-up status and anchor weights (protocol rules A, W and DR-10).

An anchor is a distinct state x of a stream. Its window of h steps runs along the next h distinct states
y_1, ..., y_h. For each window, the manifest records the exposure that was actually observed, on several clocks
that are not interchangeable, and whether the observations support follow-up to y_h.

Follow-up status is decided by the first event along the path x -> y_1 -> ... -> y_h:
- a continuity `ends` step (the teacher says the next state is a different file) leaves the outcome unresolved;
- an `uncertain` step does too under the primary policy, and is read as continuing under the alternative one;
- a stream that ends before y_h censors the window.
Intent cuts and session boundaries are only counted along the path. They never change the status (protocol §1).
"""
import numpy as np
import pandas as pd

from nep_eval.diffs import line_work

__all__ = ["anchor_weights", "anchor_windows", "window_status"]


def window_status(path_continuity: list[str], h: int, uncertain_unresolves: bool) -> str:
    """The follow-up status of a window of h steps.

    Args:
        path_continuity: The continuity status of each observed step after the anchor, in order. It is shorter
            than h when the stream ends first.
        h: The horizon, in distinct states.
        uncertain_unresolves: Whether an `uncertain` step leaves the outcome unresolved (primary policy) or is read
            as continuing (alternative policy).

    Returns:
        "observed", "censored_end_of_stream", "unresolved_artifact_switch" or "unresolved_continuity": the first
        event along the path decides.
    """
    for status in path_continuity[:h]:
        if status == "ends":
            return "unresolved_artifact_switch"
        if status == "uncertain" and uncertain_unresolves:
            return "unresolved_continuity"
    if len(path_continuity) < h:
        return "censored_end_of_stream"
    return "observed"


def anchor_windows(states: pd.DataFrame, steps: pd.DataFrame, horizons: list[int],
                   boundary_columns: list[str]) -> pd.DataFrame:
    """Window exposure and follow-up status for every anchor of one stream.

    Args:
        states: The stream's distinct states in order: `dpos` 0..n-1, `first_pos`, `last_pos`, `first_time`,
            `last_time` (seconds) and `text`.
        steps: The stream's distinct steps in order: `dpos` 1..n-1, `line_work`, `bridges_dropped`,
            `order_unknown_tie`, `continuity`, and every column in `boundary_columns`.
        horizons: The horizons h, in distinct states.
        boundary_columns: Boolean step columns (intent cuts, sessions) to count along each path. They are counted
            only; they never enter the status.

    Returns:
        One row per anchor (dpos 0..n-2). For each h, with the window ending at y_e, e = min(anchor + h, n - 1):
        - `states_h`: distinct states spanned, e - anchor (less than h when censored);
        - `raw_steps_h`: raw clean steps from the anchor's last capture to y_e's first capture;
        - `elapsed_s_h`: seconds over the same span;
        - `u_h`: cumulative step line work, the sum of d(y_{l-1}, y_l) along the path (metric 10);
        - `d_h`: net line work d(x, y_e) (`nep_eval.diffs.line_work`);
        - `drops_h`, `ties_h`: steps on the path that bridge a dropped capture, or whose order is unknown;
        - one count per boundary column;
        - `status_h` (primary policy) and `status_alt_h` (alternative policy).
    """
    n = len(states)
    assert states["dpos"].tolist() == list(range(n)), "states must be in order, dpos 0..n-1"
    assert steps["dpos"].tolist() == list(range(1, n)), "steps must be in order, dpos 1..n-1"
    first_pos, last_pos = states["first_pos"].to_numpy(), states["last_pos"].to_numpy()
    first_time, last_time = states["first_time"].to_numpy(), states["last_time"].to_numpy()
    texts = states["text"].tolist()
    work = steps["line_work"].to_numpy()
    continuity = steps["continuity"].tolist()
    counted = {"drops": steps["bridges_dropped"].to_numpy(), "ties": steps["order_unknown_tie"].to_numpy(),
               **{column: steps[column].to_numpy() for column in boundary_columns}}
    rows = []
    for anchor in range(n - 1):
        row = {"dpos": anchor}
        for h in horizons:
            end = min(anchor + h, n - 1)
            path = slice(anchor, end)  # steps into y_{anchor+1} .. y_end, by their row index
            row[f"states_h{h}"] = end - anchor
            row[f"raw_steps_h{h}"] = int(first_pos[end] - last_pos[anchor])
            row[f"elapsed_s_h{h}"] = int(first_time[end] - last_time[anchor])
            row[f"u_h{h}"] = int(work[path].sum())
            row[f"d_h{h}"] = int(work[anchor]) if end == anchor + 1 else line_work(texts[anchor], texts[end])
            for name, values in counted.items():
                row[f"{name}_h{h}"] = int(np.sum(values[path]))
            row[f"status_h{h}"] = window_status(continuity[path], h, uncertain_unresolves=True)
            row[f"status_alt_h{h}"] = window_status(continuity[path], h, uncertain_unresolves=False)
        rows.append(row)
    return pd.DataFrame(rows)


def anchor_weights(developer: pd.Series, work: pd.Series) -> pd.DataFrame:
    """The anchor weights of rule A, each summing to 1 per developer.

    Args:
        developer: The developer of each anchor.
        work: The line work of each anchor's target step. Every developer needs some.

    Returns:
        `w_developer` (primary): 1 / (the developer's anchors).
        `w_developer_work` (sensitivity): the target's line work / the developer's total.
        `w_anchor`: 1, for reference.
    """
    total_work = work.groupby(developer).transform("sum")
    assert (total_work > 0).all(), "every developer needs some target line work"
    return pd.DataFrame({"w_developer": 1.0 / developer.groupby(developer).transform("size"),
                         "w_developer_work": work / total_work,
                         "w_anchor": 1.0}, index=developer.index)

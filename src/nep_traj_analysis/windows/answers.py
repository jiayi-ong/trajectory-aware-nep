"""Structural checks of a trajectory_v2 answer, and its labels as one row per step.

The schema check (nep_traj_analysis.request.call_model) makes sure every field is there with an allowed value.
The checks here make sure the parts agree with each other and with the window: one entry per step, phases that
cover the window in order, and boundaries exactly where the phases say. An answer that fails them is recorded as
invalid_output and not used. Which tags go together is measured in the review, not enforced.
"""
import pandas as pd

TABLES = ("labels", "phases", "contexts")
LABEL_COLUMNS = ["run_id", "window_id", "t", "stream_id", "pos", "source_key", "target_key", "is_context",
                 "boundary", "confidence", "tags", "file_identity", "phase_id", "context_id", "context_return",
                 "rationale", "prompt_sha"]


def _number(ref: str) -> int:
    """The number of a reference such as "S12" or "T3"."""
    return int(ref[1:])


def check_answer(answer: dict, n_steps: int) -> list[str]:
    """Lists the reasons an answer cannot be used; an empty list means it can.

    The rules, with the window's states S0 .. Sn and steps T1 .. Tn (n = n_steps):
    - the transitions are exactly T1 .. Tn, in order;
    - the context IDs do not repeat, and every phase names one of them;
    - the phases are P1 .. Pk in order; P1 starts at S0, each next phase starts right after the previous one
      ends, no phase ends before it starts, and the last ends at Sn;
    - T<i> has a boundary other than "none" exactly when a phase other than P1 starts at S<i>, and it is
      "context_switch" exactly when that phase's context differs from the previous phase's.

    Args:
        answer: A schema-valid answer.
        n_steps: The number of steps in the window.

    Returns:
        The reasons, in plain words.
    """
    reasons = []
    transition_ids = [t["transition_id"] for t in answer["transitions"]]
    expected_ids = [f"T{i}" for i in range(1, n_steps + 1)]
    if transition_ids != expected_ids:
        reasons.append(f"transitions are {transition_ids}, expected T1 to T{n_steps} in order")
    context_ids = [c["context_id"] for c in answer["contexts"]]
    if len(set(context_ids)) != len(context_ids):
        reasons.append("a context ID is used twice")
    phases = answer["phases"]
    unknown = sorted({p["context_id"] for p in phases} - set(context_ids))
    if unknown:
        reasons.append(f"phases name contexts that are not defined: {unknown}")
    if [p["phase_id"] for p in phases] != [f"P{j}" for j in range(1, len(phases) + 1)]:
        reasons.append("phases are not P1, P2, ... in order")
    starts = [_number(p["start_snapshot"]) for p in phases]
    ends = [_number(p["end_snapshot"]) for p in phases]
    covers = (bool(phases) and starts == [0] + [e + 1 for e in ends[:-1]] and ends[-1] == n_steps
              and all(s <= e for s, e in zip(starts, ends)))
    if not covers:
        reasons.append(f"phases do not cover S0 to S{n_steps} in order without gaps or overlaps")
    if covers and transition_ids == expected_ids:
        expected = ["none"] * n_steps
        for previous, phase, start in zip(phases, phases[1:], starts[1:]):
            expected[start - 1] = "phase_boundary" if phase["context_id"] == previous["context_id"] else "context_switch"
        wrong = [f"T{i}" for i, (t, e) in enumerate(zip(answer["transitions"], expected), start=1) if t["boundary"] != e]
        if wrong:
            reasons.append(f"boundaries disagree with the phases at {', '.join(wrong)}")
    return reasons


def flatten_answer(answer: dict, window_steps: pd.DataFrame, base: dict) -> dict[str, pd.DataFrame]:
    """Turns a checked answer into one label row per step, and its phases and contexts.

    Args:
        answer: An answer that passed `check_answer`.
        window_steps: The window's rows of steps.csv, in order of `t` (1 .. n).
        base: Columns repeated on every row: `run_id`, `window_id` and `prompt_sha`.

    Returns:
        "labels" (LABEL_COLUMNS), "phases" and "contexts" tables. `phase_id` and `context_id` of a step are those
        of the phase its target state S<t> belongs to; `context_return` marks a context switch into a context
        that an earlier phase of the window already worked in.
    """
    phases = answer["phases"]
    phase_of_state = {}
    seen_before: dict[str, set[str]] = {}
    seen: set[str] = set()
    for phase in phases:
        seen_before[phase["phase_id"]] = set(seen)
        seen.add(phase["context_id"])
        for k in range(_number(phase["start_snapshot"]), _number(phase["end_snapshot"]) + 1):
            phase_of_state[k] = phase
    rows = []
    for step, transition in zip(window_steps.to_dict("records"), answer["transitions"]):
        phase = phase_of_state[step["t"]]
        rows.append({
            **base, **{c: step[c] for c in ["t", "stream_id", "pos", "source_key", "target_key", "is_context"]},
            "boundary": transition["boundary"], "confidence": transition["confidence"],
            "tags": ";".join(transition["tags"]), "file_identity": transition["file_identity"],
            "phase_id": phase["phase_id"], "context_id": phase["context_id"],
            "context_return": transition["boundary"] == "context_switch"
                              and phase["context_id"] in seen_before[phase["phase_id"]],
            "rationale": transition["rationale"]})
    phase_rows = [{**base, **{k: p[k] for k in ["phase_id", "context_id", "start_snapshot", "end_snapshot",
                                                 "intent_summary"]}} for p in phases]
    context_rows = [{**base, "context_id": c["context_id"], "description": c["description"]}
                    for c in answer["contexts"]]
    return {"labels": pd.DataFrame(rows, columns=LABEL_COLUMNS), "phases": pd.DataFrame(phase_rows),
            "contexts": pd.DataFrame(context_rows)}

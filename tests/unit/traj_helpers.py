"""Shared builders for the trajectory-analysis tests: DECODE rows, Parquet files and a fake client."""
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from nep_traj_analysis.decode import add_parsed_columns, order_rows

START = 1_700_000_000  # 2023-11-14T22:13:20Z; tests check this never reaches a prompt


def decode_row(**overrides: object) -> dict:
    """Returns one complete, valid DECODE row with fake values; keyword arguments replace fields."""
    row = {
        "outcome_completion_id": "g1",
        "edit_completion_id": "e1",
        "edit_timestamp": START,
        "outcome_timestamp": START + 6000,
        "is_outcome": False,
        "user_id": "user-secret",
        "model": "model-x",
        "edit_full_file": "def f():\n    return 1\n",
        "edit_full_snippet": "return 1",
        "edit_snippet": "return 1",
        "outcome": "return 2",
        "outcome_snippet": "return 2",
        "outcome_full_snippet": "return 2",
        "outcome_full_file": "def f():\n    return 2\n",
    }
    row.update(overrides)
    return row


def traj_rows(group_id: str, files: list[str], start: int = START) -> list[dict]:
    """Returns one row per file text for one group, 60 seconds apart.

    The edit snippet is the file's first line, so it is always contained in the file.
    """
    rows = []
    for index, text in enumerate(files):
        first_line = text.split("\n")[0]
        rows.append(decode_row(
            outcome_completion_id=group_id,
            edit_completion_id=f"{group_id}-e{index}",
            edit_timestamp=start + 60 * index,
            outcome_timestamp=start + 60 * len(files),
            edit_full_file=text,
            edit_full_snippet=first_line,
            edit_snippet=first_line,
        ))
    return rows


def write_parquet(directory: Path, name: str, rows: list[dict]) -> Path:
    """Writes rows to a Parquet file through pyarrow and returns its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def ordered_frame(rows: list[dict]) -> pd.DataFrame:
    """Runs rows through the prepare steps up to ordering: locators, parsed columns, order."""
    df = pd.DataFrame(rows)
    df["source_file"] = "a.parquet"
    df["source_row"] = range(len(df))
    df, _ = add_parsed_columns(df)
    return order_rows(df, pd.Series(True, index=df.index))


def final(stop_reason: str, text: str, input_tokens: int = 1000, output_tokens: int = 500) -> SimpleNamespace:
    """Builds a fake final message with one text block."""
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        stop_details=None,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens,
                              cache_creation_input_tokens=0, cache_read_input_tokens=0),
    )


class _FakeStream:
    """Context manager returned by FakeClient.messages.stream."""

    def __init__(self, client: "FakeClient", params: dict) -> None:
        self.client, self.params = client, params

    def __enter__(self) -> "_FakeStream":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def get_final_message(self) -> object:
        if self.client.raises is not None:
            raise self.client.raises
        return self.client.responses(self.params)


class FakeClient:
    """Stands in for anthropic.Anthropic: messages.stream(**params) answers from a function or raises.

    Every call's params are kept in `params`; `calls` is their number.
    """

    def __init__(self, responses: Callable[[dict], object] | None = None, raises: Exception | None = None) -> None:
        self.responses, self.raises = responses, raises
        self.params: list[dict] = []
        self.messages = SimpleNamespace(stream=self._stream)

    def _stream(self, **params: object) -> _FakeStream:
        self.params.append(params)  # list.append is atomic under the GIL, so threads are safe here
        return _FakeStream(self, params)

    @property
    def calls(self) -> int:
        return len(self.params)


def fake_trajectory_response(n_snapshots: int, outcome_ids: list[str]) -> dict:
    """A minimal valid trajectory_v1 answer: one context, one phase over everything, one refactor per transition.

    Every list field has at least one entry, so every table gets rows.
    """
    last = f"S{n_snapshots - 1}"
    return {
        "contexts": [{"context_id": "C1", "description": "the function f", "confidence": "high",
                      "evidence_refs": ["S0"]}],
        "phases": [{"phase_id": "P1", "context_id": "C1", "start_snapshot": "S0", "end_snapshot": last,
                    "intent_summary": "change f", "confidence": "medium", "evidence_refs": ["S0", last]}],
        "transitions": [{"transition_id": f"T{i}", "rationale": "restructures f", "tags": ["refactor"],
                         "boundary": "none", "confidence": "medium", "evidence_refs": [f"T{i}"],
                         "alternative_explanation": "",
                         "formatting_note": "spacing changed" if i == 1 else "",
                         "formatting_aspects": ["spacing_within_lines"] if i == 1 else []}
                        for i in range(1, n_snapshots)],
        "links": [{"from_snapshot": "S0", "to_snapshot": last, "rationale": "returns to f", "kind": "recurrence",
                   "confidence": "low", "evidence_refs": ["S0", last]}],
        "group_behavior": [{"rationale": "one goal", "tag": "steady_progression", "scope": "group",
                            "confidence": "medium", "evidence_refs": ["P1"]}],
        "outcome_alignment": [{"outcome_id": o, "relation_description": "same as the last snapshot",
                               "provisional_relation": "matches_final", "confidence": "high",
                               "evidence_refs": [o, last]} for o in outcome_ids],
        "quality_flags": [{"target_ref": "group", "rationale": "little context", "flag": "missing_context",
                           "confidence": "low"}],
        "recommendations": [{"action_description": "keep it and mark it", "provisional_action": "flag_only",
                             "targets": ["P1"], "rationale": "nothing to remove", "confidence": "medium"}],
        "uncertainties": ["whether all snapshots are one file"],
    }


def fake_synthesis_response(group_ids: list[str]) -> dict:
    """A minimal valid synthesis_v1 answer that cites the given groups."""
    return {
        "patterns": "Most trajectories are one steady phase (see segment_sizes).",
        "exceptions": "None stand out.",
        "uncertainty_and_coverage": "Coverage is small; see coverage.",
        "implications_segmentation": "Gaps alone do not mark phases.",
        "implications_resampling_normalization": "Keep every snapshot.",
        "formatting_rule_evidence": "fmt_trailing agrees best (see formatting_rules).",
        "proposed_outcome_relation_labels": [
            {"name": "matches_final", "definition": "The outcome equals the last snapshot.",
             "example_group_ids": group_ids[:1]}],
        "proposed_recommendation_actions": [
            {"name": "flag_only", "definition": "Keep the trajectory and mark it.", "example_group_ids": group_ids}],
        "trajectories_to_review": [{"group_id": g, "reason": "representative"} for g in group_ids],
    }


def fake_window_response(n_steps: int, boundary_at: int | None = None, switch: bool = False) -> dict:
    """A valid trajectory_v2 answer: one phase, or two with a boundary at T<boundary_at>."""
    contexts = [{"context_id": "C1", "description": "one area"}]
    if boundary_at is None:
        phases = [{"phase_id": "P1", "context_id": "C1", "start_snapshot": "S0", "end_snapshot": f"S{n_steps}",
                   "intent_summary": "work"}]
    else:
        second = "C2" if switch else "C1"
        if switch:
            contexts.append({"context_id": "C2", "description": "another area"})
        phases = [{"phase_id": "P1", "context_id": "C1", "start_snapshot": "S0",
                   "end_snapshot": f"S{boundary_at - 1}", "intent_summary": "first"},
                  {"phase_id": "P2", "context_id": second, "start_snapshot": f"S{boundary_at}",
                   "end_snapshot": f"S{n_steps}", "intent_summary": "second"}]
    transitions = [{"transition_id": f"T{i}", "rationale": "r", "tags": ["functional_addition"],
                    "file_identity": "same_file",
                    "boundary": ("none" if i != boundary_at else ("context_switch" if switch else "phase_boundary")),
                    "confidence": "high"} for i in range(1, n_steps + 1)]
    return {"contexts": contexts, "phases": phases, "transitions": transitions, "uncertainties": []}


def fake_window_response_v3(n_steps: int, change_at: int | None = None) -> dict:
    """A valid trajectory_v3 answer: "unclear" at T1, "yes" at T<change_at>, and "no" elsewhere."""
    transitions = []
    for i in range(1, n_steps + 1):
        intent = "unclear" if i == 1 else ("yes" if i == change_at else "no")
        transitions.append({"step_id": f"T{i}", "rationale": "r", "previous_goal": "" if i == 1 else "goal",
                            "step_goal": "goal", "edit_kind": "substantive", "file_identity": "same_file",
                            "intent_change": intent, "confidence": "unknown" if intent == "unclear" else "high",
                            "uncertainty": "no earlier steps" if intent == "unclear" else ""})
    return {"transitions": transitions}

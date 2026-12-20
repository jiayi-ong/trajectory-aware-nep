"""Reference checks on LLM answers and flattening into five tables (design 6.9, annotate steps 2 and 3).

An answer that passes the schema can still be impossible: it can cite S10 in a
five-snapshot trajectory, skip or repeat a transition, or define a phase that
ends before it starts. check_response lists such problems; the annotate stage
then records the answer as invalid_output, without resampling it.

Labels are lowercased when flattened, because structured outputs do not
guarantee the capitalization of enum values.
"""
import re

import pandas as pd

from nep_traj_analysis.runner import latest_by_group

BASE_COLUMNS = ("run_id", "group_id", "prompt_name", "prompt_sha")
TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "contexts": (*BASE_COLUMNS, "context_id", "description", "confidence", "evidence_refs"),
    "segments": (*BASE_COLUMNS, "phase_id", "context_id", "start_snapshot", "end_snapshot", "n_snapshots",
                 "intent_summary", "confidence", "evidence_refs"),
    "links": (*BASE_COLUMNS, "link_id", "link_type", "from_ref", "to_ref", "label", "confidence", "rationale",
              "evidence_refs", "alternative_explanation"),
    "annotations": (*BASE_COLUMNS, "annotation_id", "scope", "target_ref", "tag", "tag_kind", "confidence",
                    "rationale", "description", "evidence_refs", "alternative_explanation"),
    "recommendations": (*BASE_COLUMNS, "recommendation_id", "action_description", "provisional_action", "targets",
                        "rationale", "confidence"),
}

_ID = re.compile(r"^([STOCP])(\d+)$")


def _snapshot_index(ref: str) -> int | None:
    """Returns i for "S<i>", or None for anything else."""
    match = _ID.match(ref)
    return int(match.group(2)) if match and match.group(1) == "S" else None


def check_response(parsed: dict, n_snapshots: int, outcome_ids: set[str]) -> list[str]:
    """Lists every reference problem in one answer; an empty list means it is consistent.

    Checks:
    - every cited ID exists: S0..S<n-1>, T1..T<n-1>, the given O<k>, and the
      C<j> and P<j> the answer defines; "group" is allowed only as a scope or target;
    - the transitions are exactly T1..T<n-1>, each once;
    - context and phase IDs are unique; each phase has start <= end and an existing context;
    - each outcome_alignment entry names an existing O<k>.

    Args:
        parsed: The JSON answer.
        n_snapshots: The trajectory's snapshot count.
        outcome_ids: Its outcome variant IDs.

    Returns:
        One reason per problem.
    """
    reasons: list[str] = []
    context_ids = [c["context_id"] for c in parsed["contexts"]]
    phase_ids = [p["phase_id"] for p in parsed["phases"]]
    for kind, ids in (("context", context_ids), ("phase", phase_ids)):
        for duplicate in sorted({i for i in ids if ids.count(i) > 1}):
            reasons.append(f"{kind} {duplicate} is defined more than once")
    defined = ({f"S{i}" for i in range(n_snapshots)} | {f"T{i}" for i in range(1, n_snapshots)}
               | set(outcome_ids) | set(context_ids) | set(phase_ids))

    def check(ref: str, where: str, allow_group: bool = False, snapshot_only: bool = False) -> None:
        if allow_group and ref == "group":
            return
        if ref not in defined or (snapshot_only and _snapshot_index(ref) is None):
            reasons.append(f"{where} cites {ref}, which does not exist")

    for section in ("contexts", "phases", "transitions", "links", "group_behavior", "outcome_alignment"):
        for position, entry in enumerate(parsed[section]):
            for ref in entry["evidence_refs"]:
                check(ref, f"{section}[{position}].evidence_refs")

    seen = [t["transition_id"] for t in parsed["transitions"]]
    expected = [f"T{i}" for i in range(1, n_snapshots)]
    for transition_id in expected:
        if seen.count(transition_id) != 1:
            reasons.append(f"{transition_id} has {seen.count(transition_id)} transition entries, expected 1")
    for transition_id in sorted(set(seen) - set(expected)):
        reasons.append(f"transition entry {transition_id} does not exist")

    for phase in parsed["phases"]:
        check(phase["start_snapshot"], f"phase {phase['phase_id']} start", snapshot_only=True)
        check(phase["end_snapshot"], f"phase {phase['phase_id']} end", snapshot_only=True)
        start, end = _snapshot_index(phase["start_snapshot"]), _snapshot_index(phase["end_snapshot"])
        if start is not None and end is not None and start > end:
            reasons.append(f"phase {phase['phase_id']} ends ({phase['end_snapshot']}) before it starts "
                           f"({phase['start_snapshot']})")
        if phase["context_id"] not in context_ids:
            reasons.append(f"phase {phase['phase_id']} uses context {phase['context_id']}, which does not exist")
    for position, link in enumerate(parsed["links"]):
        check(link["from_snapshot"], f"links[{position}].from_snapshot", snapshot_only=True)
        check(link["to_snapshot"], f"links[{position}].to_snapshot", snapshot_only=True)
    for position, entry in enumerate(parsed["group_behavior"]):
        check(entry["scope"], f"group_behavior[{position}].scope", allow_group=True)
    for position, entry in enumerate(parsed["quality_flags"]):
        check(entry["target_ref"], f"quality_flags[{position}].target_ref", allow_group=True)
    for position, entry in enumerate(parsed["recommendations"]):
        for ref in entry["targets"]:
            check(ref, f"recommendations[{position}].targets")
    for position, entry in enumerate(parsed["outcome_alignment"]):
        if entry["outcome_id"] not in outcome_ids:
            reasons.append(f"outcome_alignment[{position}] names {entry['outcome_id']}, which does not exist")
    return reasons


def _join(values: list[str]) -> str:
    """Joins a list for one CSV cell."""
    return ";".join(values)


def flatten_response(parsed: dict, base: dict) -> dict[str, list[dict]]:
    """Turns one checked answer into rows for the five tables.

    - links: one "boundary" row per transition (including boundary "none")
      and one "non_adjacent" row per link;
    - annotations: one row per tag assignment, from transition tags
      (behavior), formatting aspects, group behavior (episode), quality flags
      and outcome alignment (outcome_relation). Scope is "transition",
      "group" or "outcome_variant"; target_ref keeps the exact target.

    Args:
        parsed: A checked answer.
        base: run_id, group_id, prompt_name and prompt_sha, copied into every row.

    Returns:
        Rows per table name.
    """
    contexts = [{**base, "context_id": c["context_id"], "description": c["description"],
                 "confidence": c["confidence"], "evidence_refs": _join(c["evidence_refs"])}
                for c in parsed["contexts"]]
    segments = []
    for phase in parsed["phases"]:
        start, end = _snapshot_index(phase["start_snapshot"]), _snapshot_index(phase["end_snapshot"])
        segments.append({**base, "phase_id": phase["phase_id"], "context_id": phase["context_id"],
                         "start_snapshot": phase["start_snapshot"], "end_snapshot": phase["end_snapshot"],
                         "n_snapshots": end - start + 1, "intent_summary": phase["intent_summary"],
                         "confidence": phase["confidence"], "evidence_refs": _join(phase["evidence_refs"])})

    transitions = sorted(parsed["transitions"], key=lambda t: int(t["transition_id"][1:]))
    links = []
    for t in transitions:
        i = int(t["transition_id"][1:])
        links.append({**base, "link_id": t["transition_id"], "link_type": "boundary", "from_ref": f"S{i - 1}",
                      "to_ref": f"S{i}", "label": t["boundary"].lower(), "confidence": t["confidence"],
                      "rationale": t["rationale"], "evidence_refs": _join(t["evidence_refs"]),
                      "alternative_explanation": t["alternative_explanation"]})
    for position, link in enumerate(parsed["links"], start=1):
        links.append({**base, "link_id": f"L{position}", "link_type": "non_adjacent",
                      "from_ref": link["from_snapshot"], "to_ref": link["to_snapshot"], "label": link["kind"].lower(),
                      "confidence": link["confidence"], "rationale": link["rationale"],
                      "evidence_refs": _join(link["evidence_refs"]), "alternative_explanation": ""})

    annotations: list[dict] = []

    def annotate(scope: str, target: str, tag: str, kind: str, confidence: str, rationale: str = "",
                 description: str = "", refs: list[str] | None = None, alternative: str = "") -> None:
        annotations.append({**base, "annotation_id": f"A{len(annotations) + 1}", "scope": scope,
                            "target_ref": target, "tag": tag.lower(), "tag_kind": kind, "confidence": confidence,
                            "rationale": rationale, "description": description,
                            "evidence_refs": _join(refs or []), "alternative_explanation": alternative})

    for t in transitions:
        for tag in t["tags"]:
            annotate("transition", t["transition_id"], tag, "behavior", t["confidence"], t["rationale"],
                     refs=t["evidence_refs"], alternative=t["alternative_explanation"])
        for aspect in t["formatting_aspects"]:
            annotate("transition", t["transition_id"], aspect, "formatting_aspect", t["confidence"],
                     description=t["formatting_note"], refs=t["evidence_refs"])
    for entry in parsed["group_behavior"]:
        annotate("group", entry["scope"], entry["tag"], "episode", entry["confidence"], entry["rationale"],
                 refs=entry["evidence_refs"])
    for entry in parsed["quality_flags"]:
        annotate("group", entry["target_ref"], entry["flag"], "quality_flag", entry["confidence"], entry["rationale"])
    for entry in parsed["outcome_alignment"]:
        annotate("outcome_variant", entry["outcome_id"], entry["provisional_relation"], "outcome_relation",
                 entry["confidence"], description=entry["relation_description"], refs=entry["evidence_refs"])

    recommendations = [{**base, "recommendation_id": f"R{position}", "action_description": r["action_description"],
                        "provisional_action": r["provisional_action"].lower(), "targets": _join(r["targets"]),
                        "rationale": r["rationale"], "confidence": r["confidence"]}
                       for position, r in enumerate(parsed["recommendations"], start=1)]
    return {"contexts": contexts, "segments": segments, "links": links, "annotations": annotations,
            "recommendations": recommendations}


def build_tables(records: list[dict], base_by_group: dict[str, dict]) -> dict[str, pd.DataFrame]:
    """Builds the five tables from every group's latest record, when that record is ok.

    Groups are processed in sorted order, so a rebuild gives identical files.

    Args:
        records: All records from responses.jsonl.
        base_by_group: The base columns of each group.

    Returns:
        One frame per table, with exactly TABLE_COLUMNS[name], even when empty.
    """
    rows: dict[str, list[dict]] = {name: [] for name in TABLE_COLUMNS}
    latest = latest_by_group(records)
    for group_id in sorted(latest):
        record = latest[group_id]
        if record["status"] != "ok":
            continue
        for name, table_rows in flatten_response(record["parsed"], base_by_group[group_id]).items():
            rows[name].extend(table_rows)
    return {name: pd.DataFrame(rows[name], columns=list(columns)) for name, columns in TABLE_COLUMNS.items()}

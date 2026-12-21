"""Per-trajectory Markdown reports (design 6.9, annotate step 4; analysis spec "Output tables").

A report is rendered only from the deterministic tables, the validation flags
and the checked LLM tables, never from free model output. Reports contain
code-derived prose (rationales), so they are written to the raw folder only.
"""
import math

import pandas as pd

REPORT_SECTIONS = (
    "Scope and integrity",
    "Objectives and phases",
    "Transition evidence",
    "Boundaries and recurrence",
    "Outcome alignment",
    "Cleansing and normalization recommendations",
    "Uncertainties",
)


def _cell(value: object) -> str:
    """Formats one table cell: floats to 3 decimals, missing values blank, pipes escaped."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, float):
        value = round(value, 3)
    return str(value).replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").replace("\r", " ")


def markdown_table(df: pd.DataFrame) -> str:
    """Renders a pipe table, or "(no rows)" for an empty frame."""
    if df.empty:
        return "(no rows)"
    lines = ["| " + " | ".join(_cell(c) for c in df.columns) + " |",
             "|" + "---|" * len(df.columns)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(_cell(v) for v in row) + " |")
    return "\n".join(lines)


def _of_group(df: pd.DataFrame, group_id: str) -> pd.DataFrame:
    """Rows of one group."""
    return df[df["group_id"] == group_id]


def _transition_evidence(transitions: pd.DataFrame, links: pd.DataFrame, annotations: pd.DataFrame) -> pd.DataFrame:
    """Joins deterministic transition measures with the LLM boundary label and tags."""
    columns = ["transition_id", "gap_s", "normalized_churn", "char_similarity",
               "fmt_trailing_only", "fmt_intraline_only", "fmt_all_ws_only", "restores_earlier"]
    table = transitions[columns].copy()
    boundaries = links[links["link_type"] == "boundary"].set_index("link_id")["label"]
    behavior = annotations[annotations["tag_kind"] == "behavior"]
    tags = behavior.groupby("target_ref")["tag"].agg(";".join)
    table["llm_boundary"] = table["transition_id"].map(boundaries)
    table["llm_tags"] = table["transition_id"].map(tags)
    return table


def render_trajectory_report(group: dict, flags: pd.DataFrame, transitions: pd.DataFrame,
                             tables: dict[str, pd.DataFrame], record: dict | None) -> str:
    """Renders one trajectory's report with the fixed sections of the analysis spec.

    Args:
        group: The group's row of groups.csv.
        flags: Validation flags (all groups; filtered here).
        transitions: transitions.csv (all sampled groups; filtered here).
        tables: The five LLM tables from annotations.build_tables (filtered here).
        record: The group's latest response record, or None if never attempted.

    Returns:
        The Markdown text. When there is no ok record, every section after the
        first reads "unknown: no valid LLM response (status X)".
    """
    group_id = group["group_id"]
    status = record["status"] if record else "not attempted"
    mine = {name: _of_group(frame, group_id) for name, frame in tables.items()}
    annotations = mine["annotations"]

    integrity = [
        markdown_table(pd.DataFrame({"measure": list(group), "value": list(group.values())})),
        "",
        "Validation flags:",
        "",
        markdown_table(_of_group(flags, group_id)[["rule_id", "severity", "field", "evidence"]]),
        "",
        f"LLM response status: {status}",
    ]
    if record and record.get("error_message"):
        integrity.append(f"Reason: {record['error_message']}")
    bodies = {"Scope and integrity": "\n".join(integrity)}

    if status != "ok":
        unknown = f"unknown: no valid LLM response (status {status})"
        bodies.update({section: unknown for section in REPORT_SECTIONS[1:]})
    else:
        links = mine["links"]
        by_kind = {kind: annotations[annotations["tag_kind"] == kind] for kind in
                   ("episode", "outcome_relation", "formatting_aspect", "quality_flag")}
        uncertainties = record["parsed"]["uncertainties"]
        bodies.update({
            "Objectives and phases": "\n\n".join([
                "Contexts:",
                markdown_table(mine["contexts"][["context_id", "description", "confidence", "evidence_refs"]]),
                "Phases:",
                markdown_table(mine["segments"][["phase_id", "context_id", "start_snapshot", "end_snapshot",
                                                 "n_snapshots", "intent_summary", "confidence"]]),
            ]),
            "Transition evidence": markdown_table(
                _transition_evidence(_of_group(transitions, group_id), links, annotations)),
            "Boundaries and recurrence": "\n\n".join([
                "Boundaries and non-adjacent links:",
                markdown_table(links[(links["link_type"] == "non_adjacent") | (links["label"] != "none")][
                    ["link_id", "link_type", "from_ref", "to_ref", "label", "confidence", "rationale"]]),
                "Group behavior:",
                markdown_table(by_kind["episode"][["target_ref", "tag", "confidence", "rationale"]]),
            ]),
            "Outcome alignment": markdown_table(
                by_kind["outcome_relation"][["target_ref", "tag", "confidence", "description", "evidence_refs"]]),
            "Cleansing and normalization recommendations": "\n\n".join([
                "Recommendations:",
                markdown_table(mine["recommendations"][["recommendation_id", "action_description",
                                                        "provisional_action", "targets", "confidence"]]),
                "Formatting aspects:",
                markdown_table(by_kind["formatting_aspect"][["target_ref", "tag", "description"]]),
                "Quality flags:",
                markdown_table(by_kind["quality_flag"][["target_ref", "tag", "confidence", "rationale"]]),
            ]),
            "Uncertainties": "\n".join(f"- {u}" for u in uncertainties) or "(none stated)",
        })

    parts = [f"# Trajectory {group_id} ({group['file_key']})"]
    for section in REPORT_SECTIONS:
        parts += ["", f"## {section}", "", bodies[section]]
    return "\n".join(parts) + "\n"

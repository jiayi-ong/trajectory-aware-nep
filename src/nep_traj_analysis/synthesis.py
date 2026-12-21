"""Synthesis prompt input, the cross-trajectory report, and loading a run's results (design 6.10).

The synthesis model receives only aggregate tables and compact per-trajectory
summaries of the checked LLM tables; it never sees code. Its answer is shown
in the report under its own heading, clearly separated from the measured
statistics, because it is interpretation, not observation.
"""
import json
from pathlib import Path
from string import Template

import pandas as pd
import yaml

from nep_traj_analysis.prompts import PromptSpec
from nep_traj_analysis.reports import markdown_table
from nep_traj_analysis.run_files import METADATA_FILE, POOL_METADATA_FILE, read_csv
from nep_traj_analysis.statistics import POINTS_TABLE, STATISTICS_TABLES

# The order of design 6.10 step 1: coverage, the validation summary, then the other statistics.
REPORT_TABLES = ("coverage", "validation_summary", *STATISTICS_TABLES[1:])
REPORT_FILE = "cross_trajectory_report.md"
# (schema field, report heading), in the schema's order.
SYNTHESIS_FIELDS = (
    ("patterns", "Patterns"),
    ("exceptions", "Exceptions"),
    ("uncertainty_and_coverage", "Uncertainty and coverage"),
    ("implications_segmentation", "Implications for segmentation"),
    ("implications_resampling_normalization", "Implications for resampling and normalization"),
    ("formatting_rule_evidence", "Formatting-rule evidence"),
    ("proposed_outcome_relation_labels", "Proposed outcome-relation labels"),
    ("proposed_recommendation_actions", "Proposed recommendation actions"),
    ("trajectories_to_review", "Trajectories to review"),
)


def _records(df: pd.DataFrame, columns: list[str]) -> list[dict]:
    """The given columns of each row as plain dicts, with missing values as empty strings."""
    # .item() turns numpy scalars into plain Python values, so json.dumps writes 3, not "3".
    return [{c: ("" if pd.isna(v) else v.item() if hasattr(v, "item") else v) for c, v in zip(columns, row)}
            for row in df[columns].itertuples(index=False)]


def trajectory_summaries(tables: dict[str, pd.DataFrame], groups: pd.DataFrame, ok: set[str]) -> list[dict]:
    """Compact summaries of each ok trajectory's checked LLM tables, in group order.

    Rationales are left out: they cite code most often, and the synthesis
    needs the labels and descriptions, not the reasoning behind each one.
    Boundary rows labelled "none" are left out to keep the summaries short.

    Args:
        tables: The five LLM tables.
        groups: groups.csv, for each group's stratum.
        ok: Group IDs whose latest response is ok.

    Returns:
        One dict per ok group with group_id, stratum, contexts, phases,
        links, outcome_descriptions, action_descriptions and formatting_notes.
    """
    stratum = groups.set_index("group_id")["stratum"]
    summaries = []
    for group_id in sorted(ok):
        def of(name: str) -> pd.DataFrame:
            return tables[name][tables[name]["group_id"] == group_id]

        links = of("links")
        links = links[(links["link_type"] == "non_adjacent") | (links["label"] != "none")]
        annotations = of("annotations")
        outcomes = annotations[annotations["tag_kind"] == "outcome_relation"].rename(
            columns={"target_ref": "outcome_id", "tag": "provisional_relation"})
        aspects = annotations[annotations["tag_kind"] == "formatting_aspect"]
        notes = [{"transition_id": t, "aspects": sorted(part["tag"]), "note": str(part["description"].iloc[0])}
                 for t, part in aspects.groupby("target_ref", sort=True)]
        summaries.append({
            "group_id": group_id,
            "stratum": stratum[group_id],
            "contexts": _records(of("contexts"), ["context_id", "description", "confidence"]),
            "phases": _records(of("segments"), ["phase_id", "context_id", "start_snapshot", "end_snapshot",
                                                "n_snapshots", "intent_summary", "confidence"]),
            "links": _records(links, ["link_id", "link_type", "from_ref", "to_ref", "label"]),
            "outcome_descriptions": _records(outcomes, ["outcome_id", "provisional_relation", "description"]),
            "action_descriptions": _records(of("recommendations"), ["provisional_action", "action_description"]),
            "formatting_notes": notes,
        })
    return summaries


def render_synthesis(spec: PromptSpec, stats: dict[str, pd.DataFrame], summaries: list[dict]) -> str:
    """Renders the synthesis user message: each table as CSV under "### <name>", then one JSON line per summary."""
    statistics = "\n\n".join(f"### {name}\n\n{df.to_csv(index=False, lineterminator=chr(10)).rstrip()}"
                             for name, df in stats.items())
    lines = "\n".join(json.dumps(s, ensure_ascii=False, default=str) for s in summaries) or "(no trajectories)"
    return Template(spec.user_template).substitute(statistics=statistics, summaries=lines)


def _interpretation(field: str, value: object, run_dir: str, file_keys: dict[str, str]) -> str:
    """Renders one synthesis field as Markdown."""
    if field in ("proposed_outcome_relation_labels", "proposed_recommendation_actions"):
        return markdown_table(pd.DataFrame(
            [{"name": p["name"], "definition": p["definition"], "example_group_ids": "; ".join(p["example_group_ids"])}
             for p in value], columns=["name", "definition", "example_group_ids"]))
    if field == "trajectories_to_review":
        rows = []
        for entry in value:
            key = file_keys.get(entry["group_id"])
            # The model may name a group it was never shown; say so rather than invent a path.
            rows.append({"group_id": entry["group_id"], "file_key": key or "(not a sampled group)",
                         "reason": entry["reason"], "local_report": f"{run_dir}/reports/{key}.md" if key else ""})
        return markdown_table(pd.DataFrame(rows, columns=["group_id", "file_key", "reason", "local_report"]))
    return str(value)


def render_cross_report(metadata: dict, stats: dict[str, pd.DataFrame], record: dict | None,
                        file_keys: dict[str, str]) -> str:
    """Renders cross_trajectory_report.md: run header, statistics tables, then the labelled LLM interpretation.

    Args:
        metadata: The run metadata.
        stats: The aggregate tables, in report order.
        record: The synthesis response record, or None if no call was made.
        file_keys: file_key per sampled group ID, for drill-down paths.

    Returns:
        The report text.
    """
    run_id = metadata["run_id"]
    llm = metadata["config"]["llm"]
    prompt_hashes = ", ".join(f"{name} ({sha[:12]})" for name, sha in metadata["versions"]["prompts"].items())
    lines = [f"# Cross-trajectory report: {run_id}", "", str(metadata.get("description") or ""), "",
             f"Model: {llm['model']} (effort {llm['effort']}). Prompts: {prompt_hashes}.", "",
             "Per-trajectory reports are local files in the raw run folder; they are not committed.", "",
             "## Statistics", ""]
    for name, df in stats.items():
        lines += [f"### {name}", "", markdown_table(df), ""]
    lines += ["## LLM interpretation (synthesis_v1)", "",
              "The sections below are the synthesis model's interpretation of the tables above. "
              "They are hypotheses to check against the tables and the per-trajectory reports, not measurements.", ""]
    ok = record is not None and record.get("status") == "ok"
    status = "not attempted" if record is None else record.get("status")
    run_dir = Path(metadata["config"]["output_root"], run_id).as_posix()
    for field, heading in SYNTHESIS_FIELDS:
        body = (_interpretation(field, record["parsed"][field], run_dir, file_keys) if ok
                else f"unknown: no valid synthesis response (status {status})")
        lines += [f"### {heading}", "", body, ""]
    return "\n".join(lines)


def report_section(report: str, heading: str) -> str:
    """Returns one section of a Markdown report, from its heading line to the next heading of the same or higher level.

    Args:
        report: The report text.
        heading: The exact heading line, for example "### Patterns".

    Raises:
        KeyError: If the heading is not in the report.
    """
    lines = report.split("\n")
    if heading not in lines:
        raise KeyError(f"heading {heading!r} not found in the report")
    start = lines.index(heading)
    level = len(heading) - len(heading.lstrip("#"))
    end = len(lines)
    for i in range(start + 1, len(lines)):
        hashes = len(lines[i]) - len(lines[i].lstrip("#"))
        if 0 < hashes <= level and lines[i][hashes:hashes + 1] == " ":
            end = i
            break
    return "\n".join(lines[start:end]).rstrip() + "\n"


def load_run_results(results_dir: Path) -> dict:
    """Loads a run's committed results: metadata, every table and the cross-trajectory report.

    The tables are the aggregate ones (REPORT_TABLES), columns and the per-transition boundary_points.

    Raises:
        FileNotFoundError: Naming the first missing file.
    """
    names = [METADATA_FILE, "columns.csv", *(f"{t}.csv" for t in REPORT_TABLES), f"{POINTS_TABLE}.csv", REPORT_FILE]
    for name in names:
        if not (results_dir / name).exists():
            raise FileNotFoundError(f"{results_dir / name} is missing; has the synthesize stage run?")
    results: dict = {"metadata": yaml.safe_load((results_dir / METADATA_FILE).read_text(encoding="utf-8"))}
    for table in ("columns", *REPORT_TABLES, POINTS_TABLE):
        results[table] = read_csv(results_dir / f"{table}.csv")
    # A Windows checkout (git core.autocrlf) may have turned the written LF into CRLF; report_section splits on LF.
    results["report"] = (results_dir / REPORT_FILE).read_bytes().decode("utf-8").replace("\r\n", "\n")
    return results


def load_cumulative_results(cumulative_dir: Path) -> dict:
    """Loads a pool's results (results/<run_id>/cumulative/): its metadata, the tables and boundary_points.

    There is no report: the synthesis call interprets one run, and the pool makes no call.

    Raises:
        FileNotFoundError: Naming the first missing file.
    """
    names = [POOL_METADATA_FILE, *(f"{t}.csv" for t in REPORT_TABLES), f"{POINTS_TABLE}.csv"]
    for name in names:
        if not (cumulative_dir / name).exists():
            raise FileNotFoundError(f"{cumulative_dir / name} is missing; has the pool stage run?")
    results: dict = {"metadata": yaml.safe_load((cumulative_dir / POOL_METADATA_FILE).read_text(encoding="utf-8"))}
    for table in (*REPORT_TABLES, POINTS_TABLE):
        results[table] = read_csv(cumulative_dir / f"{table}.csv")
    return results

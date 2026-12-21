"""Prompt catalog and rendering of the trajectory prompt (design 6.6).

Each prompt is a folder `prompts/<name>/` with three files:
- system.md: the fixed instructions;
- user.md: a string.Template with $-placeholders;
- schema.json: the structured-output schema, the single source of every vocabulary.

A released prompt folder is never edited; a change gets a new name. The
SHA-256 over the three files goes into every response record, and resume
refuses to continue if it changed.
"""
import hashlib
import json
import string
from dataclasses import dataclass
from pathlib import Path

from nep_eval.diffs import unified_diff_text
from nep_eval.parsing import fence_for, frame
from nep_traj_analysis.decode import Trajectory

PROMPTS_DIR = Path(__file__).parent / "prompts"


@dataclass(frozen=True)
class PromptSpec:
    """One loaded prompt folder."""

    name: str
    system: str
    user_template: str
    schema: dict
    sha256: str


def normalize_newlines(text: str) -> str:
    """Turns CRLF and lone CR into LF.

    A Windows checkout with core.autocrlf=true has CRLF prompt files; without
    this, the same prompt would hash differently on Windows and macOS.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n")


def load_prompt(name: str, prompts_dir: Path = PROMPTS_DIR) -> PromptSpec:
    """Loads a prompt folder and hashes it.

    Args:
        name: The folder name, such as "trajectory_v1".
        prompts_dir: The catalog folder; only tests point it elsewhere.

    Returns:
        The prompt texts, the parsed schema and a SHA-256 over
        system + "\\0" + user + "\\0" + schema text, all with LF line endings.

    Raises:
        FileNotFoundError: If the folder does not exist; the message lists the available names.
    """
    folder = prompts_dir / name
    if not folder.is_dir():
        available = sorted(p.name for p in prompts_dir.iterdir() if p.is_dir())
        raise FileNotFoundError(f"prompt {name!r} not found in {prompts_dir}; available: {', '.join(available)}")
    system, user, schema_text = (
        normalize_newlines((folder / file).read_text(encoding="utf-8"))
        for file in ("system.md", "user.md", "schema.json")
    )
    digest = hashlib.sha256("\0".join([system, user, schema_text]).encode("utf-8")).hexdigest()
    return PromptSpec(name=name, system=system, user_template=user, schema=json.loads(schema_text), sha256=digest)


def schema_enums(schema: dict) -> set[str]:
    """Returns every enum value found anywhere in a schema."""
    found: set[str] = set()
    stack: list[object] = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            found.update(node.get("enum", []))
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return found


def _ai_label(value: bool | None) -> str:
    """Shows the parsed is_outcome value as yes, no or unknown."""
    return "unknown" if value is None else ("yes" if value else "no")


def render_trajectory(spec: PromptSpec, trajectory: Trajectory) -> str:
    """Renders the user message for one trajectory.

    The message holds code, diffs and order only. It never holds timestamps,
    gaps, computed measures, user IDs or model names (design decision 7).
    Every code block uses one fence, longer than any backtick run in the texts.

    Args:
        spec: A loaded trajectory prompt.
        trajectory: The trajectory to show.

    Returns:
        The user message text.
    """
    snapshots = trajectory.snapshots
    diffs = [unified_diff_text(a.edit_full_file, b.edit_full_file) for a, b in zip(snapshots, snapshots[1:])]
    texts = [s.edit_full_file for s in snapshots] + [s.edit_snippet or "" for s in snapshots]
    texts += diffs + [text for _, text in trajectory.outcome_variants]
    fence = fence_for(texts)

    snapshot_blocks = []
    for i, snapshot in enumerate(snapshots):
        lines = [f"### {snapshot.snapshot_id} (AI completion event: {_ai_label(snapshot.is_ai_completion)})"]
        if i and snapshot.edit_full_file == snapshots[i - 1].edit_full_file:
            lines.append(f"File: identical to {snapshots[i - 1].snapshot_id}.")
        else:
            lines += ["File:", frame(snapshot.edit_full_file, fence)]
        if snapshot.edit_snippet is None:
            lines.append("Edit snippet: (none)")
        else:
            lines += ["Edit snippet:", frame(snapshot.edit_snippet, fence)]
        snapshot_blocks.append("\n".join(lines))

    transition_blocks = []
    for i, diff in enumerate(diffs, start=1):
        header = f"### T{i} ({snapshots[i - 1].snapshot_id} -> {snapshots[i].snapshot_id})"
        transition_blocks.append(header + "\n" + (frame(diff, fence, "diff") if diff else "(no textual change)"))

    outcome_blocks = []
    for variant_id, text in trajectory.outcome_variants:
        carriers = ", ".join(s.snapshot_id for s in snapshots if s.outcome_variant_id == variant_id)
        outcome_blocks.append(f"### {variant_id} (carried by {carriers})\n" + frame(text, fence))

    notes = [f"{a} and {b} were recorded at the same time; their order is ambiguous."
             for a, b in trajectory.ambiguous_pairs]

    return string.Template(spec.user_template).substitute(
        n_snapshots=len(snapshots),
        snapshot_blocks="\n\n".join(snapshot_blocks),
        transition_blocks="\n\n".join(transition_blocks),
        outcome_blocks="\n\n".join(outcome_blocks) or "(no outcome variants recorded)",
        ordering_notes="\n".join(notes) or "(none)",
    )

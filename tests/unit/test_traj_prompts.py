"""Tests for the prompt catalog and the trajectory_v1 prompt (design 6.6)."""
import shutil
from pathlib import Path

import pytest

from nep_traj_analysis.decode import Snapshot, Trajectory
from nep_traj_analysis.prompts import PROMPTS_DIR, load_prompt, render_trajectory, schema_enums
from nep_traj_analysis.run_files import write_text

FORBIDDEN_KEYWORDS = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
                      "minLength", "maxLength", "minItems", "maxItems", "oneOf", "not"}


def snap(i: int, text: str, ai: bool | None = False, snippet: str | None = None,
         variant: str | None = None) -> Snapshot:
    """Builds one snapshot."""
    return Snapshot(f"S{i}", f"e{i}", ai, text, snippet, variant)


def walk(node: object) -> list[dict]:
    """Returns every dict node of a JSON schema."""
    found = []
    if isinstance(node, dict):
        found.append(node)
        for value in node.values():
            found.extend(walk(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(walk(value))
    return found


def copy_prompt(src: Path, dst: Path, crlf: bool) -> None:
    """Copies a prompt folder, optionally converting every LF to CRLF."""
    dst.mkdir(parents=True)
    for path in src.iterdir():
        data = path.read_bytes().replace(b"\r\n", b"\n")
        (dst / path.name).write_bytes(data.replace(b"\n", b"\r\n") if crlf else data)


@pytest.mark.parametrize("name", ["trajectory_v1", "synthesis_v1"])
def test_schema_is_strict(name: str) -> None:
    """Every object forbids extra keys and requires all its properties; no unsupported keywords."""
    spec = load_prompt(name)
    for node in walk(spec.schema):
        if node.get("type") == "object":
            assert node.get("additionalProperties") is False, node
            assert set(node["required"]) == set(node["properties"]), node
        assert not FORBIDDEN_KEYWORDS & set(node), node


@pytest.mark.parametrize("name", ["trajectory_v1", "synthesis_v1"])
def test_every_enum_defined_in_system(name: str) -> None:
    """schema.json is the source of every vocabulary, and system.md defines each value."""
    spec = load_prompt(name)
    missing = sorted(v for v in schema_enums(spec.schema) if f"`{v}`" not in spec.system)
    assert missing == []


def test_reference_fields_have_patterns() -> None:
    """Reference fields are constrained to the ID format, so a malformed ref cannot be generated."""
    props = load_prompt("trajectory_v1").schema["properties"]
    assert props["transitions"]["items"]["properties"]["evidence_refs"]["items"]["pattern"] == "^(S|T|O|C|P)[0-9]+$"
    assert props["phases"]["items"]["properties"]["start_snapshot"]["pattern"] == "^S[0-9]+$"
    assert props["quality_flags"]["items"]["properties"]["target_ref"]["pattern"] == "^((S|T|O|C|P)[0-9]+|group)$"


def test_vocabularies_match_design() -> None:
    """The starter vocabularies are exactly those of design 6.6 and 6.7."""
    enums = schema_enums(load_prompt("trajectory_v1").schema)
    for value in ["functional_addition", "behavior_change", "formatting_only", "incomplete_edit", "refactor",
                  "rollback", "context_switch", "context_return", "no_change", "uncertain",
                  "steady_progression", "exploratory_deviation", "mixed_context",
                  "suspected_truncation", "outcome_mismatch", "ordering_ambiguity", "missing_context",
                  "matches_final", "matches_earlier_snapshot", "extends_final", "diverges",
                  "split_at", "link_episodes", "collapse_redundant", "exclude_snapshots", "exclude_trajectory",
                  "flag_only", "indentation", "trailing_whitespace", "quote_style", "phase_boundary",
                  "recurrence", "high", "medium", "low", "unknown", "other"]:
        assert value in enums, value
    assert "syntax_repair" not in enums


def test_load_prompt_hash_ignores_crlf(tmp_path: Path) -> None:
    """A checkout with CRLF line endings hashes the same as LF; any text edit changes the hash."""
    copy_prompt(PROMPTS_DIR / "trajectory_v1", tmp_path / "lf" / "trajectory_v1", crlf=False)
    copy_prompt(PROMPTS_DIR / "trajectory_v1", tmp_path / "crlf" / "trajectory_v1", crlf=True)
    lf = load_prompt("trajectory_v1", tmp_path / "lf")
    assert lf.sha256 == load_prompt("trajectory_v1", tmp_path / "crlf").sha256
    assert "\r" not in lf.system
    system = tmp_path / "lf" / "trajectory_v1" / "system.md"
    system.write_bytes(system.read_bytes() + b"x")
    assert load_prompt("trajectory_v1", tmp_path / "lf").sha256 != lf.sha256


def test_missing_prompt_lists_available(tmp_path: Path) -> None:
    """An unknown prompt name fails and names the prompts that exist."""
    shutil.copytree(PROMPTS_DIR / "trajectory_v1", tmp_path / "trajectory_v1")
    with pytest.raises(FileNotFoundError, match="trajectory_v1"):
        load_prompt("trajectory_v9", tmp_path)


def make_trajectory() -> Trajectory:
    """Three snapshots: S1 repeats S0, S2 changes the return value; one outcome variant."""
    return Trajectory(
        group_id="grp-1", file_key="g_x",
        snapshots=(snap(0, "def f():\n    return 1\n", snippet="return 1", variant="O1"),
                   snap(1, "def f():\n    return 1\n", ai=None),
                   snap(2, "def f():\n    return 2\n", ai=True, variant="O1")),
        outcome_variants=(("O1", "def f(): return 3"),),
        ambiguous_pairs=(("S1", "S2"),),
    )


def test_render_contains_ids_and_no_leaks() -> None:
    """Every reference is present; nothing about time, people or measures is."""
    text = render_trajectory(load_prompt("trajectory_v1"), make_trajectory())
    for ref in ["S0", "S1", "S2", "T1", "T2", "O1"]:
        assert f"### {ref}" in text
    assert text.startswith("Number of snapshots: 3")
    assert "identical to S0" in text and "S1 and S2 were recorded at the same time" in text
    assert "### O1 (carried by S0, S2)" in text
    assert "AI completion event: yes" in text and "AI completion event: unknown" in text
    assert "### T1 (S0 -> S1)\n(no textual change)" in text
    assert "-    return 1" in text and "+    return 2" in text
    assert "Edit snippet: (none)" in text
    for leak in ["grp-1", "e0", "1700000000", "2023-11-14", "gap", "similarity", "churn"]:
        assert leak not in text


def test_render_fence_is_longer_than_code_backticks() -> None:
    """Code containing a triple-backtick run is framed with a longer fence."""
    trajectory = Trajectory("g", "g_x", (snap(0, "s = '```'\n"), snap(1, "s = 1\n")), (), ())
    text = render_trajectory(load_prompt("trajectory_v1"), trajectory)
    assert "````\ns = '```'\n" in text


def test_render_without_outcomes_or_ties() -> None:
    """Empty sections say so explicitly instead of being left blank."""
    trajectory = Trajectory("g", "g_x", (snap(0, "a\n"), snap(1, "b\n")), (), ())
    text = render_trajectory(load_prompt("trajectory_v1"), trajectory)
    assert "(no outcome variants recorded)" in text and "(none)" in text


def test_render_non_ascii_and_crlf_round_trip(tmp_path: Path) -> None:
    """Non-ASCII text and CRLF inside code survive writing and reading the prompt file byte for byte."""
    code = "s = 'é'\r\nt = 1\r\n"
    trajectory = Trajectory("g", "g_x", (snap(0, code), snap(1, code + "u = 2\r\n")), (), ())
    text = render_trajectory(load_prompt("trajectory_v1"), trajectory)
    write_text(tmp_path / "p.txt", text)
    assert (tmp_path / "p.txt").read_bytes().decode("utf-8") == text and "é" in text and "\r\n" in text

"""Tests for response reference checks and the five LLM tables (design 6.9, annotate steps 2 and 3)."""
import pandas as pd
import pytest

from nep_traj_analysis.annotations import TABLE_COLUMNS, build_tables, check_response, flatten_response
from traj_helpers import fake_trajectory_response

BASE = {"run_id": "r", "group_id": "g", "prompt_name": "trajectory_v1", "prompt_sha": "abc"}


def test_valid_response_has_no_reasons() -> None:
    """A consistent answer passes every check."""
    assert check_response(fake_trajectory_response(4, ["O1"]), 4, {"O1"}) == []


@pytest.mark.parametrize("mutate, reason_part", [
    (lambda r: r["transitions"][0]["evidence_refs"].append("S10"), "S10"),
    (lambda r: r["transitions"].append(dict(r["transitions"][0])), "T1"),
    (lambda r: r["transitions"].pop(), "T3"),
    (lambda r: r["phases"][0].update(start_snapshot="S3", end_snapshot="S1"), "P1"),
    (lambda r: r["phases"][0].update(context_id="C7"), "C7"),
    (lambda r: r["outcome_alignment"][0].update(evidence_refs=["O9"]), "O9"),
    (lambda r: r["outcome_alignment"][0].update(outcome_id="O2"), "O2"),
    (lambda r: r["links"][0].update(to_snapshot="T2"), "T2"),
    (lambda r: r["recommendations"][0].update(targets=["P4"]), "P4"),
    (lambda r: r["group_behavior"][0].update(scope="everything"), "everything"),
    (lambda r: r["quality_flags"][0].update(target_ref="S-1"), "S-1"),
    (lambda r: r["contexts"].append(dict(r["contexts"][0])), "C1"),
])
def test_invalid_references(mutate, reason_part: str) -> None:
    """Schema-valid but impossible answers are rejected with a reason naming the bad ID (review focus 4)."""
    r = fake_trajectory_response(4, ["O1"])
    mutate(r)
    reasons = check_response(r, 4, {"O1"})
    assert reasons and any(reason_part in x for x in reasons), reasons


def test_group_is_a_valid_scope_and_target() -> None:
    """The literal "group" is accepted where a whole-trajectory target is allowed, and only there."""
    r = fake_trajectory_response(3, [])
    r["quality_flags"][0]["target_ref"] = "group"
    assert check_response(r, 3, set()) == []
    r["transitions"][0]["evidence_refs"] = ["group"]
    assert check_response(r, 3, set())


def test_flatten_counts() -> None:
    """Rows per table: one boundary link per transition, tags as separate rows, refs joined by ';'."""
    tables = flatten_response(fake_trajectory_response(4, ["O1"]), BASE)
    links = tables["links"]
    assert sum(1 for x in links if x["link_type"] == "boundary") == 3
    assert sum(1 for x in links if x["link_type"] == "non_adjacent") == 1
    boundary = next(x for x in links if x["link_type"] == "boundary")
    assert (boundary["from_ref"], boundary["to_ref"], boundary["label"]) == ("S0", "S1", "none")
    kinds = [a["tag_kind"] for a in tables["annotations"]]
    assert kinds.count("behavior") == 3 and kinds.count("formatting_aspect") == 1
    assert {"episode", "quality_flag", "outcome_relation"} <= set(kinds)
    relation = next(a for a in tables["annotations"] if a["tag_kind"] == "outcome_relation")
    assert (relation["scope"], relation["target_ref"], relation["tag"]) == ("outcome_variant", "O1", "matches_final")
    assert relation["description"] == "same as the last snapshot" and relation["evidence_refs"] == "O1;S3"
    aspect = next(a for a in tables["annotations"] if a["tag_kind"] == "formatting_aspect")
    assert (aspect["target_ref"], aspect["description"]) == ("T1", "spacing changed")
    assert tables["segments"][0]["n_snapshots"] == 4
    assert all(row["run_id"] == "r" and row["prompt_sha"] == "abc" for rows in tables.values() for row in rows)
    assert {a["scope"] for a in tables["annotations"]} == {"transition", "group", "outcome_variant"}


def test_flatten_lowercases_labels() -> None:
    """Enum casing is not guaranteed by structured outputs, so labels are compared in lower case."""
    r = fake_trajectory_response(2, [])
    r["transitions"][0]["tags"] = ["Refactor"]
    tables = flatten_response(r, BASE)
    assert [a["tag"] for a in tables["annotations"] if a["tag_kind"] == "behavior"] == ["refactor"]


def test_build_tables_uses_latest_ok_and_fixed_columns() -> None:
    """Only each group's latest record counts, and only when it is ok; columns are fixed."""
    ok = fake_trajectory_response(3, [])
    records = [
        {"group_id": "a", "attempt_index": 0, "status": "api_error", "parsed": None},
        {"group_id": "a", "attempt_index": 1, "status": "ok", "parsed": ok},
        {"group_id": "b", "attempt_index": 0, "status": "invalid_output", "parsed": ok},
    ]
    bases = {g: {**BASE, "group_id": g} for g in ("a", "b")}
    tables = build_tables(records, bases)
    for name, frame in tables.items():
        assert list(frame.columns) == list(TABLE_COLUMNS[name])
    assert set(tables["segments"]["group_id"]) == {"a"}
    empty = build_tables([], {})
    assert set(empty) == set(TABLE_COLUMNS) and all(len(f) == 0 for f in empty.values())
    assert all(isinstance(f, pd.DataFrame) for f in empty.values())

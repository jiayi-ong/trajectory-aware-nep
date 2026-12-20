"""Tests for the cross-trajectory statistics (design 6.10, step 1). Expected values are derived by hand."""
import math
import os
import subprocess
import sys

import pandas as pd
import pytest

from nep_traj_analysis.annotations import TABLE_COLUMNS
from nep_traj_analysis.statistics import (
    BOUNDARY_FEATURES, STATISTICS_TABLES, boundary_features, boundary_points, cost_summary, coverage, formatting_aspects, formatting_rules,
    outcome_relations, recommendation_actions, reversals, segment_sizes, tag_frequencies, uncertainty,
)


def empty(name: str) -> pd.DataFrame:
    """An empty LLM table."""
    return pd.DataFrame(columns=list(TABLE_COLUMNS[name]))


def llm_rows(name: str, rows: list[dict]) -> pd.DataFrame:
    """An LLM table with the given rows; unspecified columns are blank."""
    return pd.DataFrame(rows, columns=list(TABLE_COLUMNS[name]))


GROUPS = pd.DataFrame([
    {"group_id": "g1", "stratum": "[2,4)", "drop_reason": "", "eligible": True, "sampled": True, "inclusion_prob": 0.5},
    {"group_id": "g2", "stratum": "[4,9)", "drop_reason": "", "eligible": True, "sampled": True, "inclusion_prob": 1.0},
    {"group_id": "g3", "stratum": "[2,4)", "drop_reason": "", "eligible": True, "sampled": False, "inclusion_prob": 0.5},
    {"group_id": "g4", "stratum": "below_min", "drop_reason": "too_few_snapshots", "eligible": False,
     "sampled": False, "inclusion_prob": float("nan")},
    {"group_id": "g5", "stratum": "[2,4)", "drop_reason": "too_long;validation_error", "eligible": False,
     "sampled": False, "inclusion_prob": float("nan")},
])
OK = {"g1", "g2"}


def transitions() -> pd.DataFrame:
    """g1 has T1, T2; g2 has T1..T4. Values are chosen for hand-derived checks."""
    rows = []
    for group_id, n in (("g1", 2), ("g2", 4)):
        for i in range(1, n + 1):
            rows.append({"group_id": group_id, "transition_id": f"T{i}", "line_work": 2, "gap_s": 10.0 * i,
                         "normalized_churn": 0.5, "char_similarity": 0.9, "restores_earlier": i == 2,
                         "fmt_trailing_only": False, "fmt_intraline_only": False, "fmt_all_ws_only": False,
                         "fmt_trailing_substantive_line_work": 2, "fmt_intraline_substantive_line_work": 2,
                         "fmt_all_ws_substantive_line_work": 2})
    return pd.DataFrame(rows)


def snapshots() -> pd.DataFrame:
    """g1 carries outcome variants O1 and O2; g2 carries O1 only."""
    return pd.DataFrame([{"group_id": "g1", "outcome_variant_id": "O1"}, {"group_id": "g1", "outcome_variant_id": "O2"},
                         {"group_id": "g1", "outcome_variant_id": None}, {"group_id": "g2", "outcome_variant_id": "O1"}])


def test_statistics_tables_names() -> None:
    """The eleven aggregate tables, which are also the file stems."""
    assert len(STATISTICS_TABLES) == 11 and STATISTICS_TABLES[0] == "coverage"


def test_coverage_counts_statuses() -> None:
    """Per stratum: totals, overlapping drop reasons, eligibility, sampling and response statuses."""
    groups = pd.concat([GROUPS, pd.DataFrame([{"group_id": "g6", "stratum": "[2,4)", "drop_reason": "",
                                                "eligible": True, "sampled": True, "inclusion_prob": 0.5}])])
    latest = {"g1": {"status": "ok"}, "g2": {"status": "refusal"}}
    c = coverage(groups, latest).set_index("stratum")
    assert list(c.index) == ["below_min", "[2,4)", "[4,9)", "all"]
    row = c.loc["[2,4)"]
    assert (row.n_groups, row.dropped_too_long, row.dropped_validation_error, row.n_eligible, row.n_sampled) == \
        (4, 1, 1, 3, 2)
    assert (row.n_ok, row.n_not_attempted, row.n_refusal) == (1, 1, 0)
    assert (c.loc["all", "n_groups"], c.loc["all", "dropped_too_few_snapshots"], c.loc["all", "n_refusal"]) == (6, 1, 1)


def test_weighted_share() -> None:
    """share = 1/6; weighted = (1/0.5) / (2/0.5 + 4/1.0) = 2/8 = 0.25."""
    annotations = llm_rows("annotations", [
        {"group_id": "g1", "scope": "transition", "target_ref": "T1", "tag": "refactor", "tag_kind": "behavior"}])
    tf = tag_frequencies(annotations, transitions(), snapshots(), GROUPS, OK)
    row = tf.query("tag == 'refactor' and stratum == 'all' and scope == 'transition'").iloc[0]
    assert (row.n_assigned, row.denominator) == (1, 6)
    assert row.share == pytest.approx(1 / 6) and row.weighted_share == pytest.approx(0.25)
    per_stratum = tf.query("tag == 'refactor' and stratum == '[4,9)'").iloc[0]
    assert per_stratum.share == 0.0 and math.isnan(per_stratum.weighted_share)


def test_weighted_share_adjusts_for_nonresponse() -> None:
    """[2,4): 3 eligible, all sampled (pi = 1), only g1 answered, so g1 stands for 3 groups (w = N_h / n_ok,h = 3).
    [4,9): g2, w = 1. Weighted share = (1 * 3) / (2 * 3 + 4 * 1) = 0.3; plain 1/pi would give 1/6."""
    groups = pd.DataFrame([
        {"group_id": g, "stratum": s, "drop_reason": "", "eligible": True, "sampled": True, "inclusion_prob": 1.0}
        for g, s in (("g1", "[2,4)"), ("g3", "[2,4)"), ("g6", "[2,4)"), ("g2", "[4,9)"))])
    annotations = llm_rows("annotations", [
        {"group_id": "g1", "scope": "transition", "target_ref": "T1", "tag": "refactor", "tag_kind": "behavior"}])
    row = tag_frequencies(annotations, transitions(), snapshots(), groups, OK).query("stratum == 'all'").iloc[0]
    assert row.share == pytest.approx(1 / 6) and row.weighted_share == pytest.approx(0.3)


def test_tag_frequencies_denominators_by_scope() -> None:
    """Group scope counts groups once; outcome scope divides by outcome variants (g1: 2, g2: 1)."""
    annotations = llm_rows("annotations", [
        {"group_id": "g1", "scope": "group", "target_ref": "group", "tag": "mixed_context", "tag_kind": "episode"},
        {"group_id": "g1", "scope": "group", "target_ref": "P2", "tag": "mixed_context", "tag_kind": "episode"},
        {"group_id": "g1", "scope": "outcome_variant", "target_ref": "O1", "tag": "diverges",
         "tag_kind": "outcome_relation"},
    ])
    tf = tag_frequencies(annotations, transitions(), snapshots(), GROUPS, OK).query("stratum == 'all'").set_index("tag")
    assert (tf.loc["mixed_context", "n_assigned"], tf.loc["mixed_context", "denominator"]) == (1, 2)
    assert (tf.loc["diverges", "n_assigned"], tf.loc["diverges", "denominator"]) == (1, 3)


def test_segment_sizes_include_zero_phase_groups() -> None:
    """g1 has two phases (2 and 3 snapshots); g2 has none and still counts."""
    segments = llm_rows("segments", [{"group_id": "g1", "phase_id": "P1", "n_snapshots": 2},
                                     {"group_id": "g1", "phase_id": "P2", "n_snapshots": 3}])
    s = segment_sizes(segments, OK)
    per_traj = s[s["measure"] == "phases_per_trajectory"].set_index("value")["n"].to_dict()
    assert per_traj == {0: 1, 2: 1}
    assert s[s["measure"] == "snapshots_per_phase"].set_index("value")["n"].to_dict() == {2: 1, 3: 1}


def test_reversals_count_zero_link_groups() -> None:
    """g1 has two rollback links, g2 none; boundary rows are not links."""
    links = llm_rows("links", [
        {"group_id": "g1", "link_type": "non_adjacent", "label": "rollback"},
        {"group_id": "g1", "link_type": "non_adjacent", "label": "rollback"},
        {"group_id": "g2", "link_type": "boundary", "label": "context_switch"}])
    r = reversals(links, OK)
    rollback = r[r["kind"] == "rollback"].set_index("links_per_trajectory")["n_trajectories"].to_dict()
    assert rollback == {0: 1, 2: 1}
    assert r[r["kind"] == "context_return"].set_index("links_per_trajectory")["n_trajectories"].to_dict() == {0: 2}


def test_boundary_features() -> None:
    """g2's T1 and T3 are phase boundaries (gap 10, 30); the other four are none (gaps 10, 20, 20, 40)."""
    links = llm_rows("links", [
        {"group_id": g, "link_id": f"T{i}", "link_type": "boundary",
         "label": "phase_boundary" if (g, i) in {("g2", 1), ("g2", 3)} else "none"}
        for g, n in (("g1", 2), ("g2", 4)) for i in range(1, n + 1)])
    b = boundary_features(transitions(), links, OK).set_index(["boundary_label", "feature"])
    assert b.loc[("phase_boundary", "gap_s"), "n"] == 2 and b.loc[("phase_boundary", "gap_s"), "mean"] == 20.0
    assert b.loc[("none", "gap_s"), "p50"] == 20.0
    assert b.loc[("none", "restores_earlier"), "mean"] == 0.5     # g1 T2 and g2 T2 restore; 2 of 4
    assert b.loc[("phase_boundary", "restores_earlier"), "mean"] == 0.0


def boundary_links() -> pd.DataFrame:
    """g2's T1 and T3 are phase boundaries; every other transition of g1 and g2 is none."""
    return llm_rows("links", [
        {"group_id": g, "link_id": f"T{i}", "link_type": "boundary",
         "label": "phase_boundary" if (g, i) in {("g2", 1), ("g2", 3)} else "none"}
        for g, n in (("g1", 2), ("g2", 4)) for i in range(1, n + 1)])


def test_boundary_points() -> None:
    """One row per labelled transition of an ok group, in transition order, with no transition ID."""
    points = boundary_points(transitions(), boundary_links(), {"g2"})
    assert list(points.columns) == ["group_id", "boundary_label", *BOUNDARY_FEATURES, "restores_earlier"]
    assert list(points["group_id"]) == ["g2"] * 4
    assert list(points["boundary_label"]) == ["phase_boundary", "none", "phase_boundary", "none"]
    assert list(points["gap_s"]) == [10.0, 20.0, 30.0, 40.0]
    assert list(points["restores_earlier"]) == [False, True, False, False]
    none = boundary_points(transitions(), boundary_links(), set())
    assert none.empty and list(none.columns) == list(points.columns)


def test_formatting_rules_confusion() -> None:
    """Changed transitions only: (rule, LLM) = (T,T), (T,F), (F,F) -> both 1, rule_only 1, neither 1."""
    t = transitions().iloc[:4].copy()
    t["group_id"] = ["g1", "g1", "g2", "g2"]
    t["transition_id"] = ["T1", "T2", "T1", "T2"]
    t["fmt_trailing_only"] = [True, True, False, False]
    t["line_work"] = [2, 2, 2, 0]
    annotations = llm_rows("annotations", [
        {"group_id": "g1", "scope": "transition", "target_ref": "T1", "tag": "formatting_only", "tag_kind": "behavior"},
        {"group_id": "g2", "scope": "transition", "target_ref": "T2", "tag": "formatting_only", "tag_kind": "behavior"}])
    f = formatting_rules(t, annotations, GROUPS, OK).query("rule == 'fmt_trailing' and stratum == 'all'").iloc[0]
    assert (f.n_transitions, f.both, f.rule_only, f.llm_only, f.neither) == (3, 1, 1, 0, 1)


def test_formatting_aspects() -> None:
    """Aspect counts against the 6 changed transitions of ok groups."""
    annotations = llm_rows("annotations", [
        {"group_id": "g1", "target_ref": "T1", "tag": "indentation", "tag_kind": "formatting_aspect"},
        {"group_id": "g2", "target_ref": "T3", "tag": "indentation", "tag_kind": "formatting_aspect"}])
    a = formatting_aspects(annotations, transitions(), OK).set_index("aspect")
    assert (a.loc["indentation", "n_assigned"], a.loc["indentation", "n_transitions_with_change"]) == (2, 6)


def test_outcome_relations_with_no_entry() -> None:
    """Three outcome variants in ok groups; two are labelled, one has no entry."""
    annotations = llm_rows("annotations", [
        {"group_id": "g1", "target_ref": "O1", "tag": "matches_final", "tag_kind": "outcome_relation"},
        {"group_id": "g2", "target_ref": "O1", "tag": "other", "tag_kind": "outcome_relation"}])
    o = outcome_relations(annotations, snapshots(), GROUPS, OK).set_index("provisional_relation")
    assert (o.loc["matches_final", "n"], o.loc["matches_final", "denominator"]) == (1, 3)
    assert o.loc["no_entry", "n"] == 1 and o.loc["other", "share"] == pytest.approx(1 / 3)
    # Weights: g1 w = 2 (1 of 2 eligible in [2,4) answered), g2 w = 1; g1 has 2 variants, g2 has 1.
    assert o.loc["matches_final", "weighted_share"] == pytest.approx(2 / 5)
    assert o.loc["no_entry", "weighted_share"] == pytest.approx(2 / 5)
    assert o.loc["other", "weighted_share"] == pytest.approx(1 / 5)


# Four strata with N eligible groups, of which k are answered, give weights N / k = 7/3, 11/6, 13/9 and 17/12;
# every answered group has one outcome variant, labelled "diverges". Adding these weights in different orders
# gives different last digits, which is how the bug was seen.
HASH_SEED_SCRIPT = """
import pandas as pd
from nep_traj_analysis.statistics import outcome_relations

groups, snapshots, annotations, ok = [], [], [], set()
for h, (n, k) in enumerate([(7, 3), (11, 6), (13, 9), (17, 12)]):
    for i in range(n):
        g = f"s{h}g{i}"
        groups.append({"group_id": g, "stratum": f"[{h},{h + 1})", "eligible": True})
        if i < k:
            ok.add(g)
            snapshots.append({"group_id": g, "outcome_variant_id": "O1"})
            annotations.append({"group_id": g, "tag_kind": "outcome_relation", "tag": "diverges", "target_ref": "O1"})
table = outcome_relations(pd.DataFrame(annotations), pd.DataFrame(snapshots), pd.DataFrame(groups), ok)
print(repr(table["weighted_share"].tolist()))
"""


def test_outcome_relations_does_not_depend_on_the_hash_seed() -> None:
    """The same data gives the same weighted shares in every Python process.

    Python randomizes string hashing per process (PYTHONHASHSEED), and with it
    the iteration order of a set of (group, variant) pairs. A weighted sum
    taken in set order then differed in its last digit between processes,
    which changed the synthesis input and defeated the reuse of a saved
    synthesis answer. Seeds 0 and 1 gave different sums before the fix.
    """
    outputs = {subprocess.run([sys.executable, "-c", HASH_SEED_SCRIPT], capture_output=True, text=True, check=True,
                              env={**os.environ, "PYTHONHASHSEED": str(seed)}).stdout
               for seed in range(4)}
    assert len(outputs) == 1, outputs


def test_recommendation_actions() -> None:
    """Two flag_only recommendations in one group, out of two ok groups."""
    recs = llm_rows("recommendations", [{"group_id": "g1", "provisional_action": "flag_only"},
                                        {"group_id": "g1", "provisional_action": "flag_only"}])
    r = recommendation_actions(recs, OK).set_index("provisional_action")
    assert tuple(r.loc["flag_only", ["n_recommendations", "n_groups_with_action", "denominator_groups"]]) == (2, 1, 2)


def test_uncertainty() -> None:
    """Confidence shares per table, and the share of uncertain behavior tags."""
    tables = {name: empty(name) for name in TABLE_COLUMNS}
    tables["annotations"] = llm_rows("annotations", [
        {"group_id": "g1", "tag": "uncertain", "tag_kind": "behavior", "confidence": "low"},
        {"group_id": "g1", "tag": "refactor", "tag_kind": "behavior", "confidence": "high"},
        {"group_id": "g1", "tag": "indentation", "tag_kind": "formatting_aspect", "confidence": "unknown"},
        {"group_id": "g1", "tag": "refactor", "tag_kind": "behavior", "confidence": "high"}])
    u = uncertainty(tables).set_index(["table", "confidence"])
    assert u.loc[("annotations", "high"), "n"] == 2 and u.loc[("annotations", "low"), "share"] == 0.25
    assert u.loc[("annotations", "uncertain_tag"), "share"] == pytest.approx(1 / 3)


def test_cost_summary() -> None:
    """Every attempt counts: calls by status, tokens, cost and latency quantiles."""
    records = [{"status": "ok", "cost_usd": 0.5, "latency_s": 10.0, "usage": {"input_tokens": 100, "output_tokens": 50}},
               {"status": "api_error", "cost_usd": 0.0, "latency_s": 30.0,
                "usage": {"input_tokens": 0, "output_tokens": 0}}]
    c = cost_summary(records).set_index("metric")["value"]
    assert (c["calls"], c["calls_ok"], c["calls_api_error"], c["calls_refusal"]) == (2, 1, 1, 0)
    assert (c["input_tokens"], c["cost_usd"], c["latency_p50"], c["latency_max"]) == (100, 0.5, 20.0, 30.0)


def test_statistics_with_no_ok_groups() -> None:
    """With no valid answer, every table still has its columns and nothing raises (review focus 3)."""
    tables = {name: empty(name) for name in TABLE_COLUMNS}
    none: set[str] = set()
    results = [
        coverage(GROUPS, {}), segment_sizes(tables["segments"], none),
        tag_frequencies(tables["annotations"], transitions(), snapshots(), GROUPS, none),
        reversals(tables["links"], none), boundary_features(transitions(), tables["links"], none),
        formatting_rules(transitions(), tables["annotations"], GROUPS, none),
        formatting_aspects(tables["annotations"], transitions(), none),
        outcome_relations(tables["annotations"], snapshots(), GROUPS, none),
        recommendation_actions(tables["recommendations"], none), uncertainty(tables), cost_summary([]),
    ]
    assert all(isinstance(r, pd.DataFrame) and len(r.columns) > 0 for r in results)
    assert coverage(GROUPS, {}).set_index("stratum").loc["all", "n_not_attempted"] == 2
    f = results[5]
    assert (f["n_transitions"] == 0).all()

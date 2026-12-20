"""Tests for the simulator in nep_assess.simulation."""

from dataclasses import replace

import numpy as np
import pytest

from nep_assess.simulation.codegen import CodeStyle
from nep_assess.simulation.developer import Scenario, simulate_developer
from nep_assess.simulation.generate import (
    anchors, predict_dataset, reference_table, simulate_dataset,
)
from nep_assess.simulation.policies import PolicySpec, policy, predict, unit_changes
from nep_assess.simulation.transforms import drop_snapshots, duplicate_snapshots, shift
from nep_assess.simulation.truth import change_rho, change_spans, map_blocks_to_changes
from nep_assess.simulation.units import EditUnit, render
from nep_eval.diffs import extract_blocks
from nep_eval.metrics.base import MetricInput
from nep_eval.retention import retained_counts

SEED = 11
# No generic lines: every line of a unit is distinct from the rest of the file,
# so text alignment and latent truth must agree exactly.
CLEAN = Scenario(name="clean", code=CodeStyle(generic_line_rate=0.0))


@pytest.fixture(scope="module")
def clean_trajectories() -> list:
    """A small fixed dataset shared by the tests."""
    return simulate_dataset(CLEAN, n_developers=6, root_seed=SEED)


def test_render_applies_inserts_deletes_and_replacements_in_base_coordinates() -> None:
    """Hand-checked rendering with an inactive insert and a later copy at the same gap."""
    base = ("a", "b", "c", "d")
    units = {
        0: EditUnit(0, "insert", 1, 1, (), (("x",),), "planned"),
        1: EditUnit(1, "delete", 2, 3, ("c",), ((),), "planned"),
        2: EditUnit(2, "replace", 3, 4, ("d",), (("y", "z"),), "planned"),
        3: EditUnit(3, "insert", 1, 1, (), (("x2",),), "repeat"),
    }
    text, positions = render(base, units, frozenset({(0, 0), (1, 0), (2, 0), (3, 0)}))
    assert text == "a\nx\nx2\nb\ny\nz\n"
    assert positions == {0: (1, 2), 3: (2, 3), 1: (4, 4), 2: (4, 6)}
    text, positions = render(base, units, frozenset({(2, 0)}))
    assert text == "a\nb\nc\ny\nz\n"
    assert positions[0] == (1, 1)


def test_same_seed_gives_identical_data_and_other_seeds_differ() -> None:
    """Reproducibility: the texts are a pure function of the seed."""
    first = simulate_dataset(CLEAN, 3, SEED)
    second = simulate_dataset(CLEAN, 3, SEED)
    other = simulate_dataset(CLEAN, 3, SEED + 1)
    assert [t.texts for t in first] == [t.texts for t in second]
    assert [t.texts for t in first] != [t.texts for t in other]


def test_a_developer_regenerated_alone_matches_the_full_run(clean_trajectories: list) -> None:
    """Order independence: developer 4 does not depend on developers 0..3."""
    alone = simulate_developer(CLEAN, SEED, 0, developer=4)
    in_run = [t for t in clean_trajectories if t.developer == 4]
    assert [t.texts for t in alone] == [t.texts for t in in_run]


def test_each_latent_change_is_one_text_block(clean_trajectories: list) -> None:
    """Disjoint footprints keep units apart, so diff_v1 sees one block per changed unit."""
    for traj in clean_trajectories:
        for a in range(len(traj.states) - 1):
            blocks = extract_blocks(traj.texts[a], traj.texts[a + 1])
            assert len(blocks) == len(unit_changes(traj, a, a + 1))


def test_next_oracle_predicts_the_next_state_and_no_change_the_anchor(
        clean_trajectories: list) -> None:
    """The two reference policies are exact."""
    oracle, _, _ = predict_dataset(clean_trajectories, policy("next_oracle"), CLEAN, SEED)
    unchanged, _, _ = predict_dataset(clean_trajectories, policy("no_change"), CLEAN, SEED)
    assert all(item.predicted == item.futures[0] for item in oracle)
    assert all(item.predicted == item.current for item in unchanged)


def test_raising_theta_only_adds_true_changes(clean_trajectories: list) -> None:
    """Common random numbers: realistic(0.4)'s true changes are a subset of realistic(0.8)'s."""
    _, low, _ = predict_dataset(clean_trajectories, policy("realistic(0.4)"), CLEAN, SEED)
    _, high, _ = predict_dataset(clean_trajectories, policy("realistic(0.8)"), CLEAN, SEED)

    def true_changes(truth):  # (example, unit) of next and future changes
        kept = truth[truth["kind"].isin(["next", "future"])]
        return set(zip(kept["example_id"], kept["unit_id"]))

    assert true_changes(low) < true_changes(high)
    assert (low["kind"] == "hallucinated").sum() >= (high["kind"] == "hallucinated").sum()


def test_stable_and_transient_oracles_split_the_next_changes(clean_trajectories: list) -> None:
    """Every stable_oracle change stays through k = 2; every transient one does not."""
    _, stable, _ = predict_dataset(clean_trajectories, policy("stable_oracle"), CLEAN, SEED)
    _, transient, _ = predict_dataset(clean_trajectories, policy("transient_chaser"), CLEAN, SEED)
    assert len(stable) > 0 and len(transient) > 0
    assert all(rho[0] == 1.0 and rho[1] == 1.0 for rho in stable["rho"])
    assert all(rho[0] == 1.0 and rho[1] < 1.0 for rho in transient["rho"])


def test_transient_recall_is_set_apart_from_lasting_recall(clean_trajectories: list) -> None:
    """p_next_transient changes only the next changes that are undone before k = 2.

    With p_next = 1 and p_next_transient = 0, the policy keeps every lasting or
    not-yet-observed next change and drops every undone one, so it lies between
    stable_oracle and next_oracle. Lowering p_next_transient only removes changes
    (common random numbers), and leaving it unset reproduces p_next exactly.
    """
    def changes(spec):
        _, truth, _ = predict_dataset(clean_trajectories, spec, CLEAN, SEED)
        return set(zip(truth["example_id"], truth["unit_id"])), truth

    oracle, _ = changes(policy("next_oracle"))
    stable, _ = changes(policy("stable_oracle"))
    lasting, lasting_truth = changes(PolicySpec("lasting", p_next=1.0, p_next_transient=0.0))
    half, _ = changes(PolicySpec("half", p_next=1.0, p_next_transient=0.5))
    unset, _ = changes(PolicySpec("unset", p_next=0.6))
    same, _ = changes(PolicySpec("same", p_next=0.6, p_next_transient=0.6))
    assert stable <= lasting < half < oracle
    assert unset == same
    complete = [rho for rho in lasting_truth["rho"] if len(rho) >= 2]
    assert complete and all(rho[1] == 1.0 for rho in complete)


def test_latent_truth_values_for_known_policies(clean_trajectories: list) -> None:
    """Next changes are fully in place at y_1; invented units never appear;
    a corrupted change keeps all but one of its lines at y_1."""
    _, oracle, _ = predict_dataset(clean_trajectories, policy("next_oracle"), CLEAN, SEED)
    _, invented, _ = predict_dataset(clean_trajectories, policy("hallucinator"), CLEAN, SEED)
    assert all(rho[0] == 1.0 for rho in oracle["rho"])
    assert len(invented) > 0 and all(max(rho) == 0.0 for rho in invented["rho"])
    traj, a = next((t, a) for t, a, _ in anchors(clean_trajectories)
                   if any(t.units[u].op == "insert" and before is None
                          for u, before, _ in unit_changes(t, a, a + 1)))
    corrupt = predict(policy("partial_content"), traj, a, CLEAN, SEED, 0)
    change = next(c for c in corrupt.changes if c.unit.op == "insert" and c.corrupted)
    n = len(change.unit.variants[0])
    assert change_rho(change, traj.states[a + 1]) == pytest.approx((n - 1) / n)


@pytest.mark.parametrize("name", ["realistic(0.5)", "wrong_site", "partial_content", "over_editor"])
def test_text_retention_equals_latent_retention_without_repeated_lines(
        clean_trajectories: list, name: str) -> None:
    """Without generic lines, retention_v1 from text reproduces the latent rho exactly.

    The small vocabulary still lets an inserted line equal its neighbour by
    chance. diff_v1 may then place the insertion one line away, which gives
    the same file, so the block cannot be tied to one change. Such blocks
    must stay rare; every block that maps to one change must agree exactly.
    """
    checked = unmapped = n_blocks = 0
    for traj, a, _ in anchors(clean_trajectories):
        prediction = predict(policy(name), traj, a, CLEAN, SEED, 0)
        if prediction.text is None or not prediction.changes:
            continue
        blocks = extract_blocks(traj.texts[a], prediction.text)
        mapping = map_blocks_to_changes(blocks, change_spans(traj, a, prediction.changes))
        n_blocks += len(blocks)
        for block, index in zip(blocks, mapping):
            if index is None:
                unmapped += 1
                continue
            change = prediction.changes[index]
            for state, text in zip(traj.states[a + 1:], traj.texts[a + 1:]):
                retained, total = retained_counts(block, traj.texts[a], text)
                assert retained / total == pytest.approx(change_rho(change, state))
                checked += 1
    assert checked > 50
    assert unmapped / n_blocks < 0.05


def test_reference_table_has_one_row_per_next_change(clean_trajectories: list) -> None:
    """The reference truth lists exactly the anchor-to-y_1 unit changes."""
    references = reference_table(clean_trajectories)
    expected = sum(len(unit_changes(t, a, a + 1)) for t, a, _ in anchors(clean_trajectories))
    assert len(references) == expected
    assert all(rho[0] == 1.0 for rho in references["rho"])


@pytest.mark.parametrize("generic_line_rate", [0.0, 0.5])
def test_a_latent_no_change_is_a_textual_no_change(generic_line_rate: float) -> None:
    """A step changes the text exactly when it changes the latent state.

    Churn-heavy settings (rollbacks, restores and partial edits) with and without
    repeated generic lines: a rollback or restore must never leave identical text
    behind a changed state, and an idle capture must never change the text.
    """
    scenario = Scenario(
        name="churn",
        event_probs={"add_planned": 0.4, "add_transient": 0.25, "rollback": 0.15, "restore": 0.05,
                     "modify": 0.05, "idle": 0.1},
        code=CodeStyle(generic_line_rate=generic_line_rate),
    )
    trajectories = simulate_dataset(scenario, 20, SEED)
    steps = [(t.states[i] == t.states[i + 1], t.texts[i] == t.texts[i + 1])
             for t in trajectories for i in range(len(t.states) - 1)]
    assert sum(same_state for same_state, _ in steps) > 0  # some idle steps exist
    assert all(same_state == same_text for same_state, same_text in steps)


def test_scenario_lengths_and_operations_match_their_settings() -> None:
    """Recovered rates sit within Monte Carlo tolerance of the scenario settings."""
    scenario = replace(CLEAN, developer_heterogeneity=0.0)
    trajectories = simulate_dataset(scenario, 150, SEED)
    lengths = np.array([len(t.states) for t in trajectories])
    assert abs(np.median(lengths) - scenario.length_median) <= 1
    ops = [u.op for t in trajectories for u in t.units.values()]
    share = {op: ops.count(op) / len(ops) for op in scenario.op_mix}
    for op, p in scenario.op_mix.items():
        assert share[op] == pytest.approx(p, abs=4 * np.sqrt(p * (1 - p) / len(ops)))


def test_capture_transforms_keep_y1_and_are_monotone_in_rate() -> None:
    """Duplicates and drops act on the futures after y_1, and higher rates do more."""
    item = MetricInput("e", "d", "t", 0, "x\n", None, ("a\n", "b\n", "c\n", "d\n"))
    u = np.array([0.1, 0.5, 0.9, 0.3])
    assert duplicate_snapshots(item, 0.0, u).futures == item.futures
    assert duplicate_snapshots(item, 0.4, u).futures == ("a\n", "a\n", "b\n", "c\n", "d\n", "d\n")
    assert drop_snapshots(item, 0.6, u).futures == ("a\n", "c\n", "d\n")
    assert drop_snapshots(item, 1.0, u).futures == ("a\n", "d\n")
    moved = shift(item, "# header\n")
    assert moved.current == "# header\nx\n" and moved.predicted is None

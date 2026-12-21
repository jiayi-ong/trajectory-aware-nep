"""Tests for the metric registry and the shared evidence contract."""

import pytest

from metric_fixtures import make_input, score
from nep_eval.metrics.base import MetricInput
from nep_eval.metrics.registry import METRICS, resolve_params

# The 20 keys of docs/metric-definitions.md, section 4.
DOCUMENTED_KEYS = {
    "exact_match", "line_jaccard", "edit_f1", "location_f1", "content_f1",
    "fir", "unnecessary_lines", "coverage", "work_reduction", "worsening_rate",
    "stable_f1", "future_at_w", "exact_within", "terminal_f1",
    "lead", "lead_lines", "durability", "survival", "rollback_at_h", "line_burden",
}


def test_registry_holds_every_documented_metric() -> None:
    """Each documented metric is registered once, with a primary output it really returns."""
    assert set(METRICS) == DOCUMENTED_KEYS
    sample = [make_input("G", ["G", "G", "G", "G", "G", "G"])]
    for key, definition in METRICS.items():
        assert definition.key == key
        _, pooled = score(key, sample)
        assert definition.primary in pooled, key


def test_unknown_parameter_is_rejected() -> None:
    """A misspelled parameter fails instead of silently falling back to a default."""
    with pytest.raises(ValueError, match="unknown parameter"):
        resolve_params(METRICS["stable_f1"], {"kk": 3})


def test_parameter_override_replaces_the_default() -> None:
    """An override wins and the other defaults stay."""
    resolved = resolve_params(METRICS["future_at_w"], {"W": 5})
    assert resolved == {"W": 5, "k": 2}


def test_metric_input_needs_an_observed_next_state() -> None:
    """Every example has at least the immediate target (docs/project-context.md)."""
    with pytest.raises(AssertionError):
        MetricInput("e", "d", "t", 0, "a\n", "a\n", ())


@pytest.mark.parametrize("key", sorted(DOCUMENTED_KEYS))
def test_short_and_invalid_inputs_never_crash(key: str) -> None:
    """Every metric gives each input a row with a declared status, even a two-state trace."""
    inputs = [
        make_input(None, ["G"], "invalid"),
        make_input("G", ["G"], "two_states"),
        make_input("", [""], "no_edit"),
    ]
    table, _ = score(key, inputs)
    assert set(table["example_id"]) == {"invalid", "two_states", "no_edit"}
    assert set(table["status"]) <= {"ok", "censored", "unavailable"}
    unexplained = table[(table["status"] != "ok") & table["reason"].isna()]
    assert unexplained.empty, unexplained


def test_evidence_rows_carry_identity_and_follow_up() -> None:
    """Rows keep the ids needed for clustering and the follow-up length F."""
    table, _ = score("edit_f1", [make_input("G", ["G", "GR"], "e1", "dev7")])
    row = table.iloc[0]
    assert (row["example_id"], row["developer_id"], row["trajectory_id"]) == ("e1", "dev7", "t-e1")
    assert row["follow_up"] == 2

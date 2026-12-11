"""Tests for the immediate, intervention, work and coverage metrics run through the registry.

Covers M1-M5, A1-A4 and A10 of docs/metric-definitions.md. Expected values
are worked out by hand from the units in metric_fixtures.
"""

import pytest

from metric_fixtures import make_input, score

# 2 * LCS / (|a| + |b|) for "    price = round(price, 2)\n" against the 1-decimal
# version: both payloads have 28 characters and share 27 of them in order.
ROUND_CONTENT_CREDIT = 54 / 56


def test_exact_match_counts_invalid_as_a_miss_and_censors_short_traces() -> None:
    """EM_2 over [hit, miss, invalid, short trace] is 1/3; valid-only EM is 1/2."""
    inputs = [
        make_input("GR", ["G", "GR"], "hit"),
        make_input("G", ["G", "GR"], "miss"),
        make_input(None, ["G", "GR"], "invalid"),
        make_input("G", ["G"], "short"),
    ]
    table, pooled = score("exact_match", inputs, h=2)
    assert table.set_index("example_id").loc["short", "status"] == "censored"
    assert pooled["exact_match"].value == pytest.approx(1 / 3)
    assert pooled["exact_match_valid_only"].value == pytest.approx(1 / 2)


def test_line_jaccard_is_a_macro_mean_over_valid_rows() -> None:
    """The anchor shares 14 of the 16 unique lines of state G; an invalid row is left out."""
    inputs = [
        make_input("", ["G"], "anchor"),
        make_input("G", ["G"], "exact"),
        make_input(None, ["G"], "invalid"),
    ]
    table, pooled = score("line_jaccard", inputs)
    assert table.set_index("example_id").loc["anchor", "jaccard"] == pytest.approx(14 / 16)
    assert pooled["jaccard_macro"].value == pytest.approx((14 / 16 + 1) / 2)


def test_edit_f1_penalizes_an_extra_block() -> None:
    """Predicting G and L for a G target: M = 1, |P| = 2, |R| = 1."""
    _, pooled = score("edit_f1", [make_input("GL", ["G"])])
    assert pooled["edit_precision"].value == pytest.approx(1 / 2)
    assert pooled["edit_recall"].value == pytest.approx(1.0)
    assert pooled["edit_f1"].value == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("predicted", "target", "joint", "location", "content"),
    [
        # The same log text, placed in estimate_price instead of unit_price.
        ("X", "L", 0.0, 0.0, 1.0),
        # Rounding at the right place, with the wrong precision.
        ("Q", "R", ROUND_CONTENT_CREDIT, 1.0, ROUND_CONTENT_CREDIT),
        # The same new line, written as a replacement of the comment.
        ("V", "R", 0.0, 0.0, 1.0),
    ],
)
def test_location_and_content_split_a_joint_miss(
    predicted: str, target: str, joint: float, location: float, content: float
) -> None:
    """A1 and A2 isolate where and what; M3 needs both (explorer alignment cases)."""
    inputs = [make_input(predicted, [target])]
    assert score("edit_f1", inputs)[1]["edit_f1"].value == pytest.approx(joint)
    assert score("location_f1", inputs)[1]["location_f1"].value == pytest.approx(location)
    assert score("content_f1", inputs)[1]["content_f1"].value == pytest.approx(content)


def test_fir_and_unnecessary_lines_measure_frequency_and_size() -> None:
    """Two no-edit targets: one gets a 3-line audit block, one is left alone."""
    inputs = [
        make_input("W", [""], "extra"),
        make_input("", [""], "abstain"),
        make_input("G", ["G"], "edit_target"),
    ]
    _, fir = score("fir", inputs)
    _, unnecessary = score("unnecessary_lines", inputs)
    assert fir["fir"].value == pytest.approx(1 / 2)
    assert fir["no_edit_prevalence"].value == pytest.approx(2 / 3)
    assert unnecessary["unnecessary_lines"].value == pytest.approx(3 / 2)


def test_fir_is_unavailable_without_no_edit_targets() -> None:
    """An empty E0 gives no value, not 0."""
    _, pooled = score("fir", [make_input("G", ["G"])])
    assert pooled["fir"].value is None


def test_work_reduction_nets_out_harm_that_worsening_rate_shows() -> None:
    """G target: exact G saves 2 of 2 lines; G plus audit leaves 3 lines to undo."""
    inputs = [
        make_input("G", ["G"], "exact"),
        make_input("GW", ["G"], "extra_audit"),
        make_input("", [""], "no_edit"),
    ]
    _, work = score("work_reduction", inputs)
    _, worse = score("worsening_rate", inputs)
    assert work["work_reduction"].value == pytest.approx(1 - 3 / 4)
    assert worse["worsening_rate"].value == pytest.approx(1 / 2)
    assert worse["worsening_rate"].n_eligible == 2


def test_worsening_rate_counts_a_tie_as_not_worse() -> None:
    """G target (W = 2) with two extra log lines: D = 2 lines to remove, so D = W."""
    _, work = score("work_reduction", [make_input("GLX", ["G"])])
    _, worse = score("worsening_rate", [make_input("GLX", ["G"])])
    assert work["work_reduction"].value == pytest.approx(0.0)
    assert worse["worsening_rate"].value == pytest.approx(0.0)


def test_coverage_keeps_invalid_outputs_in_the_denominator() -> None:
    """Two valid outputs (one an unchanged file) out of three scheduled."""
    inputs = [
        make_input("G", ["G"], "a"),
        make_input(None, ["G"], "b"),
        make_input("", [""], "c"),
    ]
    _, pooled = score("coverage", inputs)
    assert pooled["coverage"].value == pytest.approx(2 / 3)

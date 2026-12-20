"""Tests for nep_eda.histograms: bar edges for whole numbers, and what the height of a bar means."""
import numpy as np
import pytest
from matplotlib.figure import Figure

from nep_eda.histograms import draw_histogram, draw_log_histogram, log_edges


@pytest.mark.parametrize("bins_per_decade", [4, 8, 12])
@pytest.mark.parametrize("max_value", [1, 9, 10, 1000, 19_276_543])
def test_log_edges_cover_every_whole_number(max_value: int, bins_per_decade: int) -> None:
    edges = log_edges(max_value, bins_per_decade)
    assert edges[0] == 0.5 and edges[-1] > max_value
    assert np.all(edges % 1 == 0.5)         # halfway between whole numbers
    assert np.all(np.diff(edges) >= 1)      # so every bar holds at least one


def test_log_edges_start_a_bar_at_each_power_of_ten() -> None:
    edges = log_edges(5000, 12)
    assert {0.5, 9.5, 99.5, 999.5} <= set(edges)
    assert list(edges[:4]) == [0.5, 1.5, 2.5, 3.5]  # small values: one bar per whole number


def test_bar_areas_are_shares() -> None:
    values = np.array([1, 1, 2, 5, 40, 41, 700, 9000])
    edges = log_edges(values.max(), 6)
    ax = Figure().subplots()
    heights = draw_log_histogram(ax, values, edges)
    areas = heights * np.diff(np.log10(edges))
    assert areas.sum() == pytest.approx(1)
    assert areas[0] == pytest.approx(2 / 8)         # the two ones
    assert ax.get_xscale() == "log"


def test_values_outside_the_edges_are_refused() -> None:
    with pytest.raises(AssertionError, match="inside the edges"):
        draw_log_histogram(Figure().subplots(), np.array([1, 500]), log_edges(10, 6))


def test_zeros_get_their_own_bar_or_are_refused() -> None:
    values, edges = np.array([0, 0, 0, 1, 5]), log_edges(5, 6)
    heights = draw_log_histogram(Figure().subplots(), values, edges, zero_bar=True)
    assert len(heights) == len(edges)               # one bar more than without zeros
    assert heights[0] * np.log10(0.5 / 0.25) == pytest.approx(3 / 5)
    with pytest.raises(AssertionError, match="inside the edges"):
        draw_log_histogram(Figure().subplots(), values, edges)


def test_only_ticks_inside_the_edges_are_labelled() -> None:
    ax = Figure().subplots()
    draw_log_histogram(ax, np.array([1, 50]), log_edges(50, 6))
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "10"]


def test_draw_histogram_counts_or_shares() -> None:
    values, edges = np.array([0.0, 0.1, 0.5, 1.0]), np.linspace(0, 1, 3)
    assert list(draw_histogram(Figure().subplots(), values, edges)) == [2, 2]   # the last bar includes its right edge
    assert list(draw_histogram(Figure().subplots(), values, edges, as_share=True)) == [0.5, 0.5]
    with pytest.raises(AssertionError, match="inside the edges"):
        draw_histogram(Figure().subplots(), np.array([1.5]), edges)

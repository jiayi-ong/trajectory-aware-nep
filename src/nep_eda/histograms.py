"""Histograms for the EDA notebooks, drawn next to the tables they support.

Times in seconds and counts run from 0 to millions, so they need a log axis. They are whole numbers, which a log
axis handles badly: evenly spaced log bars are narrower than 1 below about 10, so some hold no whole number and look
like gaps in the data. `log_edges` avoids this. Similarities and shares use an ordinary axis (`draw_histogram`).
"""
import numpy as np
from matplotlib.axes import Axes

# The same red, orange and pink as the concept figures in eda/figures/. LIGHT_PINK is for bars under a curve.
PINK, LIGHT_PINK, ORANGE, RED, GREY, INK = "#e64980", "#f3a6bf", "#e67700", "#9b1c1c", "#8c959f", "#24292f"

# Zero has no place on a log axis. Its bar is drawn at the left end, between these two edges.
ZERO_EDGE, FIRST_EDGE = 0.25, 0.5
ZERO_AT = 0.35
SHARE_LABEL = "share per factor of ten\n(bar area = share)"
COUNT_TICKS = {ZERO_AT: "0", 1: "1", 10: "10", 100: "100", 1000: "1,000", 10_000: "10,000", 100_000: "100,000"}
TIME_TICKS = {ZERO_AT: "0", 1: "1 s", 10: "10 s", 60: "1 min", 600: "10 min", 3600: "1 h", 86400: "1 day",
              7 * 86400: "1 week", 30 * 86400: "30 days"}


def log_edges(max_value: float, bins_per_decade: int) -> np.ndarray:
    """Bar edges for whole numbers from 1 to max_value, about evenly spaced on a log axis.

    Every edge lies halfway between two whole numbers, so every bar holds at least one whole number and no value
    falls on an edge. A bar starts at each power of ten (the edge 9.5 separates 9 from 10).

    Args:
        max_value: The largest value to cover.
        bins_per_decade: Bars per factor of ten. Small values get fewer: one bar per whole number.

    Returns:
        Increasing edges. The first is 0.5 and the last is above max_value.
    """
    n_edges = int(np.ceil(np.log10(max_value + 1) * bins_per_decade)) + 1
    powers = 10.0 ** (np.arange(n_edges) / bins_per_decade)
    return np.unique(np.ceil(powers) - FIRST_EDGE)


def draw_log_histogram(ax: Axes, values: np.ndarray, edges: np.ndarray, color: str = PINK, zero_bar: bool = False,
                       ticks: dict[float, str] = COUNT_TICKS) -> np.ndarray:
    """Draws a histogram on a log axis in which the area of a bar is its share of the values.

    The bars of `log_edges` differ in width, so a plain count would make the wide ones look too common. The height
    is therefore the share of the values per factor of ten: share / (log10(right edge) - log10(left edge)). This is
    the density of log10(value), so a density curve of log10(value) can be drawn on the same axis.

    Args:
        ax: The axis to draw on. It is set to a log x axis.
        values: The values, all inside the edges.
        edges: Bar edges, from `log_edges`.
        color: Fill colour of the bars.
        zero_bar: Draw zeros as one more bar at the left end, labelled 0. Without it, a zero is refused.
        ticks: Tick positions and their labels. Those outside the edges are left out.

    Returns:
        The bar heights. With zero_bar, the first one is the bar of the zeros.
    """
    values = np.asarray(values, dtype=float)
    if zero_bar:
        values = np.where(values == 0, ZERO_AT, values)
        edges = np.concatenate([[ZERO_EDGE], edges])
    counts, _ = np.histogram(values, edges)
    assert counts.sum() == len(values), "every value must fall inside the edges"
    heights = counts / len(values) / np.diff(np.log10(edges))
    ax.bar(edges[:-1], heights, width=np.diff(edges), align="edge", color=color, edgecolor="white", linewidth=0.6)
    ax.set_xscale("log")
    ax.set_xlim(edges[0], edges[-1])
    shown = {x: label for x, label in ticks.items() if edges[0] < x < edges[-1]}
    ax.set_xticks(list(shown), list(shown.values()))
    ax.minorticks_off()
    ax.set_ylabel(SHARE_LABEL)
    ax.spines[["top", "right"]].set_visible(False)
    return heights


def draw_histogram(ax: Axes, values: np.ndarray, edges: np.ndarray, color: str = PINK, as_share: bool = False) -> np.ndarray:
    """Draws a histogram on an ordinary axis with bars of equal width.

    Args:
        ax: The axis to draw on.
        values: The values, all inside the edges.
        edges: Bar edges, evenly spaced.
        color: Fill colour of the bars.
        as_share: Show each bar as a share of the values instead of a count, to compare groups of different size.

    Returns:
        The bar heights.
    """
    counts, _ = np.histogram(values, edges)
    assert counts.sum() == len(values), "every value must fall inside the edges"
    heights = counts / len(values) if as_share else counts
    ax.bar(edges[:-1], heights, width=np.diff(edges), align="edge", color=color, edgecolor="white", linewidth=0.6)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylabel("share" if as_share else "count")
    ax.spines[["top", "right"]].set_visible(False)
    return heights


def mark_value(ax: Axes, x: float, name: str, side: str = "right") -> None:
    """Marks a threshold with a dashed line and its name, written to the right or to the left of the line."""
    ax.axvline(x, color=RED, linestyle="--", linewidth=1.2)
    ax.annotate(name, (x, 1), xycoords=("data", "axes fraction"), xytext=(4 if side == "right" else -4, -2),
                textcoords="offset points", ha="left" if side == "right" else "right", va="top", fontsize=8, color=INK)

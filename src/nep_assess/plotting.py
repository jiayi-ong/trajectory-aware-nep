"""Shared figure style for the assessment notebooks (static, light mode).

Colours are the dataviz skill's reference palette, unchanged: categorical
slots in fixed order, a one-hue blue ramp for magnitude, a blue-gray-red
diverging map for signed values, and status colours that are only ever
shown together with a text label. Slots 2-4 are below 3:1 contrast on white,
so figures label series directly and every figure's numbers are also saved
as a table.
"""

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
STATUS = {"pass": "#0aac23", "warn": "#fbb315", "fail": "#dc3c3d", "info": "#efefef"}
SEQUENTIAL = LinearSegmentedColormap.from_list("blue_ramp", ["#cce3fd", "#519ced", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1757ac", "#efefef", "#d23a3b"])


def apply_style() -> None:
    """Thin marks, recessive axes and grid, text in text inks."""
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "figure.facecolor": "white",
        "axes.edgecolor": TEXT_MUTED, "axes.labelcolor": TEXT, "axes.titlesize": 11,
        "axes.titleweight": "regular", "axes.labelsize": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.color": TEXT_MUTED, "ytick.color": TEXT_MUTED,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": TEXT, "lines.linewidth": 2,
        "lines.markersize": 6, "legend.frameon": False, "legend.fontsize": 8,
        "axes.prop_cycle": mpl.cycler(color=list(SERIES)),
    })

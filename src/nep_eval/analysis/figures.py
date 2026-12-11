"""Histogram figures of the analysis (spec 9 "Outputs")."""

from pathlib import Path

import numpy as np
import pandas as pd


def write_histogram(
    layers: dict[str, np.ndarray], xlabel: str, empty_text: str, path: Path
) -> None:
    """Writes one histogram PNG with one layer per condition and shared bin edges.

    Shared edges make the layers comparable. With no data at all, the figure
    holds only empty_text, so the file always exists.
    """
    # A bare Figure is not registered with pyplot, so no global backend is
    # switched and nothing needs closing; savefig picks a file canvas itself.
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    layers = {name: values for name, values in layers.items() if len(values) > 0}
    if layers:
        edges = np.histogram_bin_edges(np.concatenate(list(layers.values())), bins=20)
        for name, values in layers.items():
            ax.hist(values, bins=edges, alpha=0.5, label=name)
        ax.legend()
    else:
        ax.text(0.5, 0.5, empty_text, ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    fig.savefig(path)


def batch_latencies(examples: pd.DataFrame) -> np.ndarray:
    """Returns batch_latency_s once per (segment_id, worker_id, batch_id), baseline excluded."""
    keep = ((examples["generation_status"] != "baseline").to_numpy(dtype=bool)
            & examples["batch_latency_s"].notna().to_numpy(dtype=bool))
    batches = examples[keep].drop_duplicates(["segment_id", "worker_id", "batch_id"])
    return batches["batch_latency_s"].to_numpy(dtype=float)


def write_stability_figure(
    diagnostics: pd.DataFrame, path: Path, source_label: str = "Evaluation run"
) -> None:
    """Plots immediate and stable edit F1 on each condition's same k=2 population."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, max(3, 1.2 * len(diagnostics) + 1)))
    ax = fig.subplots()
    names = diagnostics["condition_id"].astype(str).tolist()
    positions = np.arange(len(names))
    immediate = diagnostics["immediate_edit_f1_same_population"].fillna(0).to_numpy(dtype=float)
    stable = diagnostics["stable_f1_h2"].fillna(0).to_numpy(dtype=float)
    ax.barh(positions - 0.18, immediate, height=0.32, label="Immediate edit F1", color="#93a9bd")
    ax.barh(positions + 0.18, stable, height=0.32, label="Stable edit F1 (k=2)", color="#246c9a")
    ax.set_yticks(positions, names)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Pooled micro-F1 on the same observed, valid anchors")
    ax.set_title(f"Metric 6: next edits that persist  |  {source_label}")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    for i, row in diagnostics.reset_index(drop=True).iterrows():
        ax.text(max(immediate[i] + 0.01, 0.01), i - 0.18, f"{immediate[i]:.1%}",
                ha="left", va="center", fontsize=9)
        ax.text(max(stable[i] + 0.01, 0.01), i + 0.18, f"{stable[i]:.1%}",
                ha="left", va="center", fontsize=9)
        ax.text(0.99, i, f"n={int(row['eligible_h2'])}, stable refs="
                f"{int(row['stable_reference_blocks'])}/{int(row['immediate_reference_blocks'])}",
                ha="right", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def write_headline_figure(
    headlines: pd.DataFrame, condition_id: str, path: Path,
    source_label: str = "Evaluation run",
) -> None:
    """Writes a slide-sized scorecard with each metric's own denominator.

    The figure is deliberately a table, not a bar chart: its five rows use
    different eligible populations and some have opposite directions.
    """
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    selected = headlines[headlines["condition_id"] == condition_id]
    if len(selected) != 5:
        raise ValueError(f"{condition_id}: expected five headline metrics")
    first = selected.iloc[0]
    fig = Figure(figsize=(11, 5.6), facecolor="white")
    ax = fig.subplots()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.03, 0.94, "Next-edit evaluation", size=21, weight="bold", color="#17324d")
    ax.text(0.03, 0.875, f"{source_label}  |  {condition_id}", size=12, color="#3b5369")
    ax.text(0.03, 0.81, f"Coverage: {int(first['valid'])}/{int(first['scheduled'])} "
            f"valid ({first['coverage']:.1%})  |  "
            f"{int(first['n_clusters'])} {first['cluster_unit']} clusters",
            size=11, color="#3b5369")

    descriptions = {
        "em_h1": "exact / scheduled with next state",
        "edit_f1": "2 × match credit / (predicted + reference blocks)",
        "fir": "false edits / observed no-edit targets",
        "work_reduction": "saved lines / needed lines",
        "stable_f1_h2": "2 × stable match / (predicted + retained blocks)",
    }
    for i, (_, row) in enumerate(selected.iterrows()):
        y = 0.71 - i * 0.125
        if i % 2 == 0:
            ax.add_patch(Rectangle((0.02, y - 0.048), 0.96, 0.112,
                                   facecolor="#f0f5f8", edgecolor="none"))
        value = f"{row['estimate']:.1%}" if pd.notna(row["estimate"]) else "N/A"
        numerator = f"{row['numerator']:.2f}".rstrip("0").rstrip(".") \
            if pd.notna(row["numerator"]) else "—"
        denominator = f"{row['denominator']:.2f}".rstrip("0").rstrip(".") \
            if pd.notna(row["denominator"]) else "—"
        ax.text(0.04, y + 0.008, row["label"], size=12, weight="bold", color="#17324d")
        ax.text(0.04, y - 0.029, f"{'↓' if row['direction'] == 'lower' else '↑'} "
                f"better  ·  eligible n={int(row['n_eligible'])}",
                size=9, color="#526b7b")
        ax.text(0.53, y, value, size=17, weight="bold", color="#146285")
        ax.text(0.68, y + 0.007, f"{numerator}/{denominator}",
                size=11, weight="bold", color="#17324d")
        ax.text(0.68, y - 0.027, descriptions[row["metric"]],
                size=8.5, color="#526b7b")

    ax.text(0.03, 0.062, "Each row has its own eligible population. Stable F1 uses the proposed "
            "retention_v1 rule; confirm it before final reporting.",
            size=9, color="#526b7b")
    ax.text(0.03, 0.027, "Point estimates only. See headline_metrics.csv and score_table.csv "
            "for statuses and bootstrap intervals.", size=8, color="#526b7b")
    fig.savefig(path, dpi=160, bbox_inches="tight")
